"""Offer literal leads when the reviewed workspace answer is incomplete."""
import re

from source_grounding import factual_query, factual_source_text
from workspace_context import _terms


_GENERIC_TERMS = _terms('''автор автора автору написал написала данные черновик черновики
    текст текстах заметка заметках материалы источники информация вопрос ответ скажи
    относится отношение связана связан связь него ней нём они его это только кратко
    что-то что-нибудь кто-то кто-нибудь что-либо''')
_PASSAGE_LIMIT = 420
_EXAMPLE = re.compile(r'\b(?:пример\w*|допустим)\b', re.I)
_EXAMPLE_LEAD = re.compile(r'^\W*(?:например|допустим)\b', re.I)


def _literal_form(text):
    return ' '.join(text.strip(' \t\r\n\"\'«»„“”‘’.,;:…').casefold().split())


def _audited_spans(details):
    spans = {}
    for row in details.get('evidence_audits', ()):
        comparison = row.get('comparison', {})
        if comparison.get('relevant_to_question') is not True or row.get('guard_rejection'):
            continue
        quote = _literal_form(row.get('evidence_quote') or '')
        for piece in re.split(r'\.{3,}|…+', comparison.get('source_predicate') or ''):
            literal = _literal_form(piece)
            if len(literal) >= 16 and literal in quote:
                for source_id in row.get('source_chunk_ids', ()):
                    spans.setdefault(source_id, set()).add(literal)
    return spans


def add_related_passages(question, results, verification):
    """Keep leads out of the verified text, claims, and conversation memory."""
    if verification.status not in {'PARTIALLY_SUPPORTED', 'UNSUPPORTED', 'CONFLICTING', 'INSUFFICIENT_INFORMATION'}:
        return verification
    wanted = _terms(factual_query(question)) - _GENERIC_TERMS
    if not wanted:
        return verification

    from verifier import _verification_parts

    details = verification.review_details or {}
    audited = _audited_spans(details)
    shown = [_literal_form(claim.evidence_quote or '') for claim in verification.claims
             if claim.status == 'SUPPORTED' and claim.relevant_to_question]
    wants_example = bool(_EXAMPLE.search(question))
    candidates = []
    for rank, source in enumerate(results):
        source_id = source['chunk_id']
        path = (source.get('metadata') or {}).get('source')
        text = source['text']
        if not path or not wanted.intersection(_terms(factual_source_text(text))):
            continue
        parts = _verification_parts(text, 1, soft_lines=path.casefold().endswith('.pdf'))
        audited_here = audited.get(source_id, ())
        local = []
        for index, part in enumerate(parts):
            lead = part.strip()
            if not 16 <= len(lead) <= _PASSAGE_LIMIT or factual_source_text(lead) != lead:
                continue
            terms = wanted.intersection(_terms(lead))
            literal = _literal_form(lead)
            audit_match = any(span in literal or literal in span for span in audited_here)
            if not (terms or audit_match) or any(literal in quote for quote in shown):
                continue
            if not (audit_match or wants_example) and _EXAMPLE_LEAD.match(lead):
                continue
            excerpt = ''.join(parts[index:index + 2]).strip()
            if (len(excerpt) > _PASSAGE_LIMIT or re.search(r'\n[ \t]*\n', part)
                    or factual_source_text(excerpt) != excerpt):
                excerpt = lead
            local.append(((len(terms), audit_match, -rank, -index), source_id, path, lead, excerpt))
        if any(score[0] for score, *_ in local):
            candidates.extend(local)

    passages = []
    leads = []
    for _, source_id, path, lead, excerpt in sorted(candidates, reverse=True):
        if any(lead in previous['text'] or previous_lead in excerpt
               for previous, previous_lead in zip(passages, leads)):
            continue
        passages.append({'source_chunk_id': source_id, 'source': path, 'text': excerpt})
        leads.append(lead)
        if len(passages) == 2:
            break
    if not passages:
        return verification
    return verification.model_copy(update={'review_details': {**details, 'related_passages': passages}})
