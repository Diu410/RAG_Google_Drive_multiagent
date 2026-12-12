"""Keep review metadata separate from the published answer text."""
import re
from copy import deepcopy
from pydantic_models import VerificationClaim, VerificationResult


_DEPENDENT_START = re.compile(r'^\W*(?:это|эти|такой|такая|также|но|поэтому|однако|кроме того|при этом|'
                              r'в этом случае|but|therefore|however|these)\b', re.I)
_SCOPE_NEIGHBOUR = re.compile(r'\b(?:если|при условии|тольк\w*|исключени\w*|кроме|за исключением|'
                             r'в случае|пока|действу\w*|распространя\w*|верси\w*|редакци\w*|'
                             r'отмен\w*|неверн\w*|например|допустим|предполож\w*|'
                             r'для (?:людей|детей|взрослых|специалистов|новичков|участников|категории))\b', re.I)
_REPORTING_VERB = (r'(?:размышляет|размышлял|отмечает|отмечал|пишет|писал|говорит|говорил|'
                   r'считает|считал|сообщает|сообщал|вспоминает|вспоминал|рассказывает|рассказывал|описывает|описывал)')
_AUTHOR_REPORT = re.compile(rf'\bавтор\s+{_REPORTING_VERB}\b', re.I)
_RESUMED_REPORT = re.compile(rf'^(?:(?:при этом|также|затем)\s+)?он\s+(?:всегда\s+)?{_REPORTING_VERB}\b', re.I)


def _one_reported_author(group, comparisons):
    """Keep a complete audited paragraph with a local, single-source speaker."""
    from overview_synthesis import has_unresolved_reference

    first, anchor = group[0]
    if (len(group) < 2 or not anchor or anchor.status != 'SUPPORTED' or len(anchor.source_chunk_ids) != 1
            or not _AUTHOR_REPORT.search(first['text']) or has_unresolved_reference(first['text'])
            or comparisons.get(first['text'], {}).get('claim_subject', '').casefold() != 'автор'):
        return False
    for statement, claim in group[1:]:
        text = statement['text']
        audit = comparisons.get(text, {})
        report = _RESUMED_REPORT.match(text)
        names_author = audit.get('claim_subject', '').casefold() == 'автор' or (
            audit.get('claim_subject', '').casefold() == 'он' and audit.get('source_subject', '').casefold() == 'автор')
        if (not claim or claim.status != 'SUPPORTED' or claim.source_chunk_ids != anchor.source_chunk_ids
                or not names_author or not report
                or has_unresolved_reference(re.sub(r'\b(?:он|по его мнению)\b', '', text[report.end():], flags=re.I))):
            return False
    return True


def publish_reviewed_answer(answer, verification):
    if isinstance(verification, dict):verification = VerificationResult.model_validate(verification)
    # Never silently reuse an assessment for different prose.
    if verification.checked_answer != answer:
        return answer, VerificationResult(status='UNAVAILABLE',checked_answer=answer,
            review_mode=verification.review_mode,warning='Сохранённая оценка относится к другому тексту.')
    return answer, verification


def _with_question_coverage(data, question):
    from answer_requirements import question_coverage

    verification = data['verification']
    coverage = question_coverage(question, verification.claims, data['results'])
    if coverage is None:
        return data
    details = {**(verification.review_details or {}), 'question_coverage': coverage}
    answer, claims, status = data['final'], verification.claims, verification.status
    if not coverage['complete'] and status in {'SUPPORTED', 'PARTIALLY_SUPPORTED'}:
        status = 'PARTIALLY_SUPPORTED'
        missing_event = any(part['id'] == 'event' and not part['covered'] for part in coverage['parts'])
        if missing_event and any(part['id'] == 'duration' and part['covered'] for part in coverage['parts']):
            gap = 'Точное название события по найденным фрагментам подтвердить не удалось.'
            if gap not in answer:
                answer += '\n\n' + gap
                claims = [*claims, VerificationClaim(text=gap, status='INSUFFICIENT_INFORMATION', basis='UNANSWERED')]
    verification = verification.model_copy(update={'checked_answer': answer, 'status': status, 'claims': claims,
                                                    'review_details': details})
    return {**data, 'final': answer, 'verification': verification}


def publish_workspace_answer(data, question, *, recheck=None):
    """Publish only reviewed prose from a generated answer about local files."""
    import settings
    strategy = data.get('strategy')
    local_answer = strategy == 'WORKSPACE_QA' or (strategy == 'GRAPH_QUERY' and data.get('workspace_id'))
    if not settings.VERIFIER_ENABLED or not local_answer or not data.get('results'):
        return data

    from answer_review import _statements
    from branch_evidence import branch_evidence_issue, branch_numbers, requested_branches
    from overview_synthesis import has_unresolved_reference
    from source_grounding import factual_source_text, is_missing_information_claim, missing_information_reply
    from verifier import _quote_source_ids

    answer, sources = data['final'], data['results']
    verification = data.get('verification')
    if verification is None:
        verification = VerificationResult(status='UNAVAILABLE', checked_answer=answer)
    else:
        _, verification = publish_reviewed_answer(answer, verification)
    if verification.status == 'INSUFFICIENT_INFORMATION' and answer == missing_information_reply(question):
        return _with_question_coverage({**data, 'verification': verification}, question)

    source_by_id = {source['chunk_id']: factual_source_text(source['text']) for source in sources}
    claims_by_text = {}
    for claim in verification.claims:
        claims_by_text.setdefault(claim.text, []).append(claim)

    expected = requested_branches(question)
    branch_mode = bool(expected or branch_numbers(answer))
    paragraphs = {}
    branch_rejections = []
    previous_paragraph = None
    active_branch = None
    group_id = 0
    for key, statement in _statements(answer, sources).items():
        text = statement['text']
        declared = branch_numbers(text) if branch_mode else ()
        if statement['paragraph'] != previous_paragraph:
            previous_paragraph = statement['paragraph']
            active_branch = expected[0] if len(expected) == 1 else None
            group_id += 1
        if declared:
            if group_id in paragraphs and (len(declared) != 1 or declared[0] != active_branch
                                            or is_missing_information_claim(text)):
                group_id += 1
            active_branch = declared[0] if len(declared) == 1 else None
        inherited = active_branch if not declared else None
        numbers = declared or ((inherited,) if inherited is not None else ())
        claims = claims_by_text.get(text, [])
        claim = claims[0] if len(claims) == 1 else None
        admitted = None
        if (claim and claim.status == 'SUPPORTED' and claim.relevant_to_question
                and claim.basis not in {'INFERENCE', 'UNANSWERED'} and claim.source_chunk_ids
                and all(key in source_by_id for key in claim.source_chunk_ids)):
            cited = {key: source_by_id[key] for key in claim.source_chunk_ids}
            if _quote_source_ids(claim.evidence_quote or '', cited):
                issue = (branch_evidence_issue(text, claim.evidence_quote, cited.values(), inherited=inherited)
                         if numbers else None)
                if expected and (not numbers or not set(numbers) <= set(expected)):
                    issue = {'reason': 'unrequested_or_unlabeled_branch'}
                if issue:
                    branch_rejections.append({'statement_id': key, **issue})
                else:
                    admitted = claim
        elif (claim and claim.status == 'INSUFFICIENT_INFORMATION' and claim.basis == 'UNANSWERED'
                and claim.relevant_to_question and is_missing_information_claim(text)
                and re.match(r'^В (?:найденных|выбранных|просмотренных) фрагментах\b', text, re.I)
                and not re.search(r'[,;:]|\b(?:и|но|однако|поэтому|хотя|что|когда|поскольку)\b', text, re.I)):
            admitted = claim.model_copy(update={'source_chunk_ids': [], 'evidence_quote': None})
        paragraphs.setdefault(group_id, []).append((statement, admitted))

    admitted_claims = [claim for group in paragraphs.values() for _, claim in group if claim is not None]
    gaps = set(expected) - {number for claim in admitted_claims for number in branch_numbers(claim.text)}
    known_branch = any(claim.status == 'SUPPORTED' and branch_numbers(claim.text) for claim in admitted_claims)
    if paragraphs and len(admitted_claims) == sum(map(len, paragraphs.values())) and not (known_branch and gaps):
        return _with_question_coverage({**data, 'verification': verification}, question)

    projection, projection_details = {}, None
    if recheck is not None and not branch_mode and verification.status not in {'CONFLICTING', 'UNAVAILABLE'}:
        from answer_contract import current_contract
        from source_grounding import workspace_identity_name
        contract = current_contract.get()
        if contract and (contract.brief or workspace_identity_name(question)):
            candidates = []
            for group_id, group in paragraphs.items():
                if all(claim is not None for _, claim in group):
                    continue
                for statement, claim in group:
                    text = statement['text']
                    if (claim and claim.status == 'SUPPORTED' and not has_unresolved_reference(text)
                            and not _DEPENDENT_START.match(text)
                            and not any(_SCOPE_NEIGHBOUR.search(other['text']) for other, _ in group
                                        if other is not statement)):
                        candidates.append((group_id, text))
            if 0 < len(candidates) <= 2:
                checked, projection_details = recheck(question, [text for _, text in candidates], sources)
                checked_by_text = {claim.text: claim for claim in checked if claim.status == 'SUPPORTED'
                                   and claim.relevant_to_question and claim.basis == 'EXPLICIT'}
                for group_id, text in candidates:
                    claim = checked_by_text.get(text)
                    if (claim and all(key in source_by_id for key in claim.source_chunk_ids)
                            and _quote_source_ids(claim.evidence_quote or '',
                                {key: source_by_id[key] for key in claim.source_chunk_ids})):
                        projection.setdefault(group_id, []).append((text, [claim]))

    # Keep whole audited paragraphs together. Removing a sentence can detach a
    # condition, negation, or reference from the proposition it qualifies.
    retained = []
    comparisons = {row['text']: row.get('comparison', {})
                   for row in (verification.review_details or {}).get('evidence_audits', ())
                   if row.get('supported')}
    for group_id, group in paragraphs.items():
        text = answer[group[0][0]['start']:group[-1][0]['end']]
        lead = group[0][0]['text']
        subject = comparisons.get(lead, {}).get('claim_subject', '').strip()
        if subject and re.fullmatch(r'[^\W\d_]+(?:\s+[^\W\d_]+){0,2}', subject):
            if local_subject := re.search(rf'\b{re.escape(subject)}\b', lead, re.I):
                lead = lead[:local_subject.end()] + re.sub(r'\b(?:он|она|его|е[её]|he|she)\b', '',
                                                            lead[local_subject.end():], flags=re.I)
        anchored = (len(branch_numbers(group[0][0]['text'])) == 1
            and not has_unresolved_reference(lead)
            and all(not has_unresolved_reference(re.sub(r'\b(?:он|она|he|she)\b', '', statement['text'], flags=re.I))
                    for statement, _ in group[1:]))
        bound = anchored or not has_unresolved_reference(text) or (not branch_mode and _one_reported_author(group, comparisons))
        if (all(claim is not None for _, claim in group) and bound
                and not re.match(r'^\W*(?:но|поэтому|однако|также|кроме того|при этом|but|therefore|however)\b', text, re.I)):
            retained.append((text, [claim for _, claim in group]))
        elif group_id in projection:
            retained.extend(projection[group_id])
    claims = [claim for _, group in retained for claim in group]
    status = verification.status
    missing = status == 'INSUFFICIENT_INFORMATION' or any(
        c.status == 'INSUFFICIENT_INFORMATION' and c.basis == 'UNANSWERED' and c.relevant_to_question
        for c in verification.claims)
    if retained:
        final = '\n\n'.join(text for text, _ in retained)
        present = {number for claim in claims for number in branch_numbers(claim.text)}
        if any(claim.status == 'SUPPORTED' and branch_numbers(claim.text) for claim in claims):
            for number in expected:
                if number not in present:
                    gap = f'В найденных фрагментах недостаточно сведений о концовке №{number}.'
                    claims.append(VerificationClaim(text=gap, status='INSUFFICIENT_INFORMATION', basis='UNANSWERED'))
                    final += '\n\n' + gap
        if status != 'UNAVAILABLE':
            status = ('PARTIALLY_SUPPORTED' if any(c.status == 'SUPPORTED' for c in claims)
                      else 'INSUFFICIENT_INFORMATION')
        notice = 'Показаны только проверенные абзацы. Полный текст доступен в черновике.'
    elif status == 'UNAVAILABLE':
        final = 'Проверка ответа по найденным фрагментам не завершена.'
        notice = 'Черновик доступен отдельно.'
    else:
        final = (missing_information_reply(question) if missing else
                 'По найденным фрагментам не удалось подтвердить ответ на вопрос.')
        if status != 'CONFLICTING':
            status = 'INSUFFICIENT_INFORMATION' if missing else 'UNSUPPORTED'
        notice = 'Черновик доступен отдельно.'

    detail = verification.model_dump(mode='json', exclude={'review_details'})
    checked = verification.model_copy(update={
        'status': status, 'checked_answer': final, 'claims': claims,
        'source_chunk_ids': list(dict.fromkeys(key for claim in claims for key in claim.source_chunk_ids)),
        'unsupported_claims': [], 'conflicting_claims': [], 'confidence': None, 'components': None,
        'answer_scope': 'LIMITED' if retained else None,
        'warning': ' '.join(dict.fromkeys(filter(None, [verification.warning, notice]))),
        'review_details': {**(verification.review_details or {}), 'draft_verification': detail,
                           'publication_filtered': True,
                           **({'standalone_review': projection_details,
                               'standalone_published': sum(len(group) for group in projection.values())}
                              if projection_details is not None else {}),
                           **({'branch_publication_rejections': branch_rejections} if branch_rejections else {})},
    })
    return _with_question_coverage({**data, 'final': final, 'verification': checked,
                                    'draft': data.get('draft') or answer}, question)


def preserve_answer(execution, question, data, *, contextual):
    """Request-local checkpoint of completed prose, not a streamed partial draft."""
    if question != getattr(getattr(execution, 'task', None), 'user_input', None):
        execution.answer_checkpoint = None
        return
    if (data.get('strategy') not in {'WORKSPACE_QA', 'DOCUMENT_QA', 'GRAPH_QUERY', 'DEEP_ANALYSIS'}
            or not data.get('results') or not str(data.get('final', '')).strip()):
        execution.answer_checkpoint = None
        return
    execution.answer_checkpoint = {'data': deepcopy(data), 'contextual': contextual}


def timed_out_answer(execution):
    """Keep exact completed versions/assessments, never certify unfinished work."""
    saved = getattr(execution, 'answer_checkpoint', None)
    if not saved:
        return None
    from llm_contract import GenerationDeadlineExceeded
    from verifier import unavailable_result, checked_sentences_after_timeout
    data = deepcopy(saved['data'])
    answer = data['final']
    verification = data.get('verification')
    if isinstance(verification, dict):
        verification = VerificationResult.model_validate(verification)
    if verification is None or verification.checked_answer != answer:
        verification = unavailable_result(GenerationDeadlineExceeded()).model_copy(update={
            'checked_answer': answer, 'review_mode': 'CONTEXTUAL' if saved['contextual'] else 'STRICT'})
    if not saved['contextual']:
        selected = checked_sentences_after_timeout(answer, data['results'], verification)
        if selected:
            answer, verification = selected
        else:
            # Strict callers retain their publication policy. Unchecked facts
            # remain in the draft, not the main answer.
            answer = 'Черновик сохранён, но проверка ответа не завершена.'
            previous = verification.model_dump(mode='json')
            verification = unavailable_result(GenerationDeadlineExceeded()).model_copy(update={
                'review_mode': 'STRICT', 'review_details': {'draft_verification': previous}})
    notice = ('Достигнут лимит времени задачи. Ответ сохранён, но сверка не завершена; '
              'непроверенные утверждения не подтверждены.' if verification.status == 'UNAVAILABLE' else
              'Достигнут лимит времени задачи. Сохранены ответ и завершённые оценки сверки.')
    verification = verification.model_copy(update={'checked_answer': answer,
        'warning': ' '.join(dict.fromkeys(filter(None, [verification.warning, notice]))),
        'review_details': {**(verification.review_details or {}), 'task_timeout': True}})
    data.update(final=answer, verification=verification, plan_status='INCOMPLETE')
    return data
