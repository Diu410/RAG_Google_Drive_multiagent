"""Literal quotation and temporal consistency guards for source review.

Dictionary morphology is used only for unambiguous Russian finite verbs and
literal noun anchors. Ambiguity and unsupported constructions stay with the
semantic auditor; a matching tense cannot certify an assertion.
"""
from functools import lru_cache
from difflib import SequenceMatcher
from pathlib import Path
import re

from text_normalization import lexical_key


_QUOTED = re.compile(r'«([^»\n]+)»|“([^”\n]+)”|"([^"\n]+)"')
_DOCUMENT = re.compile(r'\b(?:в|из|по)\s+(?:этой\s+|данно\w*\s+)?(?:заметк|текст|файл|источник|документ)\w*\b', re.I)
_REPORTING = re.compile(r'\b(?:сказан\w*|говор\w*|написан\w*|пиш\w*|цитир\w*|утвержда\w*)\b', re.I)
_TIME_QUESTION = re.compile(r'\bкогда\s+(?:(?:нужно|следует|лучше|надо)\s+)?(?:начин\w*|начат\w*|приступ\w*|дела\w*)\b', re.I)
_NOT_NOW = re.compile(r'\bне\s+сейчас\b', re.I)
_NO_DELAY = re.compile(r'\bне\s+откладыва\w*\b|\bесли\s+не\s+\w+\s+сейчас\b', re.I)
_TIMING = re.compile(r'\b(?:сейчас|немедленно|сразу|откладыва\w*)\b', re.I)
_SPEAKER_DEADLINE = re.compile(r'\b(до|после)\s+([а-яё]+)\s+(?:автора|рассказчика|говорящего|отправителя)\b', re.I)
_POSSESSIVE_DEADLINE = re.compile(r'\b(до|после)\s+(твоей|твоего|вашей|вашего|моей|моего|нашей|нашего)\s+([а-яё]+)\b', re.I)


def _literal_form(text):
    return ' '.join(text.casefold().replace('ё', 'е').split())


def recipient_deadline_issue(text, quote, predicate):
    """An auditor's affirmative verdict cannot swap the owner of the deadline."""
    claimed = list(_SPEAKER_DEADLINE.finditer(_literal_form(text)))
    if not claimed:
        return None
    quoted = _literal_form(quote or '')
    addressed, spoken = set(), set()
    for match in _POSSESSIVE_DEADLINE.finditer(_literal_form(predicate)):
        if match[0] in quoted:
            owners = addressed if match[2].startswith(('тво', 'ваш')) else spoken
            owners.add((match[1], lexical_key(match[3])))
    if any((match[1], lexical_key(match[2])) in addressed - spoken and match[0] not in quoted for match in claimed):
        return 'recipient_ownership'
    return None


def quoted_document_issue(text, quote, sources):
    """An attributed direct quotation must be present in this claim's own citation."""
    if not (_DOCUMENT.search(text) and _REPORTING.search(text)):
        return None
    paths = [Path((source.get('metadata') or {}).get('source') or '') for source in sources]
    titles = {_literal_form(name) for path in paths for name in (path.name, path.stem)}
    selected = _literal_form(quote or '')
    for match in _QUOTED.finditer(text):
        words = _literal_form(next(group for group in match.groups() if group is not None))
        if words not in titles and not re.search(r'(?<!\w)' + re.escape(words) + r'(?!\w)', selected):
            return 'direct_quote_not_in_citation'
    return None


def ambiguous_timing_quotes(question, sources):
    if not _TIME_QUESTION.search(question):
        return ()
    readings = {}
    for source in sources:
        for line in source['text'].splitlines():
            if _NOT_NOW.search(line) and _NO_DELAY.search(line):
                quote = re.sub(r'^\s*\d+[.)]\s+', '', line).strip().rstrip('.!?')
                if 0 < len(quote) <= 220:
                    readings.setdefault(quote, source['chunk_id'])
    return tuple((source_id, quote) for quote, source_id in readings.items())


def ambiguous_timing_issue(text, question, sources):
    if not _TIMING.search(text) or not ambiguous_timing_quotes(question, sources):
        return None
    if not preserves_timing_ambiguity(text):
        return 'ambiguous_start_time'
    return None


def preserves_timing_ambiguity(text):
    return bool(_NOT_NOW.search(text) and _NO_DELAY.search(text))


@lru_cache(maxsize=1)
def _analyzer():
    from pymorphy3 import MorphAnalyzer
    return MorphAnalyzer(lang='ru')


@lru_cache(maxsize=8192)
def _word(word):
    parses = _analyzer().parse(word.casefold())
    known = [p for p in parses if p.is_known]
    if not known:
        return None, None, None
    poses = {str(p.tag.POS) for p in known}
    lemmas = {p.normal_form for p in known}
    if len(poses) != 1 or len(lemmas) != 1:
        return None, None, None
    pos, lemma = next(iter(poses)), next(iter(lemmas))
    tenses = {str(p.tag.tense) for p in known}
    tense = next(iter(tenses)) if pos == 'VERB' and len(tenses) == 1 else None
    return pos, tense, lemma


def _records(text):
    tokens = re.findall(r'[а-яё]+|[.!?;,\n…]', text.casefold())
    records = []
    for index, word in enumerate(tokens):
        pos, tense, lemma = _word(word)
        if pos != 'VERB' or tense not in {'pres', 'futr'}:
            continue
        objects = set()
        for following in tokens[index+1:index+13]:
            if following in '.!?;,\n…':
                break
            next_pos, _, next_lemma = _word(following)
            if next_pos == 'VERB':
                break
            if next_pos == 'INFN' and tense == 'futr' and lemma == 'быть':
                lemma = next_lemma  # Explicit auxiliary future, not a new fact.
            if next_pos == 'NOUN':
                objects.add(next_lemma)
        if objects:
            records.append({'word':word,'lemma':lemma,'tense':tense,'objects':objects})
    return records


def _same_form_family(left, right):
    if left == right:
        return True
    # Recognise only close regular aspect forms. This is NOT a thesaurus or a
    # proof of equivalence: a shared literal object and no present counterpart
    # are also required before the guard may reject the temporal projection.
    return (left[:3] == right[:3] and abs(len(left)-len(right)) <= 2
            and SequenceMatcher(None,left,right).ratio() >= .85)


def future_as_present(claim, quote):
    """Return the explicit conflicting forms, or None (not 'supported')."""
    sources = _records(quote)
    future = [row for row in sources if row['tense'] == 'futr']
    if not future:
        return None
    for target in _records(claim):
        if target['tense'] != 'pres':
            continue
        matches = [row for row in future if _same_form_family(target['lemma'],row['lemma'])
                   and target['objects'] & row['objects']]
        if not matches:
            continue
        anchors = set().union(*(target['objects'] & row['objects'] for row in matches))
        if any(row['tense']=='pres' and _same_form_family(target['lemma'],row['lemma'])
               and anchors & row['objects'] for row in sources):
            continue
        return {'claim_verb':target['word'],'source_verbs':sorted({row['word'] for row in matches}),
                'noun_anchors':sorted(anchors)}
    return None
