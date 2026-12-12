"""Bind literal evidence to an explicitly numbered narrative outcome."""
import re

from text_normalization import lexical_key, normalize_term


_ORDINAL = (r'перв(?:ый|ая|ое|ой|ом|ую|ого)|втор(?:ой|ая|ое|ом|ую|ого)|'
            r'трет(?:ий|ья|ье|ьей|ьем|ьём|ью|ьего)|first|second|third|[1-9](?:-й|-я)?')
_KIND = r'исход\w*|концовк\w*|ветк\w*|финал\w*|ending\w*|outcome\w*'
_LABEL = rf'(?:(?P<before>{_ORDINAL})\s+(?:{_KIND})|(?:{_KIND})\s+(?:№\s*)?(?P<after>{_ORDINAL}))'
_REFERENCE = re.compile(rf'\b{_LABEL}\b', re.I)
_HEADER = re.compile(rf'(?:^[ \t]*|(?<=[.!?;])[ \t]+)(?:#{{1,6}}[ \t]+)?(?:[-*+][ \t]+)?'
                     rf'(?:\*\*)?{_LABEL}\b(?:\*\*)?[ \t]*(?:[:—–][ \t]*(?:\*\*)?|(?=\r?$))', re.I | re.M)
_INLINE = re.compile(rf'(?:^[ \t]*|(?<=[.!?])[ \t]+)(?:в|во)[ \t]+{_LABEL}\b[ \t]+(?=\w)', re.I | re.M)
_SENTENCE_END = re.compile(r'[.!?](?=\s|$)|\r?\n')
_HEADING = re.compile(r'(?m)^[ \t]*#{1,6}\s')
_BLANK = re.compile(r'\r?\n[ \t]*\r?\n')
_ELLIPSIS = re.compile(r'\.{3,}|…+')
_BOTH = re.compile(r'\b(?:об[аеих]+|две|два|both|two)\s+(?:концовк\w*|ветк\w*|исход\w*|финал\w*|endings|outcomes)\b', re.I)
_OTHER = re.compile(rf'\b(?:а|и)\s+(?:в|во)\s+({_ORDINAL})(?=[?.,!]|\s*$)', re.I)
_COORDINATED = re.compile(rf'\b({_ORDINAL})\s+(?:и|and)\s+({_ORDINAL})\s+(?:{_KIND})\b', re.I)
_SUBQUESTION = re.compile(r'[^?!.]+')
_TOPIC_NOUN = re.compile(r'\b(?:с|со|о|об)\s+([а-яё]{3,})\b', re.I)
_STOP = {'герой', 'персонаж', 'сюжет', 'происходит', 'оказывается', 'потом', 'когда',
         'главный', 'самый', 'этой', 'этого', 'этом', 'этот', 'здесь', 'свою', 'свой', 'своей',
         'либо', 'который', 'которые', 'снова', 'hero', 'character', 'then', 'that', 'with'}


def _number(label):
    label = label.casefold()
    if label[0].isdigit():
        return int(label[0])
    return {'пер': 1, 'вто': 2, 'тре': 3, 'fir': 1, 'sec': 2, 'thi': 3}[label[:3]]


def branch_numbers(text):
    return tuple(dict.fromkeys(_number(match['before'] or match['after']) for match in _REFERENCE.finditer(text)))


def requested_branches(question):
    numbers = branch_numbers(question)
    if coordinated := _COORDINATED.search(question):
        return tuple(dict.fromkeys((_number(coordinated[1]), _number(coordinated[2]), *numbers)))
    if len(numbers) < 2 and _BOTH.search(question):
        return (1, 2)
    if len(numbers) == 1:
        return tuple(dict.fromkeys((*numbers, *(_number(m[1]) for m in _OTHER.finditer(question)))))
    return numbers


def branch_topics(question):
    """Keep a named subquestion attached to its explicit outcome."""
    result = []
    for match in _SUBQUESTION.finditer(question):
        clause = match[0].strip()
        if not re.search(r'\b(?:что|как)\b', clause, re.I):
            continue
        subjects = list(_TOPIC_NOUN.finditer(clause))
        numbers = requested_branches(clause)
        if subjects and numbers:
            subject = subjects[-1][1]
            stem = re.sub(r'(?:ом|ем|ой|ей)$', '', lexical_key(subject)) if len(subject) >= 5 else lexical_key(subject)
            # A clause may also ask “and where in the other ending”. The first
            # explicit outcome governs the preceding named object.
            result.append((numbers[0], stem[:4], clause))
    return tuple(dict.fromkeys(result))


def branch_topic_matches(text, stem):
    return any(normalize_term(word).startswith(stem) or lexical_key(word).startswith(stem)
               for word in re.findall(r'[^\W\d_]+', text))


def _section_ranges(text):
    headers = list(_HEADER.finditer(text))
    heading_offsets = [match.start() for match in _HEADING.finditer(text)]
    for index, header in enumerate(headers):
        stop = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        stop = next((offset for offset in heading_offsets if header.end() < offset < stop), stop)
        start = header.end()
        current_line = text.find('\n', start, stop)
        if current_line >= 0 and text[start:current_line].strip():
            stop = current_line
        else:
            while start < stop and text[start].isspace():
                start += 1
            if separator := _BLANK.search(text, start, stop):
                stop = separator.start()
        if start < stop:
            yield _number(header['before'] or header['after']), header.start(), start, stop


def literal_branch_ranges(text):
    return tuple((number, label, stop) for number, label, _, stop in _section_ranges(text))


def branch_body_quotes(sources, number, topic):
    readings = {}
    for source in sources:
        for branch, _, start, end in _section_ranges(source['text']):
            if branch == number:
                quote = source['text'][start:end].strip().rstrip('.!?')
                if 0 < len(quote) <= 440 and branch_topic_matches(quote, topic):
                    readings.setdefault(quote, source['chunk_id'])
    return tuple((source_id, quote) for quote, source_id in readings.items())


def branch_writer_blocks(sources, branches):
    """Send the unambiguous numbered scenes to the writer, keeping full sources for review."""
    readings = {}
    for source in sources:
        for number, start, end in literal_branch_ranges(source['text']):
            if number in branches:
                text = source['text'][start:end].strip()
                readings.setdefault(number, {}).setdefault(text, source['metadata']['source'])
    if not branches or any(len(readings.get(number, {})) != 1 for number in branches):
        return []
    return [f'Файл {path}:\n{text}' for number in branches for text, path in readings[number].items()]


def _sections(text):
    headings = list(_section_ranges(text))
    yield from ((number, start, stop) for number, _, start, stop in headings)
    for label in _INLINE.finditer(text):
        if any(start <= label.start() < stop for _, start, _, stop in headings):
            continue
        start = label.end()
        boundary = _SENTENCE_END.search(text, start)
        stop = boundary.start() if boundary else len(text)
        if start < stop and not _REFERENCE.search(text, start, stop):
            yield _number(label['before'] or label['after']), start, stop


def _literal_patterns(text):
    for part in _ELLIPSIS.split(text or ''):
        words = part.strip(' \t\r\n"\'«»„“”‘’.,;:').split()
        if words:
            yield re.compile(r'\s+'.join(map(re.escape, words)), re.I)


def _keys(text):
    return {lexical_key(word)[:5] for word in re.findall(r'[^\W\d_]{3,}', text.casefold())
            if word not in _STOP}


def _quote_sections(quote, source_texts, predicate):
    patterns = list(_literal_patterns(quote))
    predicate_patterns = list(_literal_patterns(predicate))
    scoped, audited, alternatives = {}, {}, {}
    saw_literal_predicate = False
    for text in source_texts:
        sections = list(_sections(text))
        for number, start, end in sections:
            alternatives.setdefault(number, []).append(text[start:end])
        for pattern in patterns:
            for match in pattern.finditer(text):
                matches = [piece for p in predicate_patterns for piece in p.finditer(text, match.start(), match.end())]
                saw_literal_predicate |= bool(matches)
                for number, start, end in sections:
                    left, right = max(start, match.start()), min(end, match.end())
                    if left < right:
                        scoped.setdefault(number, []).append(text[left:right])
                    for piece in matches:
                        left, right = max(start, piece.start()), min(end, piece.end())
                        if left < right:
                            audited.setdefault(number, []).append(text[left:right])
    return scoped, audited if saw_literal_predicate else scoped, alternatives


def branch_evidence_issue(text, quote, source_texts, *, predicate='', inherited=None):
    """Reject scope and literal event mismatches before trusting entailment."""
    matches = list(_REFERENCE.finditer(text))
    if not matches and inherited is None:
        return None
    clauses = [(_number(match['before'] or match['after']),
                text[match.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip(' ,:—–'))
               for i, match in enumerate(matches)] or [(inherited, text)]
    scoped, audited, alternatives = _quote_sections(quote, source_texts, predicate)
    for number, clause in clauses:
        if number not in scoped:
            return {'branch': number, 'reason': 'missing_branch_quote'}
        claim_keys = _keys(clause) or _keys(_REFERENCE.sub('', text))
        own = _keys(' '.join(alternatives[number]))
        other = _keys(' '.join(part for key, parts in alternatives.items() if key != number for part in parts))
        audited_keys = _keys(' '.join(audited.get(number, ())))
        if not (claim_keys & audited_keys) or (claim_keys & other) - own:
            return {'branch': number, 'reason': 'event_not_in_branch'}
    return None


def scope_branch_quote(claim, sources, question):
    """Keep the literal slice of the selected quote before semantic comparison."""
    numbers = branch_numbers(claim.text) or requested_branches(question)
    if len(numbers) != 1 or not claim.evidence_quote:
        return
    number = numbers[0]
    pieces, ids = [], []
    for source in sources:
        if source['chunk_id'] not in claim.source_chunk_ids:
            continue
        scoped, _, _ = _quote_sections(claim.evidence_quote, (source['text'],), '')
        branch_pieces = [part.strip() for part in scoped.get(number, ()) if len(part.strip()) >= 12]
        if branch_pieces:
            pieces.extend(branch_pieces)
            ids.append(source['chunk_id'])
    if pieces:
        claim.evidence_quote = ' … '.join(dict.fromkeys(pieces))
        claim.source_chunk_ids = ids
