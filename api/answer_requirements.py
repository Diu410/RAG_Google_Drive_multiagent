"""Explicit parts of short source questions and their coverage in checked claims."""

from dataclasses import dataclass
from decimal import Decimal
import re

from branch_evidence import branch_numbers, branch_topic_matches, branch_topics, requested_branches
from command_intent import command_text
from evidence_quantities import distance_limits, requested_distances
from text_normalization import lexical_key


_DURATION_UNIT = r'лет|год\w*|месяц\w*|недел\w*|дн(?:ей|я)|день|час\w*|минут\w*|секунд\w*'
_DURATION_QUESTION = re.compile(rf'\b(?:через|спустя|за)\s+сколько\s+(?:{_DURATION_UNIT})\b', re.I)
_EVENT_QUESTION = re.compile(r'\b(после|до)\s+како(?:го|й)\s+(?:событи\w*|релиз\w*|запуск\w*|этап\w*|войн\w*)\b', re.I)
_AMOUNT = r'\d{1,8}|(?:одн\w*|дв[ае]|тр[иеи]|четыре|пять|шесть|семь|восемь|девять|десять|сто|двести|триста|четыреста|пятьсот)'
_DURATION = re.compile(rf'\b(?:через|спустя|за)\s+(?P<value>{_AMOUNT})\s+(?P<unit>{_DURATION_UNIT})\b', re.I)
_EVENT = re.compile(r'\b(?P<direction>после|спустя|до)\s+(?P<event>[^,.;!?…\n]{2,100})', re.I)
_ORDINAL = re.compile(r'^(?:№\s*)?(\d+)(?:[-‑–]?(?:й|я|е|ой|ей|го))?\b|^(перв\w*|втор\w*|трет\w*)\b', re.I)
_HEDGE = re.compile(r'\b(?:если|при\s+условии|возможно|вероятно|например|предполож\w*|не|только|кроме|либо)\b', re.I)
_DURATION_UNITS = {'лет': 'год', 'год': 'год', 'дн': 'день', 'ден': 'день', 'мес': 'месяц',
                   'нед': 'неделя', 'час': 'час', 'мин': 'минута', 'сек': 'секунда'}
_DURATION_WORDS = {'две': 2, 'два': 2, 'три': 3, 'четыре': 4, 'пять': 5, 'шесть': 6, 'семь': 7,
                   'восемь': 8, 'девять': 9, 'десять': 10, 'сто': 100, 'двести': 200,
                   'триста': 300, 'четыреста': 400, 'пятьсот': 500}


@dataclass(frozen=True)
class QuestionPart:
    id: str
    asked: str
    kind: str
    target: str | int | Decimal | tuple[int, str] | None = None


@dataclass(frozen=True)
class Timeline:
    duration: str
    direction: str
    event: str
    source_id: str
    quote: str


def question_parts(question):
    command = command_text(question)
    if (duration := _DURATION_QUESTION.search(command)) and (event := _EVENT_QUESTION.search(command)):
        return (QuestionPart('duration', duration[0], 'duration'),
                QuestionPart('event', event[0], 'named_event', event[1].casefold()))
    distances = requested_distances(command)
    if len(distances) > 1 and re.search(r'\b(?:предельн\w*|норматив\w*|границ\w*|лимит\w*|предел\w*)\b', command):
        result = []
        for distance in distances:
            label = f'{distance / 1000:f} км' if distance >= 1000 else f'{distance:f} м'
            result.append(QuestionPart(f'distance_{distance:f}m', f'предельное время для {label}',
                                       'distance_limit', distance))
        if re.search(r'\b(?:их|этого|этих\s+значений)\s+смысл\b', command):
            result.append(QuestionPart('meaning', 'смысл предельного времени в документе', 'limit_meaning'))
        return tuple(result)
    branches = requested_branches(command)
    if len(branches) > 1:
        general = [QuestionPart(f'branch_{number}', f'событие в концовке №{number}', 'branch', number)
                   for number in branches]
        explicit = [QuestionPart(f'branch_{number}_{stem}', asked, 'branch_topic', (number, stem))
                    for number, stem, asked in branch_topics(command)]
        return tuple(general + explicit)
    return ()


def question_parts_instruction(question):
    parts = question_parts(question)
    if not parts:
        return ''
    advice = {'duration': 'Назови связанное событие полностью и сохрани его порядковое число из текста. ',
              'distance_limit': 'Каждый предел свяжи с его параметром, знаком и единицей. ',
              'branch': 'В каждой ветке ответь на все подзапросы о ней, включая вопросы после первого знака вопроса. '}
    return (' Запрошенные части ответа — ' + ', '.join(part.asked for part in parts) + '. '
            + advice.get(parts[0].kind, '') + 'Обозначь пробел отдельно от проверяемых сведений.')


def _event_key(event):
    words = event.casefold().split()
    ordinal = _ORDINAL.match(event)
    if ordinal:
        number = ordinal[1] or {'пер': '1', 'вто': '2', 'тре': '3'}[ordinal[2].casefold()[:3]]
        return (number, *(lexical_key(word)[:5] for word in event[ordinal.end():].split()))
    return tuple(lexical_key(word)[:5] for word in words)


def _named_event(event):
    return bool(_ORDINAL.match(event) or len(_event_key(event)) > 1)


def _period_key(period):
    value, unit = period.casefold().split(maxsplit=1)
    amount = int(value) if value.isdecimal() else 1 if value.startswith('одн') else _DURATION_WORDS.get(value, value)
    family = next((name for prefix, name in _DURATION_UNITS.items() if unit.startswith(prefix)), unit)
    return amount, family


def timeline_key(timeline):
    return _period_key(timeline.duration), timeline.direction, _event_key(timeline.event)


def _literal_event(match):
    return re.split(r'\s+(?:затем|когда|где|которая|который|которое|при|из-за|'
                    r'[а-яё]+(?:лись|лась|лось|лся|ются|ется|али|яли|или|ели|ули|ыли))\s+',
                    match['event'] + ' ', 1, re.I)[0].strip()


def _direction(match):
    return 'до' if match['direction'].casefold() == 'до' else 'после'


def timelines(sources, direction):
    """Find explicit timeline pairs in one literal span. Repeated rival names stay ambiguous."""
    readings = {}
    for source in sources:
        text = source['text']
        events = [(match, _literal_event(match)) for match in _EVENT.finditer(text)
                  if _direction(match) == direction and not _HEDGE.search(match['event'])]
        for duration in _DURATION.finditer(text):
            # A temporal anchor must follow the period in that sentence. A bare
            # event noun can point back to a named event of the same kind.
            after = text[duration.end():duration.end() + 104]
            relation = _EVENT.match(after.lstrip())
            if not relation or _direction(relation) != direction:
                continue
            event = _literal_event(relation)
            previous = re.split(r'[.!?\n]', text[max(0, duration.start() - 180):duration.start()])[-1]
            if _HEDGE.search(relation['event']) or _HEDGE.search(previous):
                continue
            end = duration.end() + len(after) - len(after.lstrip()) + relation.start('event') + len(event)
            start = duration.start()
            if not _named_event(event):
                kind = _event_key(event)
                earlier = [(match, name) for match, name in events if _named_event(name)
                           and _event_key(name)[-1:] == kind and match.end() <= start
                           and start - match.start() <= 500]
                if len({_event_key(name) for _, name in earlier}) != 1:
                    continue
                before, event = earlier[-1]
                start = before.start()
            period = f'{duration["value"]} {duration["unit"]}'
            quote = text[start:end]
            if _HEDGE.search(quote):
                continue
            reading = Timeline(period, direction, event, source['chunk_id'], quote)
            readings.setdefault((timeline_key(reading), reading.source_id), reading)
    return tuple(readings.values())


def timeline_evidence_issue(question, text, quote):
    requested = next((part for part in question_parts(question) if part.kind == 'named_event'), None)
    if not requested:
        return None
    assertions = {timeline_key(row) for row in timelines([{'chunk_id': '', 'text': text}], requested.target)}
    if assertions:
        proof = {timeline_key(row) for row in timelines([{'chunk_id': '', 'text': quote or ''}], requested.target)}
        if not assertions <= proof:
            return 'timeline_relation_not_in_quote'
    return None


def question_coverage(question, claims, sources):
    parts = question_parts(question)
    if not parts:
        return None
    accepted = [item for item in claims if item.status == 'SUPPORTED' and item.relevant_to_question]
    requested_event = next((part for part in parts if part.kind == 'named_event'), None)
    named = timelines(sources, requested_event.target) if requested_event else ()
    limits = [limit for claim in accepted for limit in distance_limits(claim.text, time_topic=True)]
    covered = []
    for part in parts:
        if part.kind == 'duration':
            present = any(not named or any(wanted.source_id in claim.source_chunk_ids
                          and _period_key(wanted.duration) == _period_key(f'{period["value"]} {period["unit"]}')
                          for wanted in named) for claim in accepted for period in _DURATION.finditer(claim.text))
        elif part.kind == 'named_event':
            present = any(any(timeline_key(row) == timeline_key(wanted) and
                          wanted.source_id in claim.source_chunk_ids for wanted in named)
                          for claim in accepted for row in timelines([{'text': claim.text, 'chunk_id': ''}], part.target))
        elif part.kind == 'distance_limit':
            present = any(limit.meters == part.target for limit in limits)
        elif part.kind == 'limit_meaning':
            present = any(limit.relation in {'<=', '<'} for limit in limits)
        elif part.kind == 'branch_topic':
            number, stem = part.target
            present = any(number in branch_numbers(claim.text) and branch_topic_matches(claim.text, stem)
                          for claim in accepted)
        else:
            present = any(part.target in branch_numbers(claim.text) for claim in accepted)
        covered.append({'id': part.id, 'asked': part.asked, 'covered': bool(present)})
    return {'parts': covered, 'complete': all(part['covered'] for part in covered)}
