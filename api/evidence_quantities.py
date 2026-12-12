"""Bind explicit elapsed-time limits to the distances in the same statement or row."""

from dataclasses import dataclass
from decimal import Decimal
import re


_DISTANCE_UNIT = r'(?:км|километр\w*|km|м|метр\w*)'
_DISTANCE = re.compile(rf'(?<![\w.,])(?P<number>\d+(?:[.,]\d+)?)\s*(?P<unit>{_DISTANCE_UNIT})\b', re.I)
_SHARED_UNIT = re.compile(rf'(?<![\w.,])(\d+(?:[.,]\d+)?)\s+(?:и|или|and)\s+(\d+(?:[.,]\d+)?)\s*({_DISTANCE_UNIT})\b', re.I)
_OPERATOR = (r'≤|>=|≥|<=|<|>|\\leq?|\\geq?|не\s+(?:более|дольше|позже|дольше\s+чем|менее|меньше)|'
             r'до|максимум|минимум|менее|более')
_LIMIT = re.compile(rf'(?P<operator>{_OPERATOR})\s*(?P<value>\d{{1,4}}:[0-5]\d|'
                    r'\d{{1,4}}\s*(?:мин(?:ут\w*)?|сек(?:унд\w*)?|minutes?|seconds?))\b', re.I)
_TIME_TOPIC = re.compile(r'\b(?:врем\w*|бег\w*|забег\w*|пробежать|time|run\w*)\b', re.I)
_RELATIONS = {'≤': '<=', 'до': '<=', 'максимум': '<=', 'не более': '<=', 'не дольше': '<=',
              'не дольше чем': '<=', 'не позже': '<=', 'не менее': '>=', 'не меньше': '>=',
              '≥': '>=', 'минимум': '>=', 'менее': '<', 'более': '>', r'\le': '<=', r'\leq': '<=',
              r'\ge': '>=', r'\geq': '>='}


@dataclass(frozen=True)
class DistanceLimit:
    meters: Decimal
    relation: str
    seconds: int


def _meters(number, unit):
    factor = 1000 if unit.casefold().startswith(('км', 'кило', 'km')) else 1
    return Decimal(number.replace(',', '.')) * factor


def requested_distances(text):
    """Use explicit distance labels, including two values with a shared unit."""
    if not _TIME_TOPIC.search(text):
        return ()
    labels = [(match.start(), _meters(match['number'], match['unit'])) for match in _DISTANCE.finditer(text)]
    labels.extend((match.start(), _meters(match[1], match[3])) for match in _SHARED_UNIT.finditer(text))
    return tuple(dict.fromkeys(value for _, value in sorted(labels)))


def _seconds(value):
    if ':' in value:
        minutes, seconds = map(int, value.split(':'))
        return minutes * 60 + seconds
    parts = re.fullmatch(r'(\d+)\s*(\w+)', value)
    return int(parts[1]) * (60 if parts[2].casefold().startswith(('мин', 'min')) else 1)


def distance_limits(text, *, time_topic=False):
    # Keep line boundaries so a value from the next row cannot bind to this label.
    plain = re.sub(r'[\$*`]', '', text)
    results = []
    for line in re.split(r'\r?\n|\.{3,}|…+', plain):
        if not (time_topic or _TIME_TOPIC.search(line)):
            continue
        labels = list(_DISTANCE.finditer(line))
        for index, label in enumerate(labels):
            end = labels[index + 1].start() if index + 1 < len(labels) else len(line)
            after = line[label.end():end]
            if boundary := re.search(r'[.!?](?=\s+\S)', after):
                after = after[:boundary.start()]
            limits = list(_LIMIT.finditer(after))
            if len(limits) != 1:
                continue
            limit = limits[0]
            operator = ' '.join(limit['operator'].casefold().split())
            results.append(DistanceLimit(_meters(label['number'], label['unit']),
                                         _RELATIONS.get(operator, operator), _seconds(limit['value'])))
    return tuple(dict.fromkeys(results))


def scope_distance_quote(claim, sources, question):
    """Use the already selected literal rows when they cover every requested pair."""
    needed = set(distance_limits(claim.text, time_topic=bool(requested_distances(question))))
    if not needed or not claim.evidence_quote:
        return False
    quoted = ' '.join(claim.evidence_quote.casefold().split())
    options = []
    for source in sources:
        if source['chunk_id'] not in claim.source_chunk_ids:
            continue
        rows = [line.strip() for line in source['text'].splitlines() if line.strip()
                and ' '.join(line.casefold().split()) in quoted
                and needed.intersection(distance_limits(line, time_topic=True))]
        proof = '\n'.join(rows)
        if needed <= set(distance_limits(proof, time_topic=True)):
            options.append((source['chunk_id'], proof))
    if len(options) != 1:
        return False
    source_id, proof = options[0]
    # Keep one literal span when the rows are contiguous, including original
    # spacing. Otherwise select the two exact rows independently.
    source = next(item['text'] for item in sources if item['chunk_id'] == source_id)
    claim.evidence_quote = proof if proof in source else ' … '.join(proof.splitlines())
    claim.source_chunk_ids = [source_id]
    return True


def distance_evidence_issue(text, quote, predicate, question):
    requested = bool(requested_distances(question))
    needed = set(distance_limits(text, time_topic=requested))
    if not needed:
        return None
    if not needed <= set(distance_limits(quote or '', time_topic=True)):
        return 'numeric_relation_not_in_quote'
    if not needed <= set(distance_limits(predicate or '', time_topic=True)):
        return 'numeric_relation_not_in_audit_span'
    return None
