"""Bounded filename choice. Similarity is not a probability or tool authority."""
from dataclasses import dataclass
from collections import Counter
import math
import os
from pathlib import PurePosixPath
import re
import unicodedata

LEXICAL_MIN = .80
LEXICAL_AUTO = .88
SEMANTIC_MIN = .82
SEMANTIC_AUTO = .86
MIN_MARGIN = .08
MAX_NAMES = 2000
MAX_SEMANTIC_NAMES = 128
MAX_LABEL = 180


def enabled():
    return os.getenv('FILE_NAME_MATCHING_ENABLED', 'true').strip().casefold() in {'true', '1', 'yes', 'on'}


def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('ё', 'е')
    return ' '.join(re.findall(r'[^\W_]+', text, re.UNICODE))


def osa_distance(left, right):
    """Restricted Damerau-Levenshtein (optimal string alignment), O(n*m)."""
    previous = list(range(len(right) + 1))
    older = None
    for i, char in enumerate(left, 1):
        row = [i]
        for j, other in enumerate(right, 1):
            value = min(row[-1] + 1, previous[j] + 1, previous[j-1] + (char != other))
            if older is not None and j > 1 and char == right[j-2] and left[i-2] == other:
                value = min(value, older[j-2] + 1)
            row.append(value)
        older, previous = previous, row
    return previous[-1]


def spelling_similarity(left, right, minimum=0):
    if not left or not right:
        return 0.0
    # Edit-distance lower bounds eliminate impossible matches before quadratic DP.
    length = max(len(left), len(right))
    if (min(len(left), len(right)) / length < minimum
            or sum((Counter(left) & Counter(right)).values()) / length < minimum):
        return 0.0
    # Equal word order is not required for a remembered title.
    return max(1 - osa_distance(a, b) / max(len(a), len(b)) for a, b in (
        (left, right), (' '.join(sorted(left.split())), ' '.join(sorted(right.split())))))


@dataclass(frozen=True)
class NameCandidate:
    path: str
    score: float


@dataclass(frozen=True)
class NameMatch:
    status: str  # selected, ambiguous, missing
    candidates: tuple[NameCandidate, ...] = ()
    channel: str = 'lexical'
    limited: bool = False


def decide(ranked, minimum, automatic, channel):
    ranked = sorted(ranked, key=lambda row: (-row.score, row.path.casefold()))
    strong = [row for row in ranked if row.score >= minimum]
    if not strong:
        return NameMatch('missing', channel=channel)
    # Multiple strong files always need a choice, even with a dominant first.
    if len(strong) > 1:
        return NameMatch('ambiguous', tuple(strong), channel)
    first = strong[0]
    close = [row for row in ranked[1:] if first.score - row.score < MIN_MARGIN]
    if first.score >= automatic and not close:
        return NameMatch('selected', (first,), channel)
    return NameMatch('ambiguous', tuple([first] + close), channel)


def match_names(label, paths, semantic_scorer=None):
    """Only supplied real candidates; never take an argmax without a threshold.

    Caller supplies already scoped/accessible filenames. Large/incomplete sets
    must not acquire an automatic choice from a truncated semantic shortlist.
    """
    from llm_contract import check_execution
    check_execution()
    label = label.strip().replace('\\', '/')
    paths = list(dict.fromkeys(paths))
    if (not label or len(label) > MAX_LABEL or label.startswith('/') or ':' in label
            or '..' in PurePosixPath(label).parts or len(paths) > MAX_NAMES):
        return NameMatch('missing', limited=len(paths) > MAX_NAMES)
    requested = PurePosixPath(label)
    extension = requested.suffix.casefold()
    stem = requested.stem if extension else requested.name
    numbers = re.findall(r'\d+', stem)
    text = normalize(stem)
    if not text or len(text) < 4:
        return NameMatch('missing')
    parent = requested.parent.as_posix()
    eligible = []
    for path in paths:
        check_execution()
        candidate = PurePosixPath(path)
        if (extension and candidate.suffix.casefold() != extension
                or numbers != re.findall(r'\d+', candidate.stem)
                or parent != '.' and candidate.parent.as_posix().casefold() != parent.casefold()
                or len(candidate.stem) > MAX_LABEL):
            continue
        eligible.append((path, candidate.stem))
    lexical = []
    for path, name in eligible:
        check_execution()
        normalized = normalize(name)
        score = spelling_similarity(text, normalized, LEXICAL_MIN)
        # Preserve remembered title fragments, but consider every compatible
        # filename before deciding uniqueness. Two complete substantial words
        # are required; one generic noun must not choose an arbitrary document.
        substantial = [word for word in text.split() if len(word) >= 4 and not word.isdigit()]
        if len(substantial) >= 2 and f' {text} ' in f' {normalized} ':
            score = 1.0  # Full coverage of a literal multiword title fragment.
        lexical.append(NameCandidate(path, score))
    choice = decide(lexical, LEXICAL_MIN, LEXICAL_AUTO, 'lexical')
    if choice.status != 'missing' or extension or not semantic_scorer or len(text.split()) < 2:
        return choice
    if len(eligible) > MAX_SEMANTIC_NAMES:
        return NameMatch('missing', limited=True)
    if not eligible:
        return choice
    scores = semantic_scorer(stem, [name for _, name in eligible])
    check_execution()
    if scores is None or len(scores) != len(eligible):
        return choice
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in scores):
        return choice
    return decide([NameCandidate(path, max(-1., min(1., score)))
                   for (path, _), score in zip(eligible, scores)],
                  SEMANTIC_MIN, SEMANTIC_AUTO, 'semantic')
