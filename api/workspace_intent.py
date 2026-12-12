"""Action intent from the user, independent of model confidence and rewrites."""
import re

from command_intent import command_text, negates_comparison, requests_file_open


_DISPLAY = re.compile(
    r'\b(?:прочитай|прочти|read|(?:выведи|покажи)\s+(?:содержим\w*|текст)|show\s+(?:the\s+)?contents?\s+of)'
    r'\s+(?:(?:файл|документ|заметк)\w*\s+|(?:the\s+)?file\s+)?(.+?)\s*[?!]*$', re.I)
_INSIDE = re.compile(
    r'^\s*(?:а\s+)?(?:что\s+(?:внутри|в|написано\s+в|находится\s+в)|'
    r'what\s+(?:is\s+)?(?:inside|in))\s+'
    r'(?P<file_marker>(?:файл|документ|заметк)\w*\s+|(?:the\s+)?file\s+)?(?P<target>.+?)\s*[?!]*$', re.I)
_DIRECTORY_TARGET = re.compile(r'^(?:папк|директор|workspace|воркспейс|folder|directory)\w*\b', re.I)
_PRONOUN_TARGET = re.compile(r'^(?:эт\w*|текущ\w*|данн\w*|нем|нём|ней|его|е[её]|it|this|that)\b', re.I)
_QUOTE_ENDS = {'«': '»', '"': '"', '“': '”', "'": "'", chr(96): chr(96)}


def directory_inventory_target(question):
    """Return the named folder, an empty current-folder target, or None."""
    match = re.fullmatch(
        r'\s*(?:а\s+)?что\s+(?:(?:есть|лежит|находится)\s+)?(?:внутри|в)\s+'
        r'(?:(?:этой|текущей|рабочей|выбранной|данной)\s+)?(?:папке|папки|директории)'
        r'(?:\s+(.+?))?\s*[?!.]*\s*', question, re.I)
    if not match:
        return None
    label = (match[1] or '').strip()
    if not label or label.casefold() in {'сейчас', 'вообще', 'тут', 'здесь'}:
        return ''
    if label.startswith(('«', '"', '“', chr(96))):
        endings = {'«': '»', '"': '"', '“': '”', chr(96): chr(96)}
        return label[1:-1].strip() or None if label[-1] == endings[label[0]] else None
    if re.search(r'[,;!?]|\b(?:перескаж\w*|объясн\w*|расскажи\w*|сравни\w*|опиши\w*|'
                 r'написан\w*|содержан\w*|о\s+ч[её]м)\b', label, re.I):
        return None
    return label


def _quoted_label(text):
    text = text.strip()
    if not text or text[0] not in _QUOTE_ENDS:
        return '', ''
    end = text.find(_QUOTE_ENDS[text[0]], 1)
    if end < 0:
        return '', ''
    label, tail = text[1:end].strip(), text[end + 1:]
    if extension := re.match(r'^\.\w{1,10}(?=\s|[?!.]|$)', tail):
        label += extension[0]
        tail = tail[extension.end():]
    return label, tail.strip(' \t,?!.')


def quoted_file_question(text, *, require_marker=True):
    """An explicit quoted filename followed by a question about its contents."""
    match = _INSIDE.fullmatch(text)
    if match and (match['file_marker'] or not require_marker):
        label, tail = _quoted_label(match['target'])
        if label and tail and not re.fullmatch(r'(?:вкратце|кратко|целиком|в\s+(?:папк|директор)\w*\s+.+)', tail, re.I):
            return label
    return ''


def _literal_target(match, text):
    group = 'target' if match.re is _INSIDE else 1
    if match.re is _INSIDE:
        label, _ = _quoted_label(match.group(group))
        if label:
            return label
    target = match.group(group).strip().rstrip('?!.').strip(' "\'«»`“”')
    if re.fullmatch(r'md|markdown|txt|pdf|docx|html?|csv|tsv|json',target,re.I):
        label=re.search(r'((?:файл|документ|заметк)\w*)\s+$',text[:match.start(group)],re.I)
        if label:target=label[1]+' '+target
    return target


def references_created_file(text: str) -> bool:
    return bool(re.search(r'\b(?:созданн\w*|сохран[её]нн\w*|подготовленн\w*|сконвертированн\w*)\s+'
        r'(?:(?:тобой|вами)\s+)?(?:файл|документ|заметк|копи)\w*\b|'
        r'\b(?:файл|документ|заметк|копи)\w*\s*,?\s+котор\w*\s+(?:ты|вы)\s+'
        r'(?:создал\w*|сохранил\w*|подготовил\w*)\b',command_text(text),re.I))


def asks_last_opened_file(text: str) -> bool:
    return bool(re.fullmatch(r'(?:а\s+)?(?:(?:ты|вы)\s+(?:что|ч[её])|'
        r'(?:что|ч[её]|какой\s+(?:файл|документ))\s+(?:ты|вы))\s+'
        r'(?:(?:вообще|именно|сейчас|только\s+что)\s+)?открыл[аи]?\s*[?!.]*',command_text(text).strip(),re.I))


def display_file_target(text: str, *, allow_unmarked: bool = False) -> str:
    """Return a literal file description; folder requests and pronouns stay separate."""
    commands = command_text(text)
    match = _DISPLAY.search(text)
    if match and not re.search(r'\b(?:прочитай|прочти|read|выведи|покажи|show)\b', commands):
        match = None  # A quoted instruction is data.
    match = match or _INSIDE.search(text)
    if not match or (match.re is _INSIDE and quoted_file_question(text, require_marker=False)):
        return ''
    target = _literal_target(match,text)
    literal = bool(re.search(r'\.\w{1,10}$',target))
    if (match.re is _INSIDE and not allow_unmarked and not match['file_marker']
            and not re.search(r'\.\w{1,10}(?:\s|$)|[/\\]', target)):
        return ''
    if (not target or _DIRECTORY_TARGET.search(target) or (not literal and (
            _PRONOUN_TARGET.search(target) or references_created_file(target)))
            or re.match(r'^(?:о|об|про|about)\b', target, re.I)):
        return ''
    return target


def open_file_target(text: str) -> str:
    if not requests_file_open(text):
        return ''
    match = re.search(r'\b(?:открой(?:те)?|открывай(?:те)?|открыть|open)\s+(?:файл\w*\s+)?(.+?)\s*[?!]*$', text, re.I)
    if not match:
        return ''
    target = _literal_target(match,text)
    literal = bool(re.search(r'\.\w{1,10}$',target))
    if _DIRECTORY_TARGET.search(target) or (not literal and (
            _PRONOUN_TARGET.search(target) or references_created_file(target))):
        return ''
    return target


def is_contents_question(text: str) -> bool:
    return bool(_INSIDE.search(text) and not quoted_file_question(text, require_marker=False))


def references_active_file(text: str) -> bool:
    return bool(re.search(r'\b(?:эт(?:от|ого|ом|ой|у|а|о)|тот|данн\w*)\s+(?:файл|заметк|документ)\w*\b|'
                          r'\b(?:его|е[её])\s+(?:содержим|текст)\w*\b|'
                          r'\b(?:открой(?:те)?|прочитай(?:те)?|прочти(?:те)?|покажи(?:те)?|open|read|show)\s+'
                          r'(?:его|е[её]|it)\b', command_text(text))) or references_created_file(text)


def requests_active_file_read(text: str) -> bool:
    commands = command_text(text)
    return references_active_file(text) and bool(re.search(
        r'(?<!не )\b(?:прочитай|прочти|покажи|read|show)\b',commands))


def permits_workspace_operation(operation: str, original: str) -> bool:
    """A model may choose how to execute an action, but cannot invent the action."""
    text = command_text(original)
    if operation == 'open_file':
        return requests_file_open(original)
    if operation == 'list_file_dates':
        from workspace_planner import WorkspaceOperation, WorkspacePlanner
        plan = WorkspacePlanner().plan(original)
        return bool(plan and any(step.operation == WorkspaceOperation.LIST_FILE_DATES for step in plan.steps))
    if operation == 'find_latest':
        return bool(re.search(r'\b(?:последн\w*|актуальн\w*|свеж\w*|latest|newest)\b', text))
    if operation == 'compare_versions':
        return bool(re.search(r'\b(?:сравн\w*|сопостав\w*|разниц\w*|изменил\w*|compare|difference)\b', text)
                    and not negates_comparison(original))
    if operation == 'list_directory':
        return bool(re.search(r'\b(?:папк|директор|workspace|воркспейс|files|folders|directory)\w*\b|'
                              r'\b(?:список|перечисли|какие)\b.*\bфайл\w*', text))
    return True
