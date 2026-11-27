"""Resolve single desktop requests from the user's original wording."""
import re
from urllib.parse import urlencode

from command_intent import command_text
from file_name_matching import osa_distance
from windows_desktop import APP_ALIASES, normalized


SITES = {
    'https://www.youtube.com/': ('youtube', 'you tube', 'yutub', 'ютуб', 'ютюб', 'ютубчик'),
    'https://www.google.com/': ('google', 'гугл'),
    'https://yandex.ru/': ('yandex', 'яндекс'),
    'https://ru.wikipedia.org/': ('wikipedia', 'википедия', 'википедию', 'вики'),
    'https://github.com/': ('github', 'гитхаб', 'гитхабе'),
    'https://vk.com/': ('вконтакте', 'вк', 'vk'),
    'https://rutube.ru/': ('rutube', 'рутуб'),
    'https://www.ozon.ru/': ('ozon', 'озон'),
    'https://www.instagram.com/': ('instagram', 'инстаграм', 'инста'),
    'https://web.telegram.org/': ('telegram', 'телеграм', 'telegram web', 'телеграм веб', 'веб телеграм'),
}
_OPEN = r'(?:открой(?:те)?|открыть|запусти(?:те)?|запустить)'
_SHOW = r'(?:покажи(?:те)?|показать|выведи(?:те)?|вывести|скажи(?:те)?|посмотри(?:те)?)'
_POLITE = r'(?:(?:можешь|можете|мог\s+бы|хочу|(?:мне\s+)?нужно|надо|прошу|давай|пожалуйста)[, ]+)*'
_DOMAIN = re.compile(
    r'(?:[a-zа-яё0-9](?:[a-zа-яё0-9-]{0,61}[a-zа-яё0-9])?\.)+'
    r'(?:com|org|net|ru|рф|io|dev|app|edu|gov|test|co|ai|me|info|tv)(?::\d{1,5})?(?:[/?#][^\s]*)?', re.I)
_LOCAL_NAME = re.compile(
    r'\b(?:файл|документ|заметк|отч[её]т|каталог|папк|директор|проводник|терминал|консол|командн|'
    r'браузер|сайт|страниц|приложен|программ|блокнот|проект|редактор|таблиц|картинк|'
    r'окно|парол|секрет|токен|уч[её]тн|настройк|договор|смет|черновик|резюме|'
    r'последн|перв|втор|трет|предыдущ|текущ|этот|его|е[её])\w*\b', re.I)
_CURRENT_FILE = re.compile(
    r'(?:этот|этого|этим|текущ(?:ий|его|им)|активн(?:ый|ого|ым)|выбранн(?:ый|ого|ым))\s+файл(?:а|ом)?|его', re.I)
_FILE_HINT = re.compile(r'\bфайл(?:а|ом)?\b|[/\\]|\.[a-zа-я0-9]{1,12}$', re.I)
_RU_KEYS = str.maketrans('йцукенгшщзхъфывапролджэячсмитьбю', 'qwertyuiop[]asdfghjkl;\'zxcvbnm,.')


def system_advice_followup(question):
    return bool(re.fullmatch(r'(?:а\s+)?как\s+(?:это\s+)?(?:можно\s+)?(?:оптимизировать|улучшить|исправить)'
                             r'|(?:а\s+)?что\s+(?:с этим\s+)?(?:можно\s+)?сделать', question.strip().rstrip('?.!'), re.I))


def _argument(value):
    value = value.strip()
    if len(value) >= 2 and (value[0], value[-1]) in {('"', '"'), ('«', '»'), ('“', '”'), (chr(96), chr(96)), ("'", "'")}:
        return value[1:-1].strip()
    return value


def _command(text, verb):
    for template in (rf'{verb}(?:[, ]+пожалуйста,?)?\s+(.+)', rf'(.+?)\s+{verb}'):
        match = re.fullmatch(template, text, re.I)
        if match:
            return match[1].strip()
    return ''


def site_address(target):
    if re.match(r'https?://', target, re.I):
        return target
    if _DOMAIN.fullmatch(target):
        return 'https://' + target
    name = ' '.join(target.casefold().split())
    for url, aliases in SITES.items():
        if name in aliases or name.translate(_RU_KEYS) in aliases:
            return url
    if not re.fullmatch(r'[а-яё]{4,13}|[a-z]{5,13}', name):
        return ''
    matches = {
        url for url, aliases in SITES.items() for alias in aliases
        if len(alias) >= 4 and alias[:2] == name[:2] and osa_distance(name, alias) == 1
    }
    return next(iter(matches)) if len(matches) == 1 else ''


def _web_search(target):
    if target and len(target) <= 240 and all(char.isprintable() for char in target):
        return 'web', target
    return None


def _literal_file(value):
    value = _argument(value)
    return '' if _CURRENT_FILE.fullmatch(value) else value


def _observation(phrase, show):
    if re.fullmatch(r'(?:что ты умеешь (?:на компьютере|с локальным окружением)|'
                    r'какие (?:есть )?(?:локальные|системные) команды)', phrase, re.I):
        return 'help', ''
    pdf = re.fullmatch(r'(?:(?:есть(?: ли)?|появился(?: ли)?|появились(?: ли)?)\s+(?:в папке\s+)?'
                       r'(?:нов(?:ый|ые) )?pdf(?:[- ]файл(?:ы)?)?'
                       r'|(?:покажи|найди|какой) (?:самый )?(?:новый|свежий|последний) pdf(?:[- ]файл)?)'
                       r'(?:\s+в папке(?:\s+(.+))?)?', phrase, re.I)
    if pdf:
        return 'pdf_status', _argument(pdf[1] or '')
    if re.fullmatch(r'(?:какая|какова) (?:сейчас |текущая )?загрузка (?:системы|компьютера|процессора|cpu)'
                    r'|(?:насколько|как сильно) (?:сейчас )?загружен(?:а)? (?:компьютер|система|процессор)', phrase, re.I):
        return 'system', ''
    if re.fullmatch(r'(?:почему|отчего) (?:сейчас )?(?:(?:тормозит|лагает) (?:мой )?(?:компьютер|комп|пк|система)'
                    r'|(?:мой )?(?:компьютер|комп|пк|система) (?:сейчас )?(?:тормозит|лагает))'
                    r'|(?:что|какие процессы) (?:сейчас )?груз(?:ит|ят) (?:компьютер|комп|пк|систему|процессор|память|диск)', phrase, re.I) or re.fullmatch(
                        r'(?:причину тормозов|что (?:сейчас )?грузит компьютер|нагрузку по процессам)', show, re.I):
        return 'diagnose', ''
    if re.fullmatch(r'(?:список |установленные )?приложени(?:я|й)', show, re.I) or re.fullmatch(
            r'какие приложения (?:у меня )?установлены', phrase, re.I):
        return 'apps', ''
    if re.fullmatch(r'(?:список |открытые )?ок(?:на|он)', show, re.I) or re.fullmatch(
            r'какие окна (?:сейчас )?открыты', phrase, re.I):
        return 'windows', ''
    if re.fullmatch(r'(?:найди(?:те)?|покажи(?:те)?|поищи(?:те)?) (?:одинаковые файлы|дубликаты(?: файлов)?)'
                    r'(?: в (?:этой|текущей|рабочей) папке)?', phrase, re.I):
        return 'duplicates', ''
    if re.fullmatch(r'(?:покажи(?:те)? )?(?:фоновые задачи|список фоновых задач)|какие задачи идут в фоне', phrase, re.I):
        return 'jobs', ''
    if re.fullmatch(r'(?:покажи|выведи) (?:конец лога|вывод сборки|результат сборки|журнал сборки)'
                    r'|как там сборка|чем закончилась сборка', phrase, re.I):
        return 'job_log', ''
    if re.fullmatch(r'(?:текущую )?загрузку (?:системы|компьютера|процессора|cpu)|системные ресурсы|'
                    r'ресурсы (?:системы|компьютера)|оперативную память|(?:свободное )?место на диске', show, re.I) or re.fullmatch(
                        r'сколько (?:свободно |осталось |у меня )?(?:оперативной памяти|памяти|места на диске)'
                        r'(?: свободно| осталось| доступно)?', phrase, re.I):
        return 'system', ''
    processes = re.fullmatch(r'(?:(?:список|запущенные|активные)\s+)?процесс(?:ы|ов)'
                             r'(?:\s+(?:(?:с именем|по имени)\s+)?(.+))?', show, re.I)
    if processes or re.fullmatch(r'какие процессы (?:сейчас )?запущены', phrase, re.I):
        return 'processes', _argument(processes[1] or '') if processes else ''
    if re.fullmatch(r'(?:список |доступные )?провер(?:ки|ок)(?: проекта)?|каталог проверок', show, re.I) or re.fullmatch(
            r'какие проверки (?:проекта )?(?:есть|доступны|можно запустить)', phrase, re.I):
        return 'checks', ''
    for name, pattern in (
        ('stat', r'(?:метаданные|свойства|размер|дату изменения)\s+(?:файла\s+)?(.+)'),
        ('symbols', r'(?:структуру кода|символы|определения|функции и классы|функции|классы)'
                    r'\s+(?:в файле\s+|файла\s+|в\s+)?(.+)'),
        ('html', r'(?:снимок|структуру|элементы)\s+(?:локального\s+)?(?:html(?:-файла)?|страницы)\s+(.+)'),
    ):
        match = re.fullmatch(pattern, show, re.I)
        if match:
            target = _literal_file(match[1])
            if (not target or (name == 'stat' and _FILE_HINT.search(show))
                    or (name in {'symbols', 'html'} and re.search(r'\.py$' if name == 'symbols' else r'\.html?$', target, re.I))):
                return name, target
    for name, pattern in (
        ('stat', r'(?:когда (?:изменился|обновился)|сколько (?:весит|занимает)) (?:файл\s+)?(.+)'),
        ('watch', r'(?:(?:следи|наблюдай|последи) за (?:файлом\s+)?|(?:отследи|дождись) (?:изменения|изменение)(?: файла)?\s+'
                  r'|(?:сообщи|скажи|дай знать)[, ]+(?:когда|если) (?:изменится|обновится) (?:файл\s+)?)(.+)'),
    ):
        match = re.fullmatch(pattern, phrase, re.I)
        if match and (_FILE_HINT.search(phrase) or _CURRENT_FILE.fullmatch(_argument(match[1]))):
            return name, _literal_file(match[1])
    return None


def _open_tool(target, verb):
    if re.fullmatch(r'(?:текущую|рабочую|эту) папку', target, re.I):
        return 'folder', ''
    for name, noun in (
        ('terminal', r'(?:терминал|консоль|командную строку)(?:\s+(?:в\s+)?(?:папке\s+|каталоге\s+)?(.+))?'),
        ('folder', r'(?:папку|проводник|каталог)(?:\s+(?:в\s+)?(.+))?'),
    ):
        match = re.fullmatch(noun, target, re.I)
        if match:
            path = _argument(match[1] or '')
            return name, '' if path.casefold() in {'тут', 'здесь', 'текущую', 'рабочую', 'этой папке', 'текущей папке'} else path
    if re.fullmatch(r'(?:(?:системный |приложение )?блокнот|notepad)', target, re.I):
        return 'app', 'notepad'
    if re.fullmatch(r'(?:калькулятор|calculator)', target, re.I):
        return 'app', 'calculator'
    editor = re.fullmatch(r'(.+?)\s+(?:с (?:этой|текущей|рабочей) папкой|в (?:этой|текущей|рабочей) папке|здесь|тут)', target, re.I)
    if editor and normalized(editor[1]) in {'vs code', 'vscode', 'visual studio code', 'вскод', 'вс код'}:
        return 'app_folder', 'Visual Studio Code'
    app = re.fullmatch(r'(?:приложение|программу)\s+(.+)', target, re.I)
    if app or normalized(target) in APP_ALIASES or normalized(target) in {
            'google chrome', 'microsoft edge', 'microsoft word', 'microsoft excel'}:
        return 'installed_app', _argument(app[1]) if app else target
    if verb == 'run':
        check = re.fullmatch(r'(?:проверку\s+)?(python-tests|npm-(?:test|build|lint|typecheck))', target, re.I)
        if check:
            return 'run', check[1].lower()
        for tool_id, label in (
            ('tests', r'(?:тесты|тестирование)(?: проекта)?'),
            ('python-tests', r'тесты python|python[- ]тесты'),
            ('npm-test', r'тесты npm|npm[- ]тесты'),
            ('npm-build', r'сборку(?: проекта)?'),
            ('npm-lint', r'линтер|линт(?:инг)?'),
            ('npm-typecheck', r'проверку типов|тайпчек'),
        ):
            if re.fullmatch(label, target, re.I):
                return 'run', tool_id
    return None


def parse_natural_command(question, *, workspace):
    text = re.sub(r'^' + _POLITE, '', question.strip(), flags=re.I)
    text = re.sub(r'(?:,\s*|\s+)пожалуйста[!.?]*$', '', text, flags=re.I)
    if not text or len(text) > 2200 or '\n' in text or '\r' in text:
        return None
    phrase = text.rstrip('!?.').strip()
    observed = _observation(phrase, _command(phrase, _SHOW))
    if observed:
        return observed
    if re.fullmatch(r'(?:запусти|запустить) сборку(?: проекта)?(?: в фоне|,? и сообщи,? когда (?:она )?закончится)', phrase, re.I):
        return 'background_build', ''
    if re.fullmatch(r'(?:останови|отмени) (?:эту |фоновую )?сборку', phrase, re.I):
        return 'stop_build', ''
    if re.fullmatch(r'(?:отключи|отмени|останови) (?:это )?(?:наблюдение|уведомление)(?: за папкой)?', phrase, re.I):
        return 'stop_watch', ''
    watch = re.fullmatch(
        r'(?:сообщи|уведоми|дай знать)[, ]+(?:когда|если)\s+'
        r'(?:в\s+(?:этой\s+|текущей\s+)?папке(?:\s+(.+?))?\s+)?'
        r'(?:появится|появятся)\s+(?:новый|новые)\s+pdf(?:[- ]файл(?:ы)?)?'
        r'(?:\s+в\s+(?:(?:этой|текущей)\s+)?папке(?:\s+(.+))?)?', phrase, re.I)
    if watch:
        return 'watch_pdf', _argument(watch[1] or watch[2] or '')
    if re.fullmatch(r'(?:перенеси|перемести) (?:выбранные файлы|по списку)', phrase, re.I):
        return 'apply_move', ''
    if re.fullmatch(r'(?:отмени|откатить|откати) (?:последний )?(?:перенос|переименование)', phrase, re.I):
        return 'undo_move', ''
    move = re.fullmatch(r'(?:перенеси|перемести)(?:те)?\s+((?:все\s+)?(?:pdf|docx|md|txt|csv|tsv)\s+.+)', phrase, re.I)
    if move:
        return 'prepare_move', move[1]
    rename = re.fullmatch(r'переименуй(?:те)? файл\s+(.+\s+в\s+.+)', phrase, re.I)
    if rename:
        return 'prepare_rename', rename[1]
    for name, action in (
        ('focus', r'(?:переключись|переключиться|перейди)\s+(?:на|в)\s+(?:окно\s+)?'),
        ('close_window', r'(?:закрой(?:те)?|закрыть)\s+окно\s+'),
    ):
        match = re.fullmatch(action + r'(.+)', phrase, re.I)
        if match and not re.search(r'\b(?:если|потом|затем|или|но|вместо)\b', command_text(match[1])):
            return name, _argument(match[1])
    search = re.fullmatch(r'(?:(?:найди(?:те)?|поищи(?:те)?|искать)\s+(?:в (?:интернете|сети|браузере)|сайт)|погугли(?:те)?)\s+(.+)'
                          r'|(?:найди(?:те)?|поищи(?:те)?)\s+(.+?)\s+в (?:интернете|сети|браузере)', phrase, re.I)
    if search:
        return _web_search(_argument(search[1] or search[2]))
    youtube = re.fullmatch(r'(?:открой|открыть|найди|поищи|включи)(?:те)?\s+(.+?)\s+'
                           r'(?:на|в)\s+(?:ютубе|ютюбе|ютуб|youtube)', phrase, re.I)
    if youtube:
        query = _argument(youtube[1])
        if len(query) <= 240 and not re.search(r'\b(?:не|без|если|потом|затем|вместо)\b', command_text(youtube[1])):
            return 'browser', 'https://www.youtube.com/results?' + urlencode({'search_query': query})

    # Separate the action verb from the target so a command quoted as a target
    # cannot supply authority. Paths and URLs are kept in their original case.
    opened = _command(phrase, _OPEN)
    if not opened:
        return None
    raw = _command(text, _OPEN)
    if re.match(r'https?://\S+$', raw, re.I):
        opened = raw  # The URL can legitimately end in a query delimiter.
    elif text.endswith('?') and not re.match(r'^(?:можешь|можете|мог\s+бы)\b', question.strip(), re.I):
        return None
    if re.search(r'(?:^|\s)(?:не|без|если|потом|затем|или|но|и|вместо|как)(?=\s|$)', command_text(phrase), re.I):
        return None
    run = re.search(r'\b(?:запусти(?:те)?|запустить)\b', command_text(phrase))
    tool = _open_tool(_argument(opened.rstrip('!?.,')), 'run' if run else 'open')
    if tool or run:
        return tool

    web = re.fullmatch(r'(?:в (?:браузере|интернете)|сайт|веб-сайт|(?:веб-)?страницу)\s+(.+)'
                       r'|(.+?)\s+в (?:браузере|интернете)', opened, re.I)
    target = _argument((web[1] or web[2]) if web else opened)
    if not re.match(r'https?://', target, re.I):
        target = target.rstrip('!?.,')
    address = site_address(target)
    if address:
        return 'browser', address
    if not web and (workspace or _LOCAL_NAME.search(target)
                    or not re.fullmatch(r'[^\W_][\w -]{0,119}', target) or len(target.split()) > 8):
        return None
    if any(char in target for char in '\\/:=@') or target.startswith('.') or re.search(
            r'\.(?:env|txt|md|pdf|docx|py|html?|json|csv|exe)\b', target, re.I):
        return None
    if not web and len(target.split()) == 1:
        return 'clarify_open', ''
    return _web_search(target)
