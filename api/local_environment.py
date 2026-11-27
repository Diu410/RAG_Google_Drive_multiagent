"""Direct desktop commands. Only the original user turn can select an action."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
from urllib.parse import urlencode, urlsplit

from file_revision import file_revision
from llm_contract import check_execution
from local_environment_intent import parse_natural_command, site_address
from local_jobs import LocalJobs
from windows_desktop import WindowsDesktop, normalized, select


@dataclass(frozen=True)
class Command:
    usage: str
    title: str
    workspace: bool = False
    argument: str = 'none'


COMMANDS = {
    'help': Command('', 'Список команд окружения'),
    'system': Command('', 'Загрузка CPU, память и место на диске'),
    'diagnose': Command('', 'Что сейчас нагружает компьютер'),
    'system_advice': Command('', 'Советы по предыдущему системному замеру'),
    'processes': Command('[имя]', 'Снимок процессов с PID', argument='optional'),
    'stat': Command('<путь>', 'Размер, время изменения и ревизия файла', True, 'required'),
    'symbols': Command('<путь.py>', 'Функции, классы и номера строк', True, 'required'),
    'watch': Command('<путь>', 'Ожидание изменения файла до 20 секунд', True, 'required'),
    'checks': Command('', 'Доступные проверки проекта', True),
    'run': Command('<ID>', 'Запуск одной проверки проекта', True, 'required'),
    'terminal': Command('[папка]', 'Открытие интерактивного терминала Windows', True, 'optional'),
    'folder': Command('[папка]', 'Открытие папки в файловом менеджере', True, 'optional'),
    'app': Command('<notepad|calculator>', 'Запуск Блокнота или Калькулятора Windows', argument='required'),
    'installed_app': Command('<название>', 'Открытие установленного приложения', argument='required'),
    'apps': Command('', 'Установленные приложения из меню «Пуск»'),
    'app_folder': Command('<название>', 'Открытие текущей папки в редакторе', True, 'required'),
    'windows': Command('', 'Открытые окна Windows'),
    'focus': Command('<окно>', 'Переключение на указанное окно', argument='required'),
    'close_window': Command('<окно>', 'Обычное закрытие указанного окна', argument='required'),
    'duplicates': Command('[папка]', 'Поиск совпадающих файлов по содержимому', True, 'optional'),
    'prepare_move': Command('<формат в папку>', 'Подготовка переноса группы файлов', True, 'required'),
    'prepare_rename': Command('<старое имя в новое>', 'Подготовка переименования', True, 'required'),
    'apply_move': Command('', 'Применение проверенного списка', True),
    'undo_move': Command('', 'Отмена последнего переноса или переименования', True),
    'background_build': Command('', 'Сборка проекта в фоне', True),
    'watch_pdf': Command('[папка]', 'Уведомление о появлении нового PDF', True, 'optional'),
    'pdf_status': Command('[папка]', 'Проверка новых PDF и последнего изменения', True, 'optional'),
    'jobs': Command('', 'Список фоновых задач'),
    'job_log': Command('', 'Конец вывода фоновой сборки', True),
    'stop_build': Command('', 'Остановка фоновой сборки', True),
    'stop_watch': Command('', 'Отключение наблюдения за папкой', True),
    'browser': Command('<http(s)://…>', 'Открытие адреса в браузере по умолчанию', argument='required'),
    'default_browser': Command('', 'Открытие браузера по умолчанию'),
    'web': Command('<запрос>', 'Открытие страницы результатов веб-поиска', argument='required'),
    'html': Command('<путь.html>', 'Статический снимок элементов локальной страницы', True, 'required'),
}
PROJECT_COMMANDS = {'symbols', 'checks', 'run', 'background_build', 'job_log', 'stop_build'}


def parse_command(question, *, workspace=True):
    text = question.strip()
    match = re.fullmatch(r'/local(?:[ \t]+([^\s]+)(?:[ \t]+([^\r\n]*))?)?', text, re.I)
    if match:
        return (match[1] or 'help').casefold(), (match[2] or '').strip()
    if re.match(r'^/local(?=\s|$)', text, re.I):
        return 'invalid', ''
    return parse_natural_command(question, workspace=workspace)


def text_block(text):
    # Indented Markdown treats tool output as literal text, including any URLs,
    # HTML, backticks or Markdown embedded in names and process output.
    text = ''.join(char for char in text if char.isprintable() or char in '\n\r\t')
    return '\n\n' + '\n'.join('    ' + line for line in text.splitlines()) if text.strip() else ''


def browser_url(value):
    if len(value) > 2048 or any(not char.isprintable() or char.isspace() or char == '\\' for char in value):
        raise ValueError('Введите один URL без пробелов.')
    value = site_address(value) or value
    try:
        url = urlsplit(value)
        port = url.port
        if url.scheme in {'http', 'https'} and url.hostname and '@' not in url.netloc and port != 0:
            return value
    except ValueError:
        pass
    raise ValueError('Укажите полный HTTP(S)-адрес без встроенных учётных данных.')


class LocalEnvironment:
    def __init__(self, filesystem, repositories, checks=None, documents=None):
        self.filesystem = filesystem
        self.repositories = repositories
        self.checks = checks
        self.desktop = WindowsDesktop()
        self.jobs = LocalJobs()
        self._moves = None
        if documents is not None:
            from workspace_file_actions import FileMoves
            self._moves = FileMoves(filesystem, documents)

    async def choose_tool(self, question, workspace, profile, execution, *, after_file_miss=False):
        from desktop_tool_router import choose_tool, offered_tools
        from llm_contract import GenerationDeadlineExceeded, ProviderError

        allowed = offered_tools(question, workspace, after_file_miss=after_file_miss)
        if self.checks is None:
            allowed -= PROJECT_COMMANDS
        if not allowed:
            return None
        if after_file_miss and 'installed_app' in allowed:
            from workspace_intent import open_file_target
            label = open_file_target(question)
            if not label or not await asyncio.to_thread(self._has_exact_app, label):
                allowed.discard('installed_app')
        if not allowed:
            return None
        try:
            async with execution.action('SELECT_DESKTOP_TOOL', {'allowed': sorted(allowed)}) as action:
                choice = await asyncio.to_thread(choose_tool, question, allowed, profile)
                action.output = {'tool': choice[0]} if choice else {'tool': 'none'}
                return choice
        except GenerationDeadlineExceeded:
            raise
        except (ProviderError, ValueError, RuntimeError):
            return None

    def _has_exact_app(self, argument):
        try:
            return sum(normalized(app.name) == normalized(argument) for app in self.desktop.apps()) == 1
        except (OSError, ValueError):
            return False

    async def execute(self, command, inputs, execution):
        name, argument = command
        spec = COMMANDS.get(name)
        workspace_id = inputs.get('workspace_id')
        if name == 'clarify_open':
            data = self._result('Что вы хотите открыть? Пришлите название известного сайта или его адрес. '
                                'Для веб-поиска скажите «Найди в интернете» и укажите запрос.',
                                'WAITING_FOR_USER')
            data['pending_interaction'] = {'kind': 'local_open_target', 'workspace_id': workspace_id}
            return data
        if spec is None:
            return self._result('Команда не найдена. Список доступен через `/local`.', 'INCOMPLETE')
        if name in PROJECT_COMMANDS and self.checks is None:
            return self._result('Проверки и сборка проектов отключены. Могу открыть терминал в рабочей папке.', 'INCOMPLETE')
        if spec.workspace and not workspace_id:
            return self._result('Для этой команды выберите рабочую папку.', 'INCOMPLETE')
        if len(argument) > (2048 if name == 'browser' else 500) or (
                spec.argument == 'required' and not argument or spec.argument == 'none' and argument):
            return self._result(f'Использование: `/local {name} {spec.usage}`.', 'INCOMPLETE')
        if name == 'help':
            answer = ('Команды локального окружения\n\n'
                '- «Почему компьютер тормозит?»\n'
                '- «Покажи установленные приложения» или «Открой приложение Obsidian»\n'
                '- «Покажи открытые окна» или «Переключись на Блокнот»\n'
                '- «Найди одинаковые файлы» или «Перенеси все PDF в папку Архив»\n'
                '- «Сообщи, когда в папке появится новый PDF» или «Покажи фоновые задачи»\n'
                '- «Ютубэ открыть» или «Открой терминал здесь».')
            if execution.task.user_input.lstrip().casefold().startswith('/local'):
                answer += '\n\n' + '\n'.join(
                    f'- `{("/local " + key + " " + item.usage).rstrip()}` — {item.title}'
                    for key, item in COMMANDS.items()
                    if key != 'help' and (self.checks is not None or key not in PROJECT_COMMANDS))
            return self._result(answer)
        if name in {'folder', 'terminal', 'duplicates'} and not argument:
            argument = inputs.get('_workspace_current_directory', '')
        action_type = 'REPOSITORY_CHECK' if name == 'run' else 'LOCAL_' + name.upper()
        info = {'workspace_id': workspace_id} if workspace_id else {}
        try:
            async with execution.action(action_type, info) as action:
                if name == 'watch':
                    execution.progress('Ожидаю изменение указанного файла до 20 секунд.')
                    details, answer = await self._watch(workspace_id, argument)
                elif name in {'background_build', 'watch_pdf', 'pdf_status', 'jobs', 'job_log', 'stop_build', 'stop_watch'}:
                    details, answer = await self._job_command(name, argument, inputs)
                elif name == 'system_advice':
                    details, answer = self._system_advice(inputs.get('observation'))
                elif name in {'prepare_move', 'prepare_rename', 'apply_move', 'undo_move'}:
                    details, answer = await asyncio.to_thread(self._file_command, name, argument, inputs)
                else:
                    if name == 'run':
                        execution.progress('Выполняю выбранную проверку проекта.')
                    if name == 'diagnose':
                        execution.progress('Измеряю нагрузку на компьютер.')
                    if name == 'app_folder':
                        details, answer = await asyncio.to_thread(
                            self._app_folder, workspace_id, argument, inputs.get('_workspace_current_directory', ''))
                    else:
                        handler = getattr(self, '_' + name)
                        details, answer = await asyncio.to_thread(handler, workspace_id, argument)
                action.output = details
        except (OSError, LookupError, ValueError, ImportError) as exc:
            if isinstance(exc, ValueError):
                message = str(exc).splitlines()[0][:300] if str(exc).strip() else 'Неверные параметры команды.'
            elif isinstance(exc, PermissionError):
                message = 'Доступ запрещён правилами рабочей папки или системы.'
            else:
                message = 'Объект или системный инструмент недоступен.'
            return self._result(message, 'INCOMPLETE')
        status = 'INCOMPLETE' if details.get('unavailable') or name == 'run' and not details.get('passed') else 'COMPLETED'
        return self._result(answer, status)

    async def _job_command(self, name, argument, inputs):
        from workspace_file_actions import scan_files

        session, workspace_id = inputs['session_id'], inputs.get('workspace_id')
        if name == 'background_build':
            catalog = await asyncio.to_thread(self.checks.discover, workspace_id)
            if 'npm-build' not in catalog:
                raise ValueError('В корне рабочей папки нет настроенной сборки npm. '
                                 'Выберите папку проекта или спросите «Какие проверки можно запустить?».')
            check_execution()
            job = self.jobs.start_build(session, workspace_id, self.checks)
            return {**job.view(), 'launched': True}, ('Сборка запущена в фоне. Статус появится в разделе «Фоновые задачи». '
                                'В этом чате можно сказать «Покажи конец лога» или «Останови эту сборку».')
        if name in {'watch_pdf', 'pdf_status'}:
            root = await asyncio.to_thread(self._workspace_root, workspace_id)
            previous = self.jobs.latest('watch', session, workspace_id) if name == 'pdf_status' else None
            directory = argument or (previous.watch_path if previous else inputs.get('_workspace_current_directory', ''))
            _, path = await asyncio.to_thread(self._target, workspace_id, directory)
            if previous and os.path.normcase(path) != os.path.normcase(previous.watch_path):
                previous = None

            def scan():
                folder = self.filesystem._resolve(root, path)
                return scan_files(self.filesystem, root, folder, '.pdf')

            def scan_names():
                rows, limited = scan()
                if limited:
                    raise ValueError('Для наблюдения выберите папку с количеством записей до 600.')
                return {item.name for item, _ in rows}

            if name == 'pdf_status':
                rows, limited = await asyncio.to_thread(scan)
                return self._pdf_status(path, rows, limited, previous)
            baseline = await asyncio.to_thread(scan_names)
            check_execution()
            job = self.jobs.start_watch(session, workspace_id, path, baseline, scan_names)
            return {**job.view(), 'launched': True}, ('Жду новый PDF в папке ' + (path if path != '.' else 'рабочей области') +
                                '. Сообщение появится в разделе «Фоновые задачи». Наблюдение действует до 4 часов.')
        if name == 'jobs':
            rows = self.jobs.list()
            return {'jobs': rows}, ('Фоновые задачи.' + text_block('\n'.join(
                row['title'] + ' — ' + (row['message'] or 'выполняется') for row in rows))
                if rows else 'Пока нет фоновых задач. Можно сказать «Сообщи, когда в папке появится новый PDF».')
        kind = 'watch' if name == 'stop_watch' else 'build'
        job = self.jobs.latest(kind, session, workspace_id, active=name != 'job_log')
        if not job:
            return {'unavailable': True}, 'В этом чате и рабочей папке такой фоновой задачи нет.'
        if name == 'job_log':
            output = job.log.decode('utf-8', errors='replace')
            return job.view(), (job.message or 'Сборка ещё выполняется.') + (
                text_block(output[-4000:]) if output else ' Вывода пока нет.')
        check_execution()
        self.jobs.cancel(job.id)
        return job.view(), 'Запрошена остановка фоновой задачи.'

    @staticmethod
    def _pdf_status(path, rows, limited, watch):
        data = {'path': path, 'count': len(rows), 'limited': limited, 'new_names': []}
        scope = f'Папка «{path}».' if path != '.' else 'Корень рабочей папки.'
        notice = ' Просмотрена только часть папки.' if limited else ''
        if watch:
            names = sorted({item.name for item, _ in rows} - watch.baseline)
            data['new_names'] = names[:10]
            data['watch_status'] = watch.status
            if names:
                return data, scope + f' С начала наблюдения новых PDF сейчас в папке: {len(names)}.' + notice + text_block(
                    '\n'.join(data['new_names']))
            status = ('Среди проверенных файлов новых PDF нет.' if limited else 'С начала наблюдения новых PDF сейчас в папке нет.')
            return data, scope + ' ' + status + notice
        if not rows:
            return data, scope + ' PDF не найдено.' + notice
        latest, metadata = max(rows, key=lambda row: (row[1].st_mtime_ns, row[0].name.casefold()))
        modified = datetime.fromtimestamp(metadata.st_mtime).strftime('%d.%m.%Y %H:%M')
        data.update({'latest': latest.name, 'modified': modified})
        return data, (scope + f' PDF найдено: {len(rows)}.' + notice +
                      f' Самый свежий среди найденных по времени изменения ({modified}).' + text_block(latest.name) +
                      '\n\nЧтобы отслеживать новые файлы, скажите «Сообщи, когда в папке появится новый PDF».')

    @staticmethod
    def _system_advice(observation):
        if not observation:
            return {'unavailable': True}, 'Сначала спросите о загрузке компьютера или о месте на диске.'
        row = observation['measurement']
        question = observation['question'].casefold()
        if 'диск' in question and {'disk_free', 'disk_total'} <= row.keys():
            gib = 1024 ** 3
            return {'based_on': 'disk'}, (
                f"По предыдущему замеру на диске было свободно {row['disk_free'] / gib:.1f} из "
                f"{row['disk_total'] / gib:.1f} ГиБ. Начните с «Параметры → Система → Память»: там видно, "
                "что занимает место. Проверьте временные файлы, корзину и большие загрузки перед очисткой.")
        return {'based_on': observation['kind']}, (
            'Чтобы связать торможение с конкретным процессом, скажите «Почему компьютер тормозит?» '
            'во время замедления. По снимку можно решить, стоит ли закрыть ненужное приложение или '
            'дождаться окончания тяжёлой задачи.')

    def _file_command(self, name, argument, inputs):
        if not self._moves:
            raise ValueError('Перенос файлов сейчас недоступен.')
        workspace_id = inputs['workspace_id']
        key = inputs['session_id'], workspace_id
        root = self._workspace_root(workspace_id)
        if name in {'prepare_move', 'prepare_rename'}:
            directory, _ = self._target(workspace_id, inputs.get('_workspace_current_directory', ''))
            data = self._moves.prepare(key, root, directory, argument, rename=name == 'prepare_rename')
            title = 'Проверьте будущие пути. Скажите «Перенеси выбранные файлы», чтобы применить список.'
            if data['period']:
                year, month = data['period']
                title += f' Отбор по дате изменения за {month:02d}.{year}.'
        else:
            data = self._moves.apply(key, root, undo=name == 'undo_move')
            if data.get('cancelled_preview'):
                return data, 'Предпросмотр отменён.'
            title = f"Обработано файлов: {len(data['files'])}."
            if data['unavailable']:
                title += ' Операция остановилась при изменении файла, занятом пути или ошибке доступа.'
            if name == 'apply_move' and data['undoable']:
                title += ' Чтобы вернуть файлы, скажите «Отмени перенос».'
                if data['undoable'] != len(data['files']):
                    title += f" Доступно для отмены: {data['undoable']} из {len(data['files'])}."
        return data, title + text_block('\n'.join(f"{row['from']} → {row['to']}" for row in data['files']))

    @staticmethod
    def _result(answer, status='COMPLETED'):
        return {
            'final': answer, 'context': '', 'results': [], 'strategy': 'LOCAL_ENVIRONMENT', 'plan_status': status,
        }

    def _workspace_root(self, workspace_id):
        return Path(self.filesystem.repository.get(workspace_id).root_path).resolve(strict=True)

    def _target(self, workspace_id, argument):
        if sys.platform == 'win32' and ':' in argument:
            raise PermissionError('Разрешён обычный относительный путь внутри рабочей папки.')
        root = self._workspace_root(workspace_id)
        path = self.filesystem._resolve(root, argument)
        return path, path.relative_to(root).as_posix()

    def _system(self, workspace_id, _argument):
        import psutil

        root = self._workspace_root(workspace_id) if workspace_id else Path(Path.home().anchor or '/')
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(str(root))
        result = {'cpu_percent': psutil.cpu_percent(interval=0.15), 'logical_cpus': psutil.cpu_count(),
                  'memory_available': memory.available, 'memory_total': memory.total,
                  'disk_free': disk.free, 'disk_total': disk.total}
        gib = 1024 ** 3
        count = f", логических ядер {result['logical_cpus']}" if result['logical_cpus'] else ''
        volume = 'Диск рабочей папки' if workspace_id else 'Диск домашнего каталога'
        answer = (f"- CPU — {result['cpu_percent']:.1f}%{count}\n"
                  f'- RAM — доступно {memory.available / gib:.1f} из {memory.total / gib:.1f} ГиБ\n'
                  f'- {volume.lower()} — свободно {disk.free / gib:.1f} из {disk.total / gib:.1f} ГиБ')
        return result, answer

    @staticmethod
    def _diagnose(_workspace_id, _argument):
        from local_diagnostics import measure

        result = measure()
        mib = 1024 ** 2
        pressure = []
        if result['cpu'] >= 85:
            pressure.append('высокая загрузка процессора')
        if result['ram_percent'] >= 90:
            pressure.append('мало свободной оперативной памяти')
        answer = [
            f"Снимок нагрузки за {result['seconds']:g} с.",
            f"- Процессор — {result['cpu']:.1f}%.",
            f"- Память — занято {result['ram_percent']:.1f}%, доступно {result['ram_available'] / mib:.0f} МиБ.",
        ]
        if pressure:
            answer.insert(1, 'Во время замера — ' + ' и '.join(pressure) + '.')
        disk = result['disk_bytes_per_second']
        if disk is not None:
            answer.append(f'- Диски — {disk / mib:.1f} МиБ/с суммарного чтения и записи.')
        for key, label, scale, unit in (('cpu', 'Процессор', 1, '%'),
                                       ('rss', 'Память', mib, ' МиБ'),
                                       ('io', 'Ввод-вывод процессов', mib, ' МиБ/с')):
            rows = result['tops'][key]
            if rows:
                answer.append('\n' + label + text_block('\n'.join(
                    f"{row['name']} (PID {row['pid']}) — {row[key] / scale:.1f}{unit}" for row in rows)))
        own = result['fortuna']
        own_values = [f"{own['cpu']:.1f}% CPU"] if own['cpu'] is not None else []
        if own['rss'] is not None:
            own_values.append(f"{own['rss'] / mib:.0f} МиБ RAM")
        if own_values:
            answer.append('\nФортуна и её процессы модели — ' + ', '.join(own_values) + '.')
        return result, '\n'.join(answer)

    def _apps(self, _workspace_id, _argument):
        apps = sorted({app.name for app in self.desktop.apps()}, key=str.casefold)
        shown = apps[:50]
        return {'apps': shown, 'count': len(apps)}, (
            f'Приложения из меню «Пуск». Показано {len(shown)} из {len(apps)}.'
            ' Чтобы открыть приложение, скажите «Открой приложение» и его название.'
            + text_block('\n'.join(shown)))

    def _launch_app(self, argument, folder=None):
        candidates = select(self.desktop.apps(), argument, lambda app: [app.name])
        if len(candidates) != 1:
            names = list(dict.fromkeys(app.name for app in candidates))[:8]
            message = ('Нашлось несколько приложений. Скажите «Открой приложение» и точное название.'
                       if names else 'В меню «Пуск» не нашлось такого приложения. Скажите «Покажи установленные приложения».')
            return {'unavailable': True, 'choices': names}, message + text_block('\n'.join(names))
        app = candidates[0]
        self.desktop.launch(app, folder)
        return {'application': app.name, 'launched': True}, (
            'Отправлен запрос на открытие приложения.' + text_block(app.name))

    def _installed_app(self, _workspace_id, argument):
        return self._launch_app(argument)

    def _app_folder(self, workspace_id, argument, directory):
        folder, relative = self._target(workspace_id, directory)
        if not folder.is_dir():
            raise ValueError('Текущая рабочая папка недоступна.')
        data, answer = self._launch_app(argument, folder)
        return {**data, 'path': relative}, answer

    def _windows(self, _workspace_id, _argument):
        rows = self.desktop.windows()
        rows = sorted(rows, key=lambda item: (item.title.casefold(), item.pid))
        titles = [row.title for row in rows[:30]]
        return {'titles': titles, 'count': len(rows)}, (
            f'Открытые окна. Показано {len(titles)} из {len(rows)}.'
            ' Скажите «Переключись на» и название окна.' + text_block('\n'.join(titles)))

    def _control_window(self, argument, *, close):
        windows = select(self.desktop.windows(), argument, lambda item: [item.title, item.process])
        if len(windows) != 1:
            titles = [window.title for window in windows[:8]]
            message = ('Подходит несколько окон. Назовите точный заголовок.'
                       if titles else 'Подходящее открытое окно не найдено. Можно сказать «Покажи открытые окна».')
            return {'unavailable': True, 'choices': titles}, message + text_block('\n'.join(titles))
        window = windows[0]
        if not self.desktop.control(window, close=close):
            return {'unavailable': True}, 'Windows не разрешила вывести это окно на передний план.'
        label = 'Отправлен запрос закрыть окно. Приложение может предложить сохранить изменения.' if close else 'Переключилась на окно.'
        return {'title': window.title, 'launched': True}, label + text_block(window.title)

    def _focus(self, _workspace_id, argument):
        return self._control_window(argument, close=False)

    def _close_window(self, _workspace_id, argument):
        return self._control_window(argument, close=True)

    def _duplicates(self, workspace_id, argument):
        from workspace_file_actions import duplicate_files

        root = self._workspace_root(workspace_id)
        path, relative = self._target(workspace_id, argument)
        data = duplicate_files(self.filesystem, root, path)
        groups = data['groups']
        message = f'Групп файлов с одинаковым содержимым: {len(groups)}.'
        if data['limited']:
            message += ' Сканирование достигло лимита. Показана проверенная часть.'
        return {'path': relative, **data}, message + text_block('\n\n'.join('\n'.join(group) for group in groups))

    @staticmethod
    def _processes(_workspace_id, argument):
        import psutil

        rows = []
        for process in psutil.process_iter(['pid', 'name']):
            check_execution()
            name = process.info['name'] or ''
            if name and argument.casefold() in name.casefold():
                rows.append({'pid': process.info['pid'], 'name': name[:160]})
        rows.sort(key=lambda item: (item['name'].casefold(), item['pid']))
        result = {'processes': rows[:40], 'total': len(rows)}
        return result, f'Доступные процессы: показано {len(result["processes"])} из {len(rows)}.' + text_block(
            '\n'.join(f"{row['pid']:>7}  {row['name']}" for row in result['processes']))

    def _file(self, workspace_id, argument, max_bytes):
        path, relative = self._target(workspace_id, argument)
        metadata = path.stat()
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError('Укажите файл в рабочей папке.')
        if metadata.st_size > max_bytes:
            raise ValueError(f'Для этой команды размер файла ограничен {max_bytes // 1024} КиБ.')
        revision = file_revision(path, max_bytes=max_bytes)
        current = self._target(workspace_id, relative)[0]
        current_stat = current.stat()
        if not stat.S_ISREG(current_stat.st_mode) or file_revision(current, max_bytes=max_bytes) != revision:
            raise ValueError('Файл изменился во время чтения. Повторите команду.')
        return current, relative, current_stat, revision

    def _stat(self, workspace_id, argument):
        _, path, stat, revision = self._file(workspace_id, argument, 8 * 1024 * 1024)
        modified = datetime.fromtimestamp(stat.st_mtime, timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        result = {'path': path, 'bytes': stat.st_size, 'modified_at': modified, 'revision': revision}
        return result, f'Размер — {stat.st_size} байт. Изменён {modified}.' + text_block(
            f'{path}\nРевизия {revision}')

    def _symbols(self, workspace_id, argument):
        result = self.repositories.symbols(workspace_id, argument)
        rows = '\n'.join(f"{row['start']}–{row['end']}  {row['kind']}  {row['name']}" for row in result['symbols'])
        answer = 'Определения Python.' if rows else 'В файле нет функций и классов.'
        if result['truncated']:
            answer += ' Показаны первые 80 определений.'
        return result, answer + text_block(result['path'] + ('\n' + rows if rows else ''))

    async def _watch(self, workspace_id, argument):
        _, path, _, baseline = await asyncio.to_thread(self._file, workspace_id, argument, 8 * 1024 * 1024)
        end = time.monotonic() + 20
        while time.monotonic() < end:
            await asyncio.sleep(min(0.5, max(0, end - time.monotonic())))
            check_execution()
            try:
                _, _, _, revision = await asyncio.to_thread(self._file, workspace_id, path, 8 * 1024 * 1024)
            except FileNotFoundError:
                return {'path': path, 'event': 'missing'}, 'Файл исчез из рабочей папки.' + text_block(path)
            if revision != baseline:
                return {'path': path, 'event': 'changed', 'revision': revision}, 'Обнаружено изменение файла.' + text_block(path)
        return {'path': path, 'event': 'unchanged'}, 'За 20 секунд изменений файла не обнаружено.' + text_block(path)

    def _checks(self, workspace_id, _argument):
        catalog = {key: item['title'] for key, item in self.checks.discover(workspace_id).items()}
        if not catalog:
            return {'checks': catalog}, 'В корне рабочей папки доступных проверок проекта не найдено.'
        return {'checks': catalog}, ('Проверки выполняют код выбранного проекта с правами пользователя. '
                                     'Для запуска скажите «запусти проверку» и укажите её ID.' + text_block(
                                         '\n'.join(f'{key}  {title}' for key, title in catalog.items())))

    def _run(self, workspace_id, argument):
        if argument == 'tests':
            available = self.checks.discover(workspace_id)
            candidates = [name for name in ('python-tests', 'npm-test') if name in available]
            if len(candidates) != 1:
                message = ('Уточните, какие тесты запустить. Скажите «запусти тесты Python» или «запусти тесты npm».' if candidates
                           else 'В корне рабочей папки не обнаружено настроенных тестов.')
                return {'candidates': candidates}, message + text_block('\n'.join(candidates))
            argument = candidates[0]
        result = self.checks.run(workspace_id, argument)
        status = 'пройдена' if result['passed'] else 'не пройдена'
        answer = f"Проверка {status}. Код выхода — {result['exit_code']}."
        if result['timed_out']:
            answer += ' Истёк лимит времени проверки.'
        if not result.get('output_complete', True):
            answer += ' Поток вывода не завершился.'
        if result['truncated'] or len(result['output']) > 4000:
            answer += ' В чате показан конец вывода.'
        return result, answer + text_block(result['output'][-4000:])

    def _folder(self, workspace_id, argument):
        path, relative = self._target(workspace_id, argument)
        if not path.is_dir():
            raise ValueError('Укажите папку внутри рабочей папки.')
        check_execution()
        self.filesystem.opener(str(path))
        return {'path': relative, 'launched': True}, 'Отправлен запрос на открытие папки.' + text_block(relative)

    def _terminal(self, workspace_id, argument):
        if sys.platform != 'win32':
            raise ValueError('Открытие интерактивного терминала доступно в Windows.')
        path, relative = self._target(workspace_id, argument)
        if not path.is_dir() or path.drive.startswith('\\\\'):
            raise ValueError('Для терминала укажите папку на локальном диске.')
        windows = Path(os.environ.get('SystemRoot', ''))
        if not windows.is_absolute():
            raise OSError('Windows system directory unavailable')
        inherited = {'SYSTEMROOT', 'WINDIR', 'PATH', 'PATHEXT', 'USERPROFILE', 'APPDATA',
                     'LOCALAPPDATA', 'TEMP', 'TMP', 'HOMEDRIVE', 'HOMEPATH'}
        env = {key: value for key, value in os.environ.items() if key.upper() in inherited}
        executable = str(windows / 'System32' / 'cmd.exe')
        env['COMSPEC'] = executable
        check_execution()
        process = subprocess.Popen([executable, '/D'], cwd=path, env=env,
                                   creationflags=subprocess.CREATE_NEW_CONSOLE)
        return {'path': relative, 'pid': process.pid, 'launched': True}, 'Открыт терминал Windows.' + text_block(relative)

    @staticmethod
    def _app(_workspace_id, argument):
        apps = {'notepad': ('notepad.exe', 'Блокнота'), 'calculator': ('calc.exe', 'Калькулятора')}
        if argument not in apps or sys.platform != 'win32':
            raise ValueError('Доступные приложения Windows — Блокнот и Калькулятор.')
        windows = os.environ.get('SystemRoot', '')
        if not windows or not Path(windows).is_absolute():
            raise OSError('Windows system directory unavailable')
        executable, title = apps[argument]
        check_execution()
        os.startfile(str(Path(windows) / 'System32' / executable))
        return {'application': argument, 'launched': True}, f'Отправлен запрос на запуск {title}.'

    def _browser(self, _workspace_id, argument):
        address = browser_url(argument)
        check_execution()
        self.filesystem.opener(address)
        return {'launched': True}, 'Открываю в браузере.' + text_block(address)

    def _default_browser(self, workspace_id, _argument):
        self._browser(workspace_id, 'https://www.google.com/')
        return {'launched': True}, 'Открываю браузер по умолчанию со страницей поиска.'

    def _web(self, workspace_id, argument):
        if len(argument) > 240 or not argument.isprintable():
            raise ValueError('Введите поисковый запрос длиной до 240 символов.')
        address = 'https://www.google.com/search?' + urlencode({'q': argument})
        self._browser(workspace_id, address)
        return {'launched': True}, 'Открываю первую страницу результатов Google.' + text_block(argument)

    def _html(self, workspace_id, argument):
        from bs4 import BeautifulSoup

        if Path(argument).suffix.casefold() not in {'.html', '.htm'}:
            raise ValueError('Укажите локальный файл HTML или HTM.')
        limit = 256 * 1024
        path, relative, _, revision = self._file(workspace_id, argument, limit)
        with path.open('rb') as stream:
            source = stream.read(limit + 1)
        if len(source) > limit or file_revision(self._target(workspace_id, relative)[0], max_bytes=limit) != revision:
            raise ValueError('Файл изменился во время чтения. Повторите команду.')
        soup = BeautifulSoup(source, 'html.parser', from_encoding='utf-8')
        for hidden in soup.find_all(['script', 'style', 'template', 'noscript', 'iframe', 'object', 'svg'], recursive=True):
            if hidden.parent is not None:
                hidden.extract()
        elements = soup.find_all(['title', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'a', 'button', 'label', 'input'], limit=61)
        rows = []
        for tag in elements[:60]:
            label = tag.get('aria-label') or tag.get_text(' ', strip=True) or tag.get('placeholder') or ''
            rows.append({'tag': tag.name, 'line': tag.sourceline, 'label': label[:120]})
        result = {'path': relative, 'revision': revision, 'elements': rows, 'truncated': len(elements) > 60}
        title = 'Статический снимок HTML. Показаны первые 60 элементов.' if result['truncated'] else 'Статический снимок HTML.'
        return result, title + text_block(relative + ''.join(
            f"\n{row['line'] or '—'}  {row['tag']}  {row['label']}" for row in rows))
