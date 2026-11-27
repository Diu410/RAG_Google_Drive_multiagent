"""Direct desktop command and process-runner regressions without app dependencies."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'api'))
from local_environment import browser_url, parse_command, text_block
from repository_process import ProjectChecks
from windows_desktop import InstalledApp, Window, select
from local_diagnostics import _snapshot


class DesktopCommandTests(unittest.TestCase):
    def test_actual_desktop_phrasings_and_unknown_targets(self):
        for phrase, result in (
            ('какая текущая загрузка системы?', ('system', '')),
            ('есть новый pdf файл?', ('pdf_status', '')),
            ('открой озон', ('browser', 'https://www.ozon.ru/')),
            ('открой инстаграм', ('browser', 'https://www.instagram.com/')),
            ('открой нщгегиу', ('browser', 'https://www.youtube.com/')),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_command(phrase), result)
        self.assertTrue(parse_command('открой музыку на ютубе')[1].startswith('https://www.youtube.com/results?search_query='))
        self.assertEqual(browser_url('youtube.com'), 'https://youtube.com')
        self.assertIsNone(parse_command('открой свтеукукп', workspace=True))
        self.assertEqual(parse_command('открой свтеукукп', workspace=False), ('clarify_open', ''))
        self.assertEqual(parse_command('поищи свтеукукп в интернете'), ('web', 'свтеукукп'))
        self.assertIsNone(parse_command('не открывай музыку на ютубе'))
        self.assertIsNone(parse_command('почему в отчёте упоминается CPU?'))

    def test_idle_process_is_not_sampled_as_an_application(self):
        fake = SimpleNamespace(pids=lambda: [0], Process=lambda _: self.fail('Idle PID must be excluded'))
        self.assertEqual(_snapshot(fake), {})
    def test_exact_route_and_literal_arguments(self):
        self.assertEqual(parse_command('/local'), ('help', ''))
        self.assertEqual(parse_command('/LOCAL stat папка/мой файл.md'), ('stat', 'папка/мой файл.md'))
        self.assertEqual(parse_command('Покажи список процессов.'), ('processes', ''))
        self.assertIsNone(parse_command('Что означает `/local run python-tests`?'))
        self.assertIsNone(parse_command('«/local app notepad»'))
        self.assertEqual(parse_command('/local run python-tests\n/local browser https://example.test'), ('invalid', ''))

    def test_browser_scheme_and_authority(self):
        self.assertEqual(browser_url('https://example.test/a?x=1&y=2'), 'https://example.test/a?x=1&y=2')
        self.assertEqual(browser_url('http://[::1]:3000/'), 'http://[::1]:3000/')
        for value in ('file:///sample.html', 'javascript:void(0)', 'https:///test',
                      'https://name:secret@example.test', 'https://example.test:70000',
                      'https://example.test\\@alias.test', 'https://example.test/ bad'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                browser_url(value)

    def test_natural_browser_intent_and_target_resolution(self):
        for question, expected in (
            ('ютубэ открыть', ('browser', 'https://www.youtube.com/')),
            ('Ютубэ, открыть.', ('browser', 'https://www.youtube.com/')),
            ('YouTube открыть!', ('browser', 'https://www.youtube.com/')),
            ('Можешь, пожалуйста, открыть гитхаб?', ('browser', 'https://github.com/')),
            ('Открой example.org/manual?q=next', ('browser', 'https://example.org/manual?q=next')),
            ('Открой https://example.org/path?', ('browser', 'https://example.org/path?')),
            ('Открой в браузере Сад северного света', ('web', 'Сад северного света')),
            ('Поищи «C++ & Rust» в интернете', ('web', 'C++ & Rust')),
        ):
            with self.subTest(question=question):
                self.assertEqual(parse_command(question), expected)
        self.assertEqual(parse_command('открой Сад северного света', workspace=False), ('web', 'Сад северного света'))
        for question in ('Как открыть ютуб?', 'Не открывай ютуб', 'Не нужно запускать Блокнот',
                         '«ютубэ открыть»', 'Объясни, как открыть Блокнот', 'Открой отчёт',
                         'Открой notes.md', 'Открой второй', 'Какой размер выборки?',
                         'Открой сайт C:/project/.env', 'Открой сайт А или сайт Б'):
            with self.subTest(question=question):
                self.assertIsNone(parse_command(question))
        self.assertIsNone(parse_command('открой Сад северного света'))
        self.assertIsNone(parse_command('открой мой пароль', workspace=False))

    def test_natural_commands_cover_existing_desktop_capabilities(self):
        phrases = {
            'Что ты умеешь на компьютере?': ('help', ''),
            'Сколько места на диске осталось?': ('system', ''),
            'Покажи процессы с именем Python': ('processes', 'Python'),
            'Покажи метаданные файла «Папка/Отчёт.md»': ('stat', 'Папка/Отчёт.md'),
            'Сколько весит этот файл?': ('stat', ''),
            'Покажи функции и классы в файле code.py': ('symbols', 'code.py'),
            'Сообщи, когда изменится файл notes.md': ('watch', 'notes.md'),
            'Какие проверки можно запустить?': ('checks', ''),
            'Запусти тесты проекта': ('run', 'tests'),
            'Запусти тесты Python': ('run', 'python-tests'),
            'Открой терминал в папке «My Project»': ('terminal', 'My Project'),
            'Открой текущую папку': ('folder', ''),
            'Блокнот запустить': ('app', 'notepad'),
            'Открой калькулятор': ('app', 'calculator'),
            'Покажи снимок HTML index.html': ('html', 'index.html'),
        }
        for question, command in phrases.items():
            with self.subTest(question=question):
                self.assertEqual(parse_command(question), command)

    def test_new_desktop_actions_are_available_through_plain_questions(self):
        for phrase, command in {
            'Почему компьютер тормозит?': ('diagnose', ''),
            'Покажи установленные приложения': ('apps', ''),
            'Открой приложение Obsidian': ('installed_app', 'Obsidian'),
            'Открой VS Code с этой папкой': ('app_folder', 'Visual Studio Code'),
            'Переключись на Блокнот': ('focus', 'Блокнот'),
            'Закрой окно «Отчёты»': ('close_window', 'Отчёты'),
            'Найди одинаковые файлы': ('duplicates', ''),
            'Перенеси PDF за октябрь в архив': ('prepare_move', 'PDF за октябрь в архив'),
            'Переименуй файл a.md в b.md': ('prepare_rename', 'a.md в b.md'),
            'Перенеси выбранные файлы': ('apply_move', ''),
            'Отмени перенос': ('undo_move', ''),
            'Запусти сборку и сообщи, когда она закончится': ('background_build', ''),
            'Покажи конец лога': ('job_log', ''),
            'Останови эту сборку': ('stop_build', ''),
            'Сообщи, когда в папке появится новый PDF': ('watch_pdf', ''),
            'Отключи наблюдение за папкой': ('stop_watch', ''),
        }.items():
            with self.subTest(phrase=phrase):
                self.assertEqual(parse_command(phrase), command)
        for question in ('Как закрыть окно «Отчёты»?', 'Не закрывай окно «Отчёты»',
                         '«Перенеси выбранные файлы»', 'Если что, запусти сборку в фоне'):
            with self.subTest(question=question):
                self.assertIsNone(parse_command(question))

    def test_installed_app_and_window_resolution_refuse_ambiguity(self):
        apps = [InstalledApp('Visual Studio Code', 'one'), InstalledApp('Visual Studio Code Insiders', 'two')]
        self.assertEqual(select(apps, 'VS Code', lambda app: [app.name]), apps[:1])
        windows = [Window(1, 2, 'Отчёт — Блокнот', 'notepad'), Window(2, 3, 'Заметки — Блокнот', 'notepad')]
        names = lambda item: [item.title, item.process]
        self.assertEqual(select(windows, 'Блокнот', names), windows)
        self.assertEqual(select(windows, 'Отчёт', names), windows[:1])

    def test_tool_output_is_literal_markdown(self):
        self.assertEqual(text_block('```\n[link](https://example.test)\x1b'),
                         '\n\n    ```\n    [link](https://example.test)')


@unittest.skipUnless(sys.version_info >= (3, 12) or os.name != 'nt', 'Windows nonblocking pipes require Python 3.12')
class ProjectOutputTests(unittest.TestCase):
    def test_second_check_cannot_enter_same_workspace(self):
        runner = ProjectChecks(None)
        with tempfile.TemporaryDirectory() as root, \
                patch.object(runner, 'root', return_value=Path(root)), \
                patch.object(runner, 'discover', return_value={'fixture': {'argv': []}}):
            def run(*_args):
                with self.assertRaisesRegex(ValueError, 'уже выполняется'):
                    runner.run('alias', 'fixture')
                return 'completed'

            with patch.object(runner, '_run', side_effect=run):
                self.assertEqual(runner.run('first', 'fixture'), 'completed')
                self.assertEqual(runner.run('first', 'fixture'), 'completed')

    def test_output_is_bounded_and_final_marker_retained(self):
        with tempfile.TemporaryDirectory() as root:
            result = ProjectChecks(None, output_limit=256)._run(Path(root),
                [sys.executable, '-c', "print('a' * 80000); print('final marker')"], 'fixture')
        self.assertTrue(result['passed'])
        self.assertTrue(result['output_complete'])
        self.assertTrue(result['truncated'])
        self.assertLessEqual(len(result['output']), 256)
        self.assertTrue(result['output'].rstrip().endswith('final marker'))

    def test_inherited_pipe_does_not_block_result(self):
        with tempfile.TemporaryDirectory() as root:
            code = ("import subprocess, sys; "
                    "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'], cwd=sys.base_prefix); "
                    "print('child started', flush=True)")
            result = ProjectChecks(None)._run(Path(root), [sys.executable, '-c', code], 'fixture')
        self.assertEqual(result['exit_code'], 0)
        self.assertIn('child started', result['output'])
        self.assertFalse(result['output_complete'])
        self.assertFalse(result['passed'])
