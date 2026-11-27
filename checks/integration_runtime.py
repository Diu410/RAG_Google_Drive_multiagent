"""Local integration checks; uses the developer test harness and full app dependencies.

Run: python checks/integration_runtime.py. Portable CI checks are test_runtime_invariants.py.
"""
import asyncio
import os
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
import support  # Creates only temporary databases; disables all model autostart.
from langchain_core.documents import Document
from model_profiles import PROFILES
import langchain_utils
from workspace import workspace_scan_cache
from assistant_models import AssistantError
from local_environment import LocalEnvironment
from pydantic_models import QueryInput
from repository_agent import repository_intent
from repository_process import ProjectChecks
from workspace_repository_tools import RepositoryTools
from workspace_documents import WorkspaceDocuments
from local_tools_skill import LocalToolsSkill
from windows_desktop import InstalledApp, Window
from desktop_tool_router import DesktopToolCall, offered_tools, validate_call
from knowledge_skill import KnowledgeSkill, KnowledgeServices
from workspace_router import WorkspaceRouteDecision
from command_intent import requests_project_development
from conversation_control import assistant_identity_reply


class IntegrationTests(unittest.TestCase):
    def test_file_content_requests_do_not_offer_desktop_metadata(self):
        for question in (
            'Прочитай файл Без названия 4.md',
            'Какое время указано в этом файле?',
            'Что внутри этого файла?',
            'Прочитай файл main.py',
            'Прочитай файл index.html',
        ):
            with self.subTest(question=question):
                self.assertEqual(offered_tools(question, True), set())
        self.assertIn('stat', offered_tools('Хочу увидеть размер файла notes.md', True))

    def test_fortunas_name_works_without_model_or_workspace_search(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        env.core.conversation_memory = Mock()
        env.core.agent_planner = Mock()
        with patch.object(env.skill, 'relevant_context') as retrieval:
            session_id = None
            for question in ('А кто такая фортуна?', 'А в честь кого тебя назвали?',
                             'Слушай, почему тебя зовут «Фортуна»?', 'Откуда имя Фортуна?',
                             'В честь кого назвали Фортуну?'):
                response = asyncio.run(env.ask(question, session_id))
                self.assertEqual(response.strategy, 'GENERAL_CHAT')
                self.assertEqual(response.answer_contract['source'], 'CONVERSATION')
                self.assertIn('древнеримской богине' if 'кто такая' not in question else 'древнеримская богиня',
                              response.answer)
                self.assertEqual([action.action_type for action in response.actions], ['SAVE_HISTORY'])
                session_id = response.session_id
            retrieval.assert_not_called()
        env.core.conversation_memory.prepare.assert_not_called()
        env.core.agent_planner.plan.assert_not_called()
        self.assertIsNone(assistant_identity_reply('Что значит «Фортуна» в этом документе?'))
        self.assertIsNone(assistant_identity_reply('В честь кого тебя назвали и какой сегодня день?'))

    def test_everyday_mode_keeps_desktop_tools_without_project_execution(self):
        for question in ('Напиши код доступа из этих документов', 'Напиши скрипт звонка в поликлинику',
                         'Напиши скрипт PowerShell для проверки свободного места на дисках'):
            self.assertFalse(requests_project_development(question), question)
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        desktop = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem),
                                   documents=WorkspaceDocuments(env.filesystem))
        env.core.local_environment = desktop
        run = Mock(side_effect=AssertionError('Project code must not run'))
        terminal = Mock(return_value=({'launched': True}, 'Открыт терминал Windows.'))
        env.core.agent_planner = Mock()
        with patch.object(desktop, '_run', run), patch.object(desktop, '_terminal', terminal):
            for question in ('Исправь ошибку в коде проекта', 'Напиши код на Python для игры в крестики-нолики'):
                response = asyncio.run(env.ask(question))
                self.assertEqual(response.strategy, 'GENERAL_CHAT')
                self.assertIn('терминал', response.answer)
            self.assertEqual(env.knowledge.calls, [])
            env.core.agent_planner.plan.assert_not_called()

            for question in ('/local run python-tests', '/local background_build', 'Запусти тесты Python'):
                response = asyncio.run(env.ask(question))
                self.assertEqual(response.plan_status, 'INCOMPLETE')
                self.assertIn('отключены', response.answer)
            run.assert_not_called()

            help_response = asyncio.run(env.ask('/local'))
            self.assertIn('/local terminal', help_response.answer)
            self.assertNotIn('/local run', help_response.answer)
            response = asyncio.run(env.ask('/local terminal'))
            self.assertEqual(response.plan_status, 'COMPLETED')
            terminal.assert_called_once()
            response = asyncio.run(env.ask('Есть новый PDF-файл?'))
            self.assertEqual(response.strategy, 'LOCAL_ENVIRONMENT')
            self.assertEqual(response.plan_status, 'COMPLETED')

    def test_general_chat_with_selected_folder_and_grounded_switch(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        forbidden = Mock(side_effect=AssertionError('Unexpected library retrieval or routing'))
        keep_talking = Mock(side_effect=['У атома есть ядро.', 'Представь маленькое ядро в большом пространстве.',
                                        'Память хранит рабочие данные программ.'])
        knowledge = KnowledgeSkill(KnowledgeServices(
            route=forbidden, history=lambda session: [], general_chat=keep_talking,
            multi_chain=forbidden, rag_chain=forbidden, document_result=forbidden, verify=forbidden))
        env.skill.router.route = Mock(return_value=WorkspaceRouteDecision(
            route='GENERAL_CHAT', confidence=1, reason='An ordinary conversation'))

        async def run():
            core = support.AssistantCore(
                env.assistant, knowledge, env.core.save_history, workspace_skill=env.skill,
                history_loader=lambda session: env.history.get(session, []))
            with patch.object(env.skill, 'relevant_context', return_value=[]) as search:
                first, _ = await core.process_input(QueryInput(
                    question='Чо внутри атома, если простыми словами?', workspace_id=env.workspace.id, model='FAST'))
                second, _ = await core.process_input(QueryInput(
                    question='А можно объяснить это на примере?', session_id=first.session_id,
                    workspace_id=env.workspace.id, model='FAST'))
                for response in (first, second):
                    self.assertEqual(response.strategy, 'GENERAL_CHAT')
                    self.assertEqual(response.answer_contract['source'], 'CONVERSATION')
                    self.assertEqual(response.results, [])
                    self.assertIsNone(response.verification)
                self.assertIn(first.answer, [message['content'] for message in keep_talking.call_args.args[1]])
                search.assert_not_called()
                explicit, _ = await core.process_input(QueryInput(
                    question='Что сказано про атом в этих документах?', session_id=second.session_id,
                    workspace_id=env.workspace.id, model='FAST'))
                self.assertEqual(explicit.answer_contract['source'], 'WORKSPACE')
                search.assert_called_once()
                self.assertEqual(env.skill.router.route.call_count, 2)
                standalone, _ = await core.process_input(QueryInput(
                    question='Объясни, зачем компьютеру оперативная память', model='FAST'))
                self.assertEqual(standalone.strategy, 'GENERAL_CHAT')
            forbidden.assert_not_called()

        asyncio.run(run())

    def test_semantic_desktop_tools_run_only_with_grounded_authority(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        local = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem), ProjectChecks(env.filesystem))
        env.core.local_environment = local
        cases = {
            'найди в интернете, что значит верити': ('web', 'что значит верити'),
            'Открой браузер': ('default_browser', ''),
            'Открой Blender': ('installed_app', 'Blender'),
        }
        selected = []

        def decide(*, messages, schema, **_):
            payload = json.loads(messages[-1]['content'])
            tool, argument = cases[payload['question']]
            self.assertIn(tool, schema['properties']['tool']['enum'])
            selected.append((tool, argument))
            return SimpleNamespace(text=json.dumps({'tool': tool, 'argument': argument}))

        async def exercise():
            blender = InstalledApp('Blender', 'fixture-blender')
            with patch('model_runtime.get_llm_provider', return_value=SimpleNamespace(structured_generate=decide)), \
                    patch.object(local.desktop, 'apps', return_value=[blender]), \
                    patch.object(local.desktop, 'launch') as launch:
                for phrase in cases:
                    result = await env.ask(phrase)
                    self.assertEqual(result.plan_status, 'COMPLETED')
                    self.assertIn('SELECT_DESKTOP_TOOL', {action.action_type for action in result.actions})
                self.assertEqual(selected, list(cases.values()))
                self.assertIn('что значит верити', parse_qs(urlsplit(env.opened[0]).query)['q'])
                self.assertEqual(env.opened[1], 'https://www.google.com/')
                launch.assert_called_once_with(blender, None)
                (env.root / 'Blender.md').write_text('Локальная заметка', encoding='utf-8')
                result = await env.ask('Открой Blender')
                self.assertEqual(result.strategy, 'WORKSPACE_OPEN')
                self.assertEqual(Path(env.opened[-1]).name, 'Blender.md')
                self.assertEqual(launch.call_count, 1)

        asyncio.run(exercise())
        web = 'Найди в интернете, что значит Верити'
        allowed = offered_tools(web, True)
        self.assertIsNone(validate_call(DesktopToolCall(tool='terminal', argument=''), web, allowed))
        request = 'Открой в браузере Ютуб'
        self.assertIsNone(validate_call(DesktopToolCall(tool='browser', argument='https://example.test/'),
                                        request, offered_tools(request, True)))
        self.assertEqual(offered_tools('«Открой браузер»', True), set())
        self.assertNotIn('default_browser', offered_tools('Покажи, какие браузеры установлены', True))
        self.assertEqual(offered_tools('Открой файл Blender', True, after_file_miss=True), set())
        self.assertNotIn('background_build', offered_tools('Запусти тесты в фоне', True))
        self.assertNotIn('close_window', offered_tools('Только посмотри, не закрывай окно', True))
        self.assertIsNone(validate_call(DesktopToolCall(tool='run', argument='npm-build'),
                                        'Запусти тесты', offered_tools('Запусти тесты', True)))
    def test_recent_chat_pdf_and_system_queries_avoid_source_generation(self):
        import fitz

        env = support.UserEnvironment()
        self.addCleanup(env.close)
        repos = RepositoryTools(env.filesystem)
        checks = ProjectChecks(env.filesystem)
        docs = WorkspaceDocuments(env.filesystem)
        local = LocalEnvironment(env.filesystem, repos, checks, docs)
        env.core.local_environment = local
        env.core.local_tools_skill = LocalToolsSkill(docs, repos, env.skill)
        env.core.agent_planner = Mock()
        (env.root / 'report.pdf').write_bytes(b'prior fixture')

        async def exercise():
            try:
                initial = await env.ask('Какая текущая загрузка системы?')
                self.assertEqual(initial.strategy, 'LOCAL_ENVIRONMENT')
                disk = await env.ask('Сколько осталось места на диске?', initial.session_id)
                advice = await env.ask('Как это можно оптимизировать?', disk.session_id)
                self.assertIn('По предыдущему замеру', advice.answer)
                waiting = await env.ask('Сообщи, когда в папке появится новый PDF', disk.session_id)
                self.assertIn('С начала наблюдения новых PDF сейчас в папке нет',
                              (await env.ask('Есть новый pdf файл?', waiting.session_id)).answer)
                created = await env.ask('Создай pdf файл, назови его oliver и напиши в него "Test literal 547"',
                                        waiting.session_id)
                self.assertIn('Сохранён файл', created.answer)
                self.assertNotIn('GENERATE_RESPONSE', {a.action_type for a in created.actions})
                with fitz.open(env.root / 'oliver.pdf') as pdf:
                    self.assertEqual(pdf[0].get_text().strip(), 'Test literal 547')
                status = await env.ask('Есть новый pdf файл?', created.session_id)
                self.assertIn('oliver.pdf', status.answer)
                incomplete = await env.ask('Создай pdf файл, назови его draft и напиши в него "незакрытая строка',
                                           created.session_id)
                self.assertEqual(incomplete.plan_status, 'WAITING_FOR_USER')
                self.assertFalse((env.root / 'draft.pdf').exists())
                continued = await env.ask('«Точный текст»', incomplete.session_id)
                self.assertIn('Сохранён файл', continued.answer)
                with fitz.open(env.root / 'draft.pdf') as pdf:
                    self.assertEqual(pdf[0].get_text().strip(), 'Точный текст')
                unknown = await env.ask('открой свтеукукп', created.session_id)
                self.assertEqual(unknown.plan_status, 'WAITING_FOR_USER')
                self.assertEqual(env.opened, [])
                await env.ask('Озон', unknown.session_id)
                self.assertEqual(env.opened, ['https://www.ozon.ru/'])
                with self.assertRaisesRegex(AssistantError, 'уже существует'):
                    await env.ask('Создай pdf файл, назови его oliver и напиши в него «Другой текст»', created.session_id)
                with fitz.open(env.root / 'oliver.pdf') as pdf:
                    self.assertEqual(pdf[0].get_text().strip(), 'Test literal 547')
                self.assertFalse((env.root / 'oliver (2).pdf').exists())
                env.core.agent_planner.plan.assert_not_called()
                self.assertEqual(env.knowledge.calls, [])
            finally:
                await local.jobs.close()
        asyncio.run(exercise())
    def test_desktop_preview_apply_undo_and_duplicate_scan(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        env.core.local_environment = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem),
                                                     ProjectChecks(env.filesystem), WorkspaceDocuments(env.filesystem))
        archive = env.root / 'Архив'
        archive.mkdir(exist_ok=True)
        a, b = env.root / 'a.pdf', env.root / 'b.pdf'
        a.write_bytes(b'fixture')
        b.write_bytes(b'fixture')
        (env.root / 'different.pdf').write_bytes(b'another')

        async def exercise():
            duplicates = await env.ask('Найди одинаковые файлы')
            data = next(a.output['data'] for a in duplicates.actions if a.action_type == 'LOCAL_DUPLICATES')
            self.assertEqual(data['groups'], [['a.pdf', 'b.pdf']])
            if sys.platform != 'win32':
                return
            preview = await env.ask('Перенеси все PDF в папку Архив', duplicates.session_id)
            self.assertEqual(preview.plan_status, 'COMPLETED')
            self.assertTrue(a.exists())
            self.assertFalse((archive / 'a.pdf').exists())
            result = await env.ask('Перенеси выбранные файлы', preview.session_id)
            self.assertEqual(result.plan_status, 'COMPLETED')
            self.assertFalse(a.exists())
            self.assertEqual((archive / 'a.pdf').read_bytes(), b'fixture')
            await env.ask('Отмени перенос', preview.session_id)
            self.assertTrue(a.exists())
            self.assertFalse((archive / 'a.pdf').exists())
            preview = await env.ask('Переименуй файл a.pdf в z.pdf', preview.session_id)
            self.assertEqual(preview.plan_status, 'COMPLETED')
            a.write_bytes(b'changed')
            changed = await env.ask('Перенеси выбранные файлы', preview.session_id)
            self.assertEqual(changed.plan_status, 'INCOMPLETE')
            self.assertEqual(a.read_bytes(), b'changed')
            self.assertFalse((env.root / 'z.pdf').exists())

        asyncio.run(exercise())

    def test_desktop_app_folders_and_window_disambiguation(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        local = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem), ProjectChecks(env.filesystem))
        env.core.local_environment = local
        app = InstalledApp('Visual Studio Code', 'fixture-app')
        windows = [Window(1, 2, 'Отчёт — Блокнот', 'notepad'), Window(2, 3, 'Заметки — Блокнот', 'notepad')]

        async def exercise():
            with patch.object(local.desktop, 'apps', return_value=[app]), \
                    patch.object(local.desktop, 'launch') as launch, \
                    patch.object(local.desktop, 'windows', return_value=windows), \
                    patch.object(local.desktop, 'control', return_value=True) as control:
                opened = await env.ask('Открой VS Code с этой папкой')
                self.assertEqual(opened.plan_status, 'COMPLETED')
                launch.assert_called_once_with(app, env.root.resolve())
                ambiguous = await env.ask('Переключись на Блокнот', opened.session_id)
                self.assertEqual(ambiguous.plan_status, 'INCOMPLETE')
                control.assert_not_called()
                closed = await env.ask('Закрой окно «Отчёт»', opened.session_id)
                self.assertEqual(closed.plan_status, 'COMPLETED')
                control.assert_called_once_with(windows[0], close=True)
        asyncio.run(exercise())

    def test_background_tasks_run_after_turn_and_can_be_stopped_from_chat(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        checks = ProjectChecks(env.filesystem)
        local = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem), checks)
        env.core.local_environment = local

        async def exercise():
            try:
                registered = await env.ask('Сообщи, когда в папке появится новый PDF')
                watch = local.jobs.latest('watch', registered.session_id, env.workspace.id)
                self.assertIsNotNone(watch)
                (env.root / 'Пришёл.pdf').write_bytes(b'fixture')
                await asyncio.wait_for(asyncio.shield(watch.task), 6)
                self.assertEqual(watch.status, 'COMPLETED')
                self.assertIn('Пришёл.pdf', (await env.ask('Покажи фоновые задачи')).answer)
                argv = [sys.executable, '-u', '-c', 'import time; print("build fixture", flush=True); time.sleep(15)']
                with patch.object(checks, 'discover', return_value={'npm-build': {'argv': argv}}):
                    build_turn = await env.ask('Запусти сборку в фоне', registered.session_id)
                    build = local.jobs.latest('build', build_turn.session_id, env.workspace.id)
                    async with asyncio.timeout(6):
                        while b'build fixture' not in build.log:
                            await asyncio.sleep(.05)
                    log = await env.ask('Покажи конец лога', registered.session_id)
                    self.assertIn('build fixture', log.answer)
                    await env.ask('Останови эту сборку', registered.session_id)
                    await asyncio.wait_for(asyncio.shield(build.task), 8)
                    self.assertEqual(build.status, 'CANCELLED')
            finally:
                await local.jobs.close()
        asyncio.run(exercise())

    def test_direct_desktop_commands_use_original_input_and_journal(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        env.core.local_environment = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem),
                                                     ProjectChecks(env.filesystem))
        env.core.agent_planner = Mock()
        (env.root / 'module.py').write_text('class Example:\n    async def method(self):\n        pass\n', encoding='utf-8')
        (env.root / 'sample.html').write_text(
            '<meta http-equiv="refresh" content="0;url=https://example.test">'
            '<h1>Заголовок</h1><script>private_script()</script><button>Кнопка</button>', encoding='utf-8')
        (env.root / '.env').write_text('TEST_VALUE=fixture', encoding='utf-8')
        (env.root / 'Северные дороги.md').write_text('Локальная заметка', encoding='utf-8')
        tests = env.root / 'tests'
        tests.mkdir()
        (tests / 'test_basic.py').write_text(
            'import unittest\nclass TestBasic(unittest.TestCase):\n'
            '    def test_example(self):\n        self.assertEqual(1 + 1, 2)\n', encoding='utf-8')

        async def ask():
            first = await env.ask('Покажи функции и классы в файле module.py')
            self.assertEqual(first.strategy, 'LOCAL_ENVIRONMENT')
            data = next(a.output['data'] for a in first.actions if a.action_type == 'LOCAL_SYMBOLS')
            self.assertEqual([(r['name'], r['start']) for r in data['symbols']], [('Example', 1), ('Example.method', 2)])
            self.assertEqual(first.answer_contract['source'], 'EXECUTION')
            html = await env.ask('Покажи снимок HTML sample.html', first.session_id)
            self.assertIn('Заголовок', html.answer)
            self.assertIn('Кнопка', html.answer)
            self.assertNotIn('private_script', html.answer)
            rejected = await env.ask('/local stat .env', first.session_id)
            self.assertEqual(rejected.plan_status, 'INCOMPLETE')
            escaped = await env.ask('/local folder ..', first.session_id)
            self.assertEqual(escaped.plan_status, 'INCOMPLETE')
            no_workspace = await env.core.process_input(QueryInput(question='/local run python-tests', model='FAST'))
            self.assertEqual(no_workspace[0].plan_status, 'INCOMPLETE')
            check = await env.ask('Запусти тесты проекта', first.session_id)
            self.assertEqual(check.plan_status, 'COMPLETED')
            result = next(a.output['data'] for a in check.actions if a.action_type == 'REPOSITORY_CHECK')
            self.assertIn('Ran 1 test', result['output'])
            self.assertTrue(result['passed'])
            if sys.platform == 'win32':
                with patch.dict(os.environ, FORTUNA_TEST_PRIVATE_VALUE='fixture'), \
                        patch('local_environment.subprocess.Popen', return_value=SimpleNamespace(pid=123)) as start:
                    terminal = await env.ask('Открой терминал здесь', first.session_id)
                    self.assertEqual(terminal.plan_status, 'COMPLETED')
                    self.assertEqual(start.call_args.args[0][1:], ['/D'])
                    self.assertEqual(Path(start.call_args.args[0][0]).name, 'cmd.exe')
                    self.assertEqual(start.call_args.kwargs['cwd'], env.root.resolve())
                    self.assertNotIn('FORTUNA_TEST_PRIVATE_VALUE', start.call_args.kwargs['env'])
            launched, _ = await env.core.process_input(QueryInput(question='/local browser https://example.test', model='FAST'))
            self.assertEqual(launched.plan_status, 'COMPLETED')
            youtube = await env.ask('ютубэ открыть', first.session_id)
            self.assertTrue(next(a.output['data']['launched'] for a in youtube.actions if a.action_type == 'LOCAL_BROWSER'))
            search = await env.ask('Найди в интернете «C++ & Rust»', first.session_id)
            self.assertIn('первую страницу', search.answer)
            self.assertTrue(next(a.output['data']['launched'] for a in search.actions if a.action_type == 'LOCAL_WEB'))
            self.assertEqual(env.opened[:2], ['https://example.test', 'https://www.youtube.com/'])
            self.assertEqual(len(env.opened), 3)
            url = urlsplit(env.opened[-1])
            self.assertEqual((url.scheme, url.hostname, url.path), ('https', 'www.google.com', '/search'))
            self.assertEqual(parse_qs(url.query), {'q': ['C++ & Rust']})
            local = await env.ask('Открой Северные дороги', first.session_id)
            self.assertEqual(local.strategy, 'WORKSPACE_OPEN')
            self.assertEqual(Path(env.opened[-1]).name, 'Северные дороги.md')
            active_file = await env.ask('Сколько весит этот файл?', first.session_id)
            self.assertIn('Северные дороги.md', active_file.answer)
            unknown = await env.ask('Открой Сад северного света', first.session_id)
            self.assertEqual(unknown.strategy, 'LOCAL_ENVIRONMENT')
            self.assertEqual(parse_qs(urlsplit(env.opened[-1]).query), {'q': ['Сад северного света']})
            opened_count = len(env.opened)
            missing = await env.ask('Открой файл отсутствует.md', first.session_id)
            self.assertIn('не найден', missing.answer)
            self.assertEqual(len(env.opened), opened_count)
            self.assertEqual(env.knowledge.calls, [])
            env.core.agent_planner.plan.assert_not_called()

        self.assertIsNone(repository_intent('Что делает /local run python-tests?'))
        asyncio.run(ask())

    def test_watch_detects_actual_file_revision_and_honours_cancellation(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        env.core.local_environment = LocalEnvironment(env.filesystem, RepositoryTools(env.filesystem),
                                                     ProjectChecks(env.filesystem))
        path = env.root / 'watch.txt'
        path.write_text('initial', encoding='utf-8')
        first_sample = asyncio.Event()
        original = env.core.local_environment._file

        async def exercise():
            loop = asyncio.get_running_loop()

            def sample(*args):
                result = original(*args)
                loop.call_soon_threadsafe(first_sample.set)
                return result

            with patch.object(env.core.local_environment, '_file', side_effect=sample):
                running = asyncio.create_task(env.ask('Сообщи, когда изменится файл watch.txt'))
                await asyncio.wait_for(first_sample.wait(), 4)
                path.write_text('new revision', encoding='utf-8')
                response = await asyncio.wait_for(running, 4)
                self.assertEqual(next(a.output['data']['event'] for a in response.actions
                                      if a.action_type == 'LOCAL_WATCH'), 'changed')
                first_sample.clear()
                running = asyncio.create_task(env.ask('/local watch watch.txt'))
                await asyncio.wait_for(first_sample.wait(), 4)
                self.assertTrue(env.core.cancel_task(next(iter(env.core.active_tasks))))
                with self.assertRaisesRegex(AssistantError, 'отменена'):
                    await asyncio.wait_for(running, 4)

        asyncio.run(exercise())

    def test_rag_returns_exact_complete_chunks_seen_by_writer(self):
        class Provider:
            def count_prompt(self, rows, *args):
                return sum(len(row['content']) for row in rows) // 4
            def generate(self, messages, **options):
                self.messages, self.options = messages, options
                return SimpleNamespace(text='Answer')
        provider = Provider()
        documents = [Document(page_content=letter * 2400,
            metadata={'source': letter + '.md', 'chunk_id': letter}) for letter in 'ABC']
        profile = replace(PROFILES['BALANCED'], context_size=2048, max_tokens=256)
        with patch.dict(PROFILES, BALANCED=profile), \
                patch('model_runtime.get_llm_provider', return_value=provider), \
                patch.object(langchain_utils, 'current_retriever', object()), \
                patch.object(langchain_utils, 'HybridRetriever', return_value=lambda _: documents):
            chain = langchain_utils.get_rag_chain(model='BALANCED')
            self.assertIsNotNone(chain)
            result = chain.invoke({'input': 'Question', 'chat_history': []})
        selected = result['context']
        self.assertGreater(len(selected), 0)
        self.assertLess(len(selected), len(documents))
        packet = '\n'.join(row['content'] for row in provider.messages)
        for document in documents:
            self.assertEqual(document.page_content in packet,
                             any(d.metadata['chunk_id'] == document.metadata['chunk_id'] for d in selected))
            self.assertNotIn('prompt_coverage', document.metadata)
        self.assertEqual(selected[0].metadata['prompt_coverage']['omitted_chunks'], 3 - len(selected))

    def test_scan_snapshot_reused_until_write_invalidates_it(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        token = workspace_scan_cache.set({})
        try:
            with patch.object(env.filesystem, '_sync_index', wraps=env.filesystem._sync_index) as scans:
                env.filesystem.sync_index(env.workspace.id)
                # Simulate elapsed LLM time without sleeping or staling revisions.
                snapshot = workspace_scan_cache.get()
                for key, (_, result) in list(snapshot.items()):
                    snapshot[key] = (0, result)
                env.filesystem.sync_index(env.workspace.id)
                self.assertEqual(scans.call_count, 1)
                snapshot.clear()
                env.filesystem.sync_index(env.workspace.id)
                self.assertEqual(scans.call_count, 2)
        finally:
            workspace_scan_cache.reset(token)

    def test_cold_search_charges_rejected_text_and_stops_reading(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        env.filesystem.sync_index(env.workspace.id)
        records = [SimpleNamespace(readable=True, relative_path=str(i), size=1) for i in range(100)]
        coverage = {}
        with patch.object(env.repository, 'indexed_files', return_value=records), \
                patch.object(env.filesystem, 'read_text_file', return_value=(None, None, 'x' * 11)) as reads:
            rows = list(env.filesystem.searchable_files(env.workspace.id, synchronize=False,
                                                       max_total_bytes=10, coverage=coverage))
        self.assertEqual(rows, [])
        self.assertEqual(reads.call_count, 1)
        self.assertEqual(coverage['extracted_bytes'], 11)
        self.assertTrue(coverage['budget_exhausted'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
