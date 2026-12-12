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
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
import support  # Creates only temporary databases; disables all model autostart.
from langchain_core.documents import Document
from model_profiles import PROFILES
import langchain_utils
from workspace import workspace_scan_cache
from assistant_models import AssistantError
from local_environment import LocalEnvironment
from pydantic_models import QueryInput, VerificationClaim, VerificationResult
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
    def test_workspace_context_mode_saves_literal_leads_outside_the_streamed_answer(self):
        import main
        from workspace_rag_diagnostics import ask_stream, stream_client

        env = support.UserEnvironment()
        self.addCleanup(env.close)
        path = 'Соглашение.md'
        source = 'Срок встречи зависит от ответа получателя. Дата будет выбрана после звонка.'
        question = 'Что в заметке «Соглашение» сказано о сроке встречи?'
        draft = 'Встреча будет 25 мая.'
        (env.root / path).write_text(source, encoding='utf-8')
        (env.root / 'Другая заметка.md').write_text('Срок встречи назначен на 19 июня.', encoding='utf-8')
        workspace = main.workspace_repository.select(str(env.root))
        provider = Mock()
        provider.count_prompt = None
        provider.generate.return_value = SimpleNamespace(text=draft, metrics=None)

        def verify(query, text, sources, *args, **kwargs):
            return text, VerificationResult(status='UNSUPPORTED', checked_answer=text,
                claims=[VerificationClaim(text=text, status='UNSUPPORTED')])

        async def run():
            request = QueryInput(question=question, workspace_id=workspace.id,
                source_scope={'kind': 'files', 'files': [path]}, use_multi_agent=True)
            strict = await ask_stream(main.app, request)
            context_request = request.model_copy(update={'rag_answer_mode': 'context',
                'chat_id': str(uuid4()), 'request_id': str(uuid4())})
            context = await ask_stream(main.app, context_request)
            repeated = await ask_stream(main.app, context_request.model_copy(update={'session_id': context.session_id}))
            self.assertEqual(repeated.task_id, context.task_id)
            self.assertEqual(context.answer, strict.answer)
            self.assertEqual(context.verification.status, strict.verification.status)
            self.assertNotIn('related_passages', strict.verification.review_details)
            excerpts = context.verification.review_details['related_passages']
            self.assertEqual(excerpts, [{'source': path, 'text': source, 'source_chunk_id': context.results[0].chunk_id}])
            self.assertNotIn(draft, context.answer)
            async with stream_client(main.app) as client:
                saved = await client.get(f'/chats/{context_request.chat_id}')
            saved.raise_for_status()
            user, reply = saved.json()['messages']
            self.assertEqual(user['rag_answer_mode'], 'context')
            self.assertEqual(reply['content'], context.answer)
            self.assertEqual(reply['verification']['review_details']['related_passages'], excerpts)

        with patch('settings.VERIFIER_ENABLED', True), patch('settings.ANSWER_REVIEW_MODE', 'contextual'), \
             patch('model_runtime.get_llm_provider', return_value=provider), \
             patch('answer_review.review_answer', side_effect=verify):
            asyncio.run(run())

    def test_optimistic_auditor_cannot_assign_the_recipients_deadline_to_the_writer(self):
        from evidence_audit import EvidenceAuditor, EvidenceRelation

        quote = 'Башню нужно достроить до твоего возвращения.'
        comparison = EvidenceRelation(claim_subject='соглашение', source_subject='соглашение',
            claim_predicate='достроить башню до возвращения автора', source_predicate=quote,
            claim_modality='FACT', source_modality='TEXTUAL_STATEMENT', source_subject_kind='DOCUMENT',
            same_subject=True, same_predicate=True, same_modality=True, relevant_to_question=True)
        source = [{'chunk_id': 'letter', 'text': quote}]
        claim = VerificationClaim(text='В соглашении башню обещают достроить до возвращения автора.',
                                  status='SUPPORTED', source_chunk_ids=['letter'], evidence_quote=quote)
        auditor = EvidenceAuditor(None, None)
        self.assertFalse(auditor.evaluate(claim, source, comparison))
        self.assertEqual(auditor.guard_rejection, 'recipient_ownership')
        correctly_attributed = claim.model_copy(update={'text': claim.text.replace('автора', 'адресата')})
        self.assertTrue(auditor.evaluate(correctly_attributed, source, comparison))

    def test_workspace_keeps_the_verified_author_paragraph_without_switching_speakers(self):
        from answer_publication import publish_workspace_answer

        first = 'В заметке автор пишет, что сомневается в пользе утреннего совещания.'
        follow = 'При этом он всегда считал, что после совещания, по его мнению, остаётся мало времени.'
        guess = 'Совещание отменили.'
        paragraph = f'{first} {follow}'
        draft = f'{paragraph}\n\n{guess}'
        quote = 'Сомневаюсь в пользе утреннего совещания. После совещания остаётся мало времени.'
        sources = [{'chunk_id': source_id, 'text': quote, 'metadata': {'source': source_id}}
                   for source_id in ('note.md', 'other.md')]
        claim = VerificationClaim(text=first, status='SUPPORTED', evidence_quote=quote, source_chunk_ids=['note.md'])
        resume = claim.model_copy(update={'text': follow})
        check = VerificationResult(status='PARTIALLY_SUPPORTED', checked_answer=draft,
            claims=[claim, resume, VerificationClaim(text=guess, status='UNSUPPORTED')],
            review_details={'evidence_audits': [{'text': sentence, 'supported': True,
                'comparison': {'claim_subject': 'автор'}} for sentence in (first, follow)]})
        inputs = {'strategy': 'WORKSPACE_QA', 'final': draft, 'results': sources}
        with patch('settings.VERIFIER_ENABLED', True):
            result = publish_workspace_answer({**inputs, 'verification': check}, 'Как автор относится к совещанию?')
            self.assertEqual(result['final'], paragraph)
            self.assertEqual(result['verification'].claims, [claim, resume])
            ambiguous = resume.model_copy(update={'source_chunk_ids': ['other.md']})
            switched = check.model_copy(update={'claims': [claim, ambiguous, check.claims[-1]]})
            declined = publish_workspace_answer({**inputs, 'verification': switched}, 'Как автор относится к совещанию?')
            self.assertNotIn(follow, declined['final'])

    def test_workspace_quoted_filename_keeps_the_rest_of_the_question_for_rag(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        path = 'Путеводитель.md'
        fact = 'В сомнительном случае проверьте услышанное сами.'
        question = 'Что в заметке «Путеводитель» сказано о доверии к чужим словам? Кратко.'
        (env.root / path).write_text(fact, encoding='utf-8')
        provider = Mock()
        provider.count_prompt = None
        provider.generate.return_value = SimpleNamespace(text=fact, metrics=None)

        def verify(query, draft, sources, *args, **kwargs):
            self.assertEqual(query, question)
            self.assertEqual([source['metadata']['source'] for source in sources], [path])
            claim = VerificationClaim(text=draft, status='SUPPORTED', basis='EXPLICIT',
                source_chunk_ids=[sources[0]['chunk_id']], evidence_quote=fact)
            return draft, VerificationResult(status='SUPPORTED', checked_answer=draft, claims=[claim])

        with patch('settings.VERIFIER_ENABLED', True), patch('settings.ANSWER_REVIEW_MODE', 'contextual'), \
                patch('answer_review.review_answer', side_effect=verify) as reviewer, \
                patch('model_runtime.get_llm_provider', return_value=provider):
            response, _ = asyncio.run(env.core.process_input(QueryInput(question=question,
                workspace_id=env.workspace.id, source_scope={'kind': 'files', 'files': [path]})))

        self.assertEqual(response.answer, fact)
        self.assertEqual(response.strategy, 'WORKSPACE_QA')
        reviewer.assert_called_once()

    def test_compact_review_retains_all_passages_and_resolves_original_source_ids(self):
        from answer_review import _assess, _sources, _statements

        quote = 'В резервной фазе разрешена масса до 11 кг.'
        sources = [{'chunk_id': 'workspace:long:source:uuid:older:duplicate',
                    'text': 'В предыдущей редакции предельная масса 17 кг.', 'metadata': {'source': 'Старая.md'}},
                   {'chunk_id': 'workspace:long:source:uuid:actual:elsewhere', 'text': quote,
                    'metadata': {'source': 'Новая.md'}},
                   {'chunk_id': 'workspace:long:source:uuid:calculation',
                    'text': 'kind,amount\nregular,3\nregular,4', 'metadata': {'source': 'Данные.csv'}}]
        statements = _statements(quote, sources)
        corpus, evidence = _sources(sources)
        calls = []

        def count(messages, *_):
            packet = json.loads(messages[-1]['content'])
            return 3200 if packet['sources'][0]['chunk_id'] == 'd0' else 3900

        def generate(*, messages, **options):
            packet = json.loads(messages[-1]['content'])
            calls.append(packet)
            key = next(iter(statements))
            return SimpleNamespace(text=json.dumps({'assessments': {key: {'v': 'S', 'p': True, 'q': ['q0']}}, 'issues': []}))

        details = {'passes': 0}
        claims, _, kept = _assess(SimpleNamespace(count_prompt=count, structured_generate=generate),
                                 'Какая предельная масса сейчас?', statements, corpus, evidence, 'FAST', details=details)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['sources'][0]['source'], 'Новая.md')
        self.assertEqual(calls[0]['candidate_quotes'][0], 'q0')
        self.assertEqual({row['source']: sorted(row['passages'].values()) for row in calls[0]['sources']},
                         {row['source']: sorted(row['passages'].values()) for row in corpus})
        calculation, = calls[0]['source_calculations']
        table, = [source for source in calls[0]['sources'] if source['source'] == 'Данные.csv']
        self.assertEqual(calculation['chunk_id'], table['chunk_id'])
        self.assertEqual(calculation['table_sums'][0]['source_lines'], [2, 3])
        self.assertEqual(kept, corpus)
        self.assertEqual(details['compact_packets'], 1)
        self.assertEqual(claims['0'].source_chunk_ids, [sources[1]['chunk_id']])

    def test_workspace_branch_audit_keeps_only_the_supported_ending(self):
        from answer_publication import publish_workspace_answer
        from answer_review import review_answer

        question = 'Что пилот делает в первой концовке и во второй концовке?'
        left = 'В первой концовке пилот отключает маяк.'
        right = 'Во второй концовке пилот чинит антенну.'
        swapped = 'В первой концовке пилот чинит антенну. Во второй концовке пилот отключает маяк.'
        partial = ('Перед развилкой пилот выбирает маршрут.\n'
                   'Первый исход: пилот отключает маяк. Затем пилот запирает ворота и уходит.')
        both = partial + '\nВторой исход: пилот чинит антенну.'
        for label, document, draft, status in (
            ('both', both, f'{left} {right}', 'SUPPORTED'),
            ('missing', partial, f'{left} {right}', 'PARTIALLY_SUPPORTED'),
            ('moved', partial, f'{left} Он запирает ворота, и он уходит. Во второй концовке пилот выбирает маршрут.',
             'PARTIALLY_SUPPORTED'),
            ('swapped', both, swapped, 'UNSUPPORTED'),
        ):
            with self.subTest(case=label), patch('settings.VERIFIER_ENABLED', True):
                sources = [{'chunk_id': 'story', 'text': document, 'metadata': {'source': 'plot.md'}}]

                def generate(*, messages, schema, **options):
                    if 'claim_subject' in schema['properties']:
                        value = {'claim_subject': 'пилот', 'source_subject': 'пилот',
                                 'claim_predicate': 'поступок пилота', 'source_predicate': document,
                                 'claim_modality': 'FACT', 'source_modality': 'FACT', 'source_subject_kind': 'PERSON',
                                 'same_subject': True, 'same_predicate': True, 'same_modality': True,
                                 'relevant_to_question': True}
                    else:
                        packet = json.loads(messages[-1]['content'])
                        ids = list(packet['sources'][0]['passages'])
                        value = {'assessments': {key: {'v': 'S', 'p': True, 'q': ids}
                                                 for key in packet['assess_only']}, 'issues': []}
                    return SimpleNamespace(text=json.dumps(value))

                answer, review = review_answer(question, draft, sources, 'WORKSPACE_QA', 'FAST',
                                               client=SimpleNamespace(structured_generate=generate))
                result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': answer,
                    'draft': draft, 'verification': review, 'results': sources}, question)
                self.assertEqual(result['verification'].status, status)
                self.assertEqual(left in result['final'], label != 'swapped')
                self.assertEqual(right in result['final'], label == 'both')
                if label in {'missing', 'moved'}:
                    self.assertIn('недостаточно сведений о концовке №2', result['final'])
                if label == 'moved':
                    self.assertIn('Он запирает ворота, и он уходит.', result['final'])
                if label != 'both':
                    self.assertTrue(any(row['guard_rejection'] == 'branch_scope'
                                       for row in review.review_details['evidence_audits']))

    def test_workspace_auto_checks_a_literal_name_and_source_followup_reuses_user_question(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        note = 'Сажит — хранитель северного архива.'
        path = 'Хранитель.md'
        question = 'Кто такой Сажит?'
        redirect = 'Посмотри в директории тупень'
        route = Mock(return_value=WorkspaceRouteDecision(route='GENERAL_CHAT', confidence=0.9, reason='general'))
        env.skill.router.route = route
        provider = Mock()
        provider.count_prompt = None
        provider.generate.return_value = SimpleNamespace(text=note, metrics=None)

        def verify(query, draft, sources, *args, **kwargs):
            self.assertEqual(query, question)
            self.assertEqual([source['metadata']['source'] for source in sources], [path])
            proof = VerificationClaim(text=draft, status='SUPPORTED', basis='EXPLICIT',
                source_chunk_ids=[sources[0]['chunk_id']], evidence_quote=note)
            return draft, VerificationResult(status='SUPPORTED', checked_answer=draft, claims=[proof])

        async def run():
            with patch('settings.VERIFIER_ENABLED', True), patch('answer_review.review_answer', side_effect=verify), \
                    patch('model_runtime.get_llm_provider', return_value=provider):
                first = await env.ask(question)
                self.assertEqual(first.strategy, 'GENERAL_CHAT')
                (env.root / path).write_text(note, encoding='utf-8')
                continued = await env.ask(redirect, first.session_id)
                self.assertIn('хранитель северного архива', continued.answer)
                self.assertEqual(continued.strategy, 'WORKSPACE_QA')
                self.assertEqual(continued.answer_contract['resolved_question'], question)
                self.assertEqual(continued.answer_contract['question'], redirect)
                self.assertEqual(env.history[first.session_id][-2]['content'], redirect)
                standalone = await env.ask(question)
                self.assertIn('хранитель северного архива', standalone.answer)
                self.assertEqual(standalone.strategy, 'WORKSPACE_QA')
                route.assert_called_once()
                orphan = await env.ask('А по локальным файлам?')
                self.assertEqual(orphan.strategy, 'WORKSPACE_CLARIFICATION')

        asyncio.run(run())

    def test_workspace_literal_recovery_checks_two_exact_links_before_publication(self):
        from answer_publication import publish_workspace_answer
        from answer_review import review_answer

        question = 'Кто подписал ведомость для узла RG-81? Укажи номер ведомости.'
        mapping = 'Узел RG-81 передан по ведомости KC-20.'
        signature = 'В ведомости KC-20 расписалась Анна Демина.'
        good = 'Ведомость KC-20 для узла RG-81 подписала Анна Демина.'
        for label, draft, rows, accepted, expected in (
            ('matching', good, [mapping, signature], True, True),
            ('swapped ID', good.replace('KC-20', 'KC-29'), [mapping, signature], True, False),
            ('different namespace', good, [mapping, signature.replace('ведомости', 'накладной')], True, False),
            ('same file', good, [mapping, signature], True, False),
            ('reused ID', good, [mapping, 'В журнале KC-20 сказано, что в ведомости KC-20 расписалась Анна Демина.'], True, False),
            ('conflict', good, [mapping, signature, 'В ведомости KC-20 расписался Иван Лисин.'], True, False),
            ('negated link', good, [mapping.replace('передан', 'не передан'), signature], True, False),
            ('following condition', good, [mapping, signature + ' Только в демонстрационной записи.'], True, False),
            ('inapplicable', good, [mapping, signature], False, False),
        ):
            with self.subTest(case=label), patch('settings.VERIFIER_ENABLED', True):
                sources = [{'chunk_id': str(i), 'text': text,
                            'metadata': {'source': 'same.txt' if label == 'same file' else f'{i}.txt'}}
                           for i, text in enumerate(rows)]
                calls = []

                def generate(*, messages, schema, **options):
                    packet = json.loads(messages[-1]['content'])
                    if 'together' in schema['properties']:
                        calls.append(packet)
                        value = {'0': True, '1': True, 'together': accepted}
                    else:
                        value = {'assessments': {'0': {'v': 'U', 'q': [], 'p': True}}, 'issues': []}
                    return SimpleNamespace(text=json.dumps(value))

                answer, review = review_answer(question, draft, sources, 'WORKSPACE_QA', 'FAST',
                                               client=SimpleNamespace(structured_generate=generate))
                result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': answer,
                    'draft': draft, 'verification': review, 'results': sources}, question)
                self.assertNotIn(draft, result['final'])
                if expected:
                    self.assertEqual(result['verification'].status, 'SUPPORTED')
                    self.assertEqual([claim.evidence_quote for claim in result['verification'].claims], rows)
                    self.assertEqual([claim.source_chunk_ids for claim in result['verification'].claims], [['0'], ['1']])
                    self.assertEqual(len(calls), 1)
                    self.assertEqual([row['text'] for row in calls[0]['sources']], rows)
                else:
                    self.assertEqual(result['verification'].status, 'UNSUPPORTED')
                    self.assertEqual(len(calls), int(label == 'inapplicable'))
                    self.assertNotIn('Анна Демина', result['final'])

    def test_workspace_literal_recovery_keeps_absence_at_document_scope(self):
        from answer_publication import publish_workspace_answer
        from answer_review import review_answer

        question = 'Какой график дежурств указан?'
        quote = 'Инструкция не содержит графика дежурств.'
        scoped = 'В найденных фрагментах график дежурств не указан.'
        for draft, other, verdict, recovered in (
            (scoped, '', {'0': True, 'together': True}, True),
            ('В просмотренных фрагментах не указан график дежурств.', '', {'0': True, 'together': True}, True),
            (scoped, '', {'0': True}, False),
            (scoped, 'Справка содержит график дежурств. В субботу дежурит отдел А.', {'0': True, 'together': True}, False),
            ('Ни в одном документе не указан график дежурств.', '', {'0': True, 'together': True}, False),
        ):
            with self.subTest(draft=draft, other=other, verdict=verdict), patch('settings.VERIFIER_ENABLED', True):
                sources = [{'chunk_id': str(i), 'text': text, 'metadata': {'source': f'{i}.md'}}
                           for i, text in enumerate((quote, other)) if text]

                def generate(*, schema, **options):
                    value = verdict if 'together' in schema['properties'] else {
                        'assessments': {'0': {'v': 'U', 'q': [], 'p': False}}, 'issues': []}
                    return SimpleNamespace(text=json.dumps(value))

                answer, review = review_answer(question, draft, sources, 'WORKSPACE_QA', 'FAST',
                                               client=SimpleNamespace(structured_generate=generate))
                result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': answer,
                    'draft': draft, 'verification': review, 'results': sources}, question)
                self.assertEqual(result['verification'].status, 'SUPPORTED' if recovered else 'UNSUPPORTED')
                if recovered:
                    self.assertIn('Инструкция не содержит графика дежурств', result['final'])
                    self.assertEqual(result['verification'].claims[0].evidence_quote, quote)

        unrelated = [{'chunk_id': 'contacts', 'text': 'Инструкция содержит контакты дежурного отдела.'}]
        gap_review = SimpleNamespace(structured_generate=lambda **_: SimpleNamespace(text=json.dumps({
            'assessments': {'0': {'v': 'M', 'q': [], 'p': False}}, 'issues': []})))
        with patch('settings.VERIFIER_ENABLED', True):
            answer, review = review_answer(question, scoped, unrelated, 'WORKSPACE_QA', 'FAST', client=gap_review)
            result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': answer,
                'draft': scoped, 'verification': review, 'results': unrelated}, question)
        self.assertEqual(result['final'], scoped)
        self.assertEqual(result['verification'].status, 'INSUFFICIENT_INFORMATION')
        self.assertEqual(result['verification'].claims[0].source_chunk_ids, [])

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

    def test_selected_workspace_sources_are_required_for_answers(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        path = 'Код.md'
        (env.root / path).write_text('Код каппы — ALPHA.', encoding='utf-8')
        route = Mock(return_value=WorkspaceRouteDecision(route='GENERAL_CHAT', confidence=0.1, reason='uncertain'))
        env.skill.router.route = route

        async def run():
            for selection in ({'kind': 'workspace'}, {'kind': 'files', 'files': [path]}):
                with self.subTest(selection=selection):
                    with patch.object(env.skill, 'relevant_context', return_value=[]) as retrieve:
                        response, _ = await env.core.process_input(QueryInput(question='Какой код каппы?',
                            workspace_id=env.workspace.id, source_scope=selection))
                    retrieve.assert_called_once()
                    self.assertEqual(retrieve.call_args.kwargs['source_scope']['kind'], selection['kind'])
                    self.assertEqual(response.strategy, 'WORKSPACE_QA')
                    self.assertEqual(response.answer_contract['source'], 'WORKSPACE')
            route.assert_not_called()
            self.assertEqual(env.knowledge.calls, [])

        asyncio.run(run())

    def test_named_file_analysis_obeys_scope_and_publishes_only_checked_prose(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        path = 'facts.md'
        fact = 'Код проекта Каппа — ALPHA.'
        unsupported = 'Проект завершится в четверг.'
        draft = f'{fact}\n\n{unsupported}'
        (env.root / path).write_text(fact, encoding='utf-8')
        (env.root / 'other.md').write_text('Описание другого проекта.', encoding='utf-8')
        provider = Mock()
        provider.count_prompt = None
        provider.generate.return_value = SimpleNamespace(text=draft, metrics=None)

        def review(question, text, sources, *args, **kwargs):
            self.assertEqual(text, draft)
            self.assertEqual([source['metadata']['source'] for source in sources], [path])
            return text, VerificationResult(status='PARTIALLY_SUPPORTED', checked_answer=text, claims=[
                VerificationClaim(text=fact, status='SUPPORTED', source_chunk_ids=[sources[0]['chunk_id']],
                                  evidence_quote=fact),
                VerificationClaim(text=unsupported, status='UNSUPPORTED')])

        async def ask(selected):
            response, _ = await env.core.process_input(QueryInput(question=f'Проанализируй файл {path}!',
                workspace_id=env.workspace.id, source_scope={'kind': 'files', 'files': [selected]}))
            return response

        with patch('settings.VERIFIER_ENABLED', True), patch('settings.ANSWER_REVIEW_MODE', 'contextual'), \
             patch('model_runtime.get_llm_provider', return_value=provider), \
             patch('answer_review.review_answer', side_effect=review) as check:
            excluded = asyncio.run(ask('other.md'))
            self.assertIn('вне выбранной области', excluded.answer)
            provider.generate.assert_not_called()
            check.assert_not_called()
            response = asyncio.run(ask(path))
        self.assertEqual(response.strategy, 'WORKSPACE_QA')
        self.assertEqual(response.answer, fact)
        self.assertEqual(response.draft, draft)
        self.assertEqual(response.verification.checked_answer, fact)
        self.assertEqual([claim.text for claim in response.verification.claims], [fact])
        self.assertEqual(response.verification.review_details['draft_verification']['claims'][1]['status'],
                         'UNSUPPORTED')
        final = next(action for action in response.actions if action.action_type == 'FINALIZE_RESPONSE')
        self.assertEqual(final.output['data']['answer'], response.answer)
        self.assertEqual(env.history[response.session_id][-1]['content'], fact)

    def test_workspace_publication_requires_exact_text_and_literal_evidence(self):
        from answer_publication import publish_workspace_answer

        fact = 'Дневная смена использует код ALPHA.'
        qualifier = 'Тот же код применим ночью.'
        separate_fact = 'Дневная смена начинает работу в девять часов.'
        draft = f'{fact} {qualifier}\n\n{separate_fact}'
        sources = [{'chunk_id': 'shift', 'text': f'{fact}\n{separate_fact}', 'metadata': {'source': 'График.md'}}]
        check = VerificationResult(status='PARTIALLY_SUPPORTED', checked_answer=draft, claims=[
            VerificationClaim(text=fact, status='SUPPORTED', source_chunk_ids=['shift'], evidence_quote=fact),
            VerificationClaim(text=qualifier, status='UNSUPPORTED'),
            VerificationClaim(text=separate_fact, status='SUPPORTED', source_chunk_ids=['shift'],
                              evidence_quote=separate_fact)])
        data = {'strategy': 'WORKSPACE_QA', 'final': draft, 'results': sources, 'verification': check}
        with patch('settings.VERIFIER_ENABLED', True):
            published = publish_workspace_answer(data, 'Что известно о сменах?')
            self.assertEqual(published['final'], separate_fact)
            self.assertEqual(published['draft'], draft)
            for previous, excerpts, status in ((check.model_copy(update={'checked_answer': fact}), sources, 'UNAVAILABLE'),
                                               (check, [{**sources[0], 'text': fact}], 'UNSUPPORTED')):
                result = publish_workspace_answer({**data, 'verification': previous, 'results': excerpts},
                                                  'Что известно о сменах?')
                self.assertNotIn(separate_fact, result['final'])
                self.assertFalse(result['verification'].claims)
                self.assertEqual(result['verification'].status, status)

    def test_verified_short_answer_can_keep_an_independent_sentence_after_new_review(self):
        from answer_contract import current_contract, make_contract
        from answer_publication import publish_workspace_answer

        question = 'Какие предельные времена для бега на 5 и 10 км? Кратко.'
        fact = 'Для бега на 5 км предельное время — ≤ 17:00, для 10 км — ≤ 38:00.'
        qualifier = 'В постановке вопроса эти числа отражают длительность тренировки.'
        condition = 'Эти значения действуют только при закрытом стадионе.'
        quote = '5 км бег — ≤ 17:00\n10 км бег — ≤ 38:00'
        sources = [{'chunk_id': 'limits', 'text': quote, 'metadata': {'source': 'Нормативы.md'}}]
        initial = VerificationClaim(text=fact, status='SUPPORTED', basis='EXPLICIT',
                                    evidence_quote=quote, source_chunk_ids=['limits'])
        token = current_contract.set(make_contract(question, 'workspace'))
        self.addCleanup(current_contract.reset, token)

        for neighbour, newly_supported in ((qualifier, True), (qualifier, False), (condition, True)):
            draft = f'{fact} {neighbour}'
            check = VerificationResult(status='PARTIALLY_SUPPORTED', checked_answer=draft, claims=[
                initial, VerificationClaim(text=neighbour, status='UNSUPPORTED')])
            data = {'strategy': 'WORKSPACE_QA', 'final': draft, 'results': sources, 'verification': check}
            recheck = Mock(return_value=([initial] if newly_supported else [], {'passes': 1}))
            with self.subTest(neighbour=neighbour, newly_supported=newly_supported), patch('settings.VERIFIER_ENABLED', True):
                result = publish_workspace_answer(data, question, recheck=recheck)
                if neighbour == qualifier:
                    recheck.assert_called_once_with(question, [fact], sources)
                else:
                    recheck.assert_not_called()
                self.assertEqual(result['final'] == fact, neighbour == qualifier and newly_supported)
                self.assertEqual(result['verification'].checked_answer, result['final'])

    def test_exact_name_projection_does_not_require_a_brevity_request(self):
        from answer_contract import current_contract, make_contract
        from answer_publication import publish_workspace_answer

        question = 'Кто такой Нарвик?'
        fact = 'Нарвик — смотритель северного архива.'
        unrelated = 'Он связан с кодом LARK-35.'
        answer = f'{fact} {unrelated}'
        sources = [{'chunk_id': 'archive', 'text': fact, 'metadata': {'source': 'Архив.md'}}]
        admitted = VerificationClaim(text=fact, status='SUPPORTED', basis='EXPLICIT',
                                     evidence_quote=fact, source_chunk_ids=['archive'])
        verification = VerificationResult(status='PARTIALLY_SUPPORTED', checked_answer=answer, review_mode='STRICT',
            claims=[admitted, VerificationClaim(text=unrelated, status='UNSUPPORTED')])
        token = current_contract.set(make_contract(question, 'workspace'))
        self.addCleanup(current_contract.reset, token)
        recheck = Mock(return_value=([admitted], {'passes': 1}))
        with patch('settings.VERIFIER_ENABLED', True):
            result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': answer,
                'results': sources, 'verification': verification}, question, recheck=recheck)
        recheck.assert_called_once_with(question, [fact], sources)
        self.assertEqual(result['final'], fact)
        self.assertEqual(result['verification'].review_mode, 'STRICT')

    def test_analysis_continues_after_a_file_choice(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        for folder in ('A', 'B'):
            (env.root / folder).mkdir()
            (env.root / folder / 'facts.md').write_text(f'Код смены {folder} — ALPHA.', encoding='utf-8')
        question = 'Проанализируй файл facts.md!'
        fact = 'Код смены B — ALPHA.'
        provider = Mock(count_prompt=None, generate=Mock(return_value=SimpleNamespace(text=fact, metrics=None)))

        def review(asked, answer, sources, *args, **kwargs):
            self.assertEqual(asked, question)
            self.assertEqual([source['metadata']['source'] for source in sources], ['B/facts.md'])
            return answer, VerificationResult(status='SUPPORTED', checked_answer=answer, claims=[
                VerificationClaim(text=fact, status='SUPPORTED', source_chunk_ids=[sources[0]['chunk_id']],
                                  evidence_quote=fact)])

        async def run():
            first = await env.ask(question)
            self.assertEqual(first.strategy, 'WORKSPACE_FILE_CHOICES')
            provider.generate.assert_not_called()
            return await env.ask('B/facts.md', first.session_id)

        with patch('settings.VERIFIER_ENABLED', True), patch('settings.ANSWER_REVIEW_MODE', 'contextual'), \
             patch('model_runtime.get_llm_provider', return_value=provider), \
             patch('answer_review.review_answer', side_effect=review) as check:
            response = asyncio.run(run())
        check.assert_called_once()
        self.assertEqual(response.strategy, 'WORKSPACE_QA')
        self.assertEqual(response.answer, fact)

    def test_local_graph_live_answers_are_checked_before_publication(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        doc = Document(page_content='Хранитель ведёт каталог.', metadata={'source': 'Архив.md'})
        unverified = 'Хранитель — банкир.'
        source = {'document_id': env.workspace.id, 'chunk_id': 'graph:archive', 'text': doc.page_content,
                  'metadata': doc.metadata, 'score': 1.0, 'found_by': ['semantic_graph']}
        chain = Mock()
        chain.invoke.return_value = {'answer': unverified, 'context': [doc]}
        verify = Mock(return_value=(unverified, VerificationResult(status='UNSUPPORTED', checked_answer=unverified,
            claims=[VerificationClaim(text=unverified, status='UNSUPPORTED')])))
        knowledge = KnowledgeSkill(KnowledgeServices(route=Mock(), history=lambda _: [], general_chat=Mock(),
            multi_chain=Mock(), rag_chain=Mock(return_value=chain), document_result=lambda _: source, verify=verify))
        core = support.AssistantCore(env.assistant, knowledge, env.core.save_history, workspace_skill=env.skill)
        workbench = Mock()
        workbench.selection.return_value = {'sources': [source]}
        with patch('settings.VERIFIER_ENABLED', True), patch('graph_workbench.graph_workbench', return_value=workbench):
            response, _ = asyncio.run(core.process_input(QueryInput(question='Кто хранитель архива?', live_mode=True,
                workspace_id=env.workspace.id, graph_selection={'workspace_id': env.workspace.id, 'relation_ids': [1]})))
        verify.assert_called_once()
        self.assertEqual(response.strategy, 'GRAPH_QUERY')
        self.assertEqual(response.draft, unverified)
        self.assertNotIn(unverified, response.answer)
        self.assertEqual(response.verification.status, 'UNSUPPORTED')

    def test_workspace_graph_candidate_does_not_hide_unindexed_update(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        old = 'Склад NF-89 применяет код FROST-63.'
        new = 'Склад NF-89 применяет код WIND-82. Прежний код отозван.'
        (env.root / 'Первичная инструкция.md').write_text(old, encoding='utf-8')
        env.filesystem.sync_index(env.workspace.id)
        (env.root / 'Обновлённая инструкция.md').write_text(new, encoding='utf-8')
        index = SimpleNamespace(graph_context=Mock(return_value=[{'path':'Первичная инструкция.md',
            'content':old, 'graph_fast_path':True, 'graph_path':['old']}]), search=Mock(return_value=[]))
        env.skill.vector_indexer = index

        rows = env.skill.relevant_context('Какой код применяет склад NF-89?', env.workspace.id, max_characters=1200)

        self.assertIn('Обновлённая инструкция.md', {row['path'] for row in rows})
        self.assertIn(new, {row['content'] for row in rows})
        self.assertTrue(any('semantic_graph' in row['found_by'] for row in rows))
        index.search.assert_called_once()

    def test_workspace_empty_result_reports_an_exhausted_cold_search(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        folder = env.root / 'Сценарий'
        folder.mkdir()
        for path, body in (('01.txt','background'), ('02.txt','background'), ('03.txt','Код кварцеключа — PULSE.')):
            (folder/path).write_text(body, encoding='utf-8')
        original_search = env.filesystem.searchable_files
        def limited_search(*args, **kwargs):
            return original_search(*args, max_files=2, **kwargs)

        with patch.object(env.filesystem, 'searchable_files', side_effect=limited_search):
            result, _ = asyncio.run(env.core.process_input(QueryInput(question='По файлам какой код кварцеключа?',
                workspace_id=env.workspace.id, source_scope={'kind':'directory','directory':folder.name})))

        self.assertEqual(result.strategy, 'WORKSPACE_QA')
        self.assertEqual(result.plan_status, 'PARTIAL')
        self.assertEqual(result.verification.status, 'SCOPE_LIMITED')
        self.assertIn('2 из 3', result.answer)
        self.assertEqual(result.verification.review_details['retrieval_coverage']['omitted'], 1)

    def test_workspace_empty_result_distinguishes_embedding_failure_from_scan_limit(self):
        env = support.UserEnvironment()
        self.addCleanup(env.close)
        folder = env.root / 'Сценарий'
        folder.mkdir()
        (folder / 'notes.txt').write_text('background', encoding='utf-8')
        env.skill.vector_indexer = SimpleNamespace(search=Mock(side_effect=RuntimeError('offline embeddings')))

        result, _ = asyncio.run(env.core.process_input(QueryInput(question='По файлам какой код кварцеключа?',
            workspace_id=env.workspace.id, source_scope={'kind': 'directory', 'directory': folder.name})))

        self.assertEqual(result.plan_status, 'PARTIAL')
        self.assertIn('Смысловой поиск был недоступен.', result.answer)
        self.assertNotIn('Поиск охватил часть доступных материалов.', result.answer)
        coverage = result.verification.review_details['retrieval_coverage']
        self.assertEqual(coverage['inspected'], coverage['available'])
        self.assertTrue(coverage['semantic_unavailable'])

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
