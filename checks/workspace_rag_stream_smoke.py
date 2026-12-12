"""Exercise the normal stream, history and revision endpoints with local weights."""

import asyncio
from unittest.mock import patch
from uuid import uuid4

from pydantic_models import QueryInput
from workspace_rag_diagnostics import ask_stream, stream_client


async def verify_workspace_chat(main, run, profile):
    from workspace_router import WorkspaceRouteDecision

    root = run / 'stream-smoke'
    root.mkdir()
    title = 'Архив ключей.md'
    original = 'Нарвик — смотритель северного архива. Код северного архива LARK-35.\n'
    file = root / title
    file.write_text(original, encoding='utf-8')
    workspace = main.workspace_repository.select(str(root))
    chat_id = str(uuid4())

    async def turn(question, **extra):
        return await ask_stream(main.app, QueryInput(question=question, workspace_id=workspace.id,
          model=profile, use_multi_agent=True, **extra))

    direct = await turn('Кто такой Нарвик?', chat_id=chat_id)
    if direct.strategy != 'WORKSPACE_QA' or 'смотрител' not in direct.answer.casefold():
        raise AssertionError(f'Exact local name did not produce the expected grounded answer: {direct.strategy}')
    named = await turn('Что в заметке «Архив ключей» сказано о коде северного архива? Кратко.',
                       chat_id=chat_id, session_id=direct.session_id, chat_version=direct.chat_version,
                       source_scope={'kind': 'files', 'files': [title]})
    if 'LARK-35' not in named.answer or not named.results:
        raise AssertionError('The normal stream lost the answer about the quoted file')

    metadata = named.results[0].metadata
    start, end = metadata['source_range']
    address = f'/workspaces/{workspace.id}/source'
    params = {'path': title, 'revision': metadata['revision'], 'start': start, 'end': end}
    async with stream_client(main.app) as client:
        current = await client.get(address, params=params)
        file.write_text(original.replace('LARK-35', 'LARK-62'), encoding='utf-8')
        previous = await client.get(address, params=params)
        history = await client.get(f'/chats/{chat_id}')
        history.raise_for_status()
    if (current.status_code, previous.status_code) != (200, 409):
        raise AssertionError('Revision-bound source did not switch from 200 to 409')
    if history.json()['messages'][-1]['content'] != named.answer:
        raise AssertionError('The final streamed answer was not preserved in chat history')

    question = 'Кто такой Тевран?'
    # Establish the reported precondition independently of the current router's
    # choice on an unknown name. The follow-up below uses the real router.
    with patch.object(main.assistant_core.workspace_skill.router, 'route', return_value=WorkspaceRouteDecision(
            route='GENERAL_CHAT', confidence=0.9, reason='stream smoke precondition')):
        first = await turn(question)
    (root / 'Смотритель маяка.md').write_text('Тевран — смотритель маяка.\n', encoding='utf-8')
    replay_key = str(uuid4())
    reply = 'Посмотри в директории'
    followed = await turn(reply, session_id=first.session_id, request_id=replay_key)
    repeated = await turn(reply, session_id=first.session_id, request_id=replay_key)
    if (first.strategy != 'GENERAL_CHAT' or followed.strategy != 'WORKSPACE_QA'
            or (followed.answer_contract or {}).get('resolved_question') != question
            or 'маяк' not in followed.answer.casefold()):
        raise AssertionError(f'The follow-up did not resume the previous topic: {first.strategy}, {followed.strategy}')
    if repeated.answer != followed.answer or repeated.task_id != followed.task_id:
        raise AssertionError('Replaying the same request generated a different answer')
    async with stream_client(main.app) as client:
        query = QueryInput(question='Объясни подробно, что известно о подготовке северного архива.',
                           workspace_id=workspace.id, session_id=direct.session_id, model=profile)
        streaming = asyncio.create_task(client.post('/assistant/stream', json=query.model_dump(mode='json', exclude_none=True)))
        try:
            for _ in range(60):
                reply = await client.get('/assistant/tasks')
                reply.raise_for_status()
                if tasks := reply.json():
                    task_id = tasks[0]['id']
                    stopped = await client.post(f'/assistant/tasks/{task_id}/cancel')
                    stopped.raise_for_status()
                    if not stopped.json()['cancelled']:
                        raise AssertionError('The normal stream task finished before cancellation')
                    break
                if streaming.done():
                    raise AssertionError('The normal stream task was never visible for cancellation')
                await asyncio.sleep(0.05)
            else:
                raise AssertionError('The normal stream did not expose a task ID for cancellation')
        finally:
            await asyncio.wait_for(asyncio.gather(streaming, return_exceptions=True), timeout=30)
        record = await client.get(f'/assistant/tasks/{task_id}')
        record.raise_for_status()
        if record.json()['task']['status'] != 'CANCELLED':
            raise AssertionError('The normal stream did not persist its cancelled state')
    return {'direct': direct.strategy, 'quoted_file': named.strategy, 'initial_followup': first.strategy,
            'followup': followed.strategy, 'revision_statuses': [current.status_code, previous.status_code],
            'history_restored': True, 'replay_reused': True, 'cancelled': True,
            'initial_route_controlled': True, 'transport': 'ASGI /assistant/stream'}
