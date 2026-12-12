"""Per-requirement diagnostics for the isolated workspace benchmark."""

from datetime import datetime
import hashlib
from pathlib import Path
import re
import subprocess


def sha256_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_snapshot(root):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=root)

    try:
        head = git('rev-parse', 'HEAD').decode().strip()
        paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard',
                    '--', 'api', 'checks', 'frontend/src', 'frontend/src-tauri/src')
    except (OSError, subprocess.CalledProcessError):
        return None
    files = sorted({Path(name.decode('utf-8')).as_posix() for name in paths.split(b'\0') if name})
    hashes = {name: sha256_file(root / name) if (root / name).is_file() else None for name in files}
    return {'head': head, 'files_sha256': hashes}


def writer_evidence(blocks, paths):
    if blocks is None:
        return None
    labels = '|'.join(re.escape(path) for path in sorted(set(paths), key=lambda path: (-len(path), path)))
    if not labels:
        return []
    heading = re.compile(rf'^Файл ({labels})(?: \(выбранные фрагменты\))?:\r?\n', re.M)
    excerpts = []
    for block in blocks:
        matches = list(heading.finditer(block))
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(block)
            excerpts.append({'path': match[1], 'content': block[match.end():end]})
    return excerpts


def _found(rows, evidence):
    if rows is None or not evidence:
        return None
    return all(any(row['path'] == path and quote.casefold() in row['content'].casefold()
                   for row in rows) for path, quotes in evidence.items() for quote in quotes)


def _matches(pattern, text):
    return bool(re.search(pattern, text or '', re.I | re.S)) if pattern else None


def describe_answer(case, response, excerpts, writer_blocks):
    verification = response.get('verification') or {}
    details = verification.get('review_details') or {}
    review = details.get('draft_verification', verification)
    positive = [claim for claim in review.get('claims', ())
                if claim['status'] == 'SUPPORTED' and claim.get('relevant_to_question', True)]
    audits = details.get('evidence_audits', ())
    writer_action = next((action for action in response.get('actions', ())
                          if action['action_type'] == 'GENERATE_RESPONSE'), {})
    writer_output = writer_action.get('output', {})
    draft = (writer_output.get('data', writer_output).get('draft') or response.get('draft')
             or review.get('checked_answer') or response['answer'])
    writer = writer_evidence(writer_blocks, (row['path'] for row in excerpts))
    requirements = case.get('requirements') or [
        {'id': f'criterion-{number}', 'answer': pattern} for number, pattern in enumerate(case['required'], 1)]
    parts = []
    for spec in requirements:
        pattern, expected = spec['answer'], spec.get('evidence')
        matching = [claim for claim in positive if _matches(pattern, claim['text'])]
        audit_pattern = spec.get('auditor_predicate')
        proof_covered = None
        if audit_pattern and audits:
            proof_covered = any(item['supported'] and _matches(pattern, item['text']) and
                _matches(audit_pattern, item['comparison'].get('source_predicate')) for item in audits)
        stages = {'retrieved': _found(excerpts, expected), 'given_to_writer': _found(writer, expected),
                  'draft': _matches(pattern, draft), 'review_supported': bool(matching) if review else None,
                  'auditor_span_covers_fact': proof_covered, 'published': _matches(pattern, response['answer'])}
        first_missing = next((name for name, value in stages.items() if value is False), None)
        parts.append({'id': spec['id'], 'stages': stages, 'first_missing': first_missing})

    stage_seconds = {}
    for action in response.get('actions', ()):
        if action.get('started_at') and action.get('completed_at'):
            elapsed = datetime.fromisoformat(action['completed_at']) - datetime.fromisoformat(action['started_at'])
            name = action['action_type']
            stage_seconds[name] = stage_seconds.get(name, 0) + elapsed.total_seconds()
    return {'requirements': parts, 'route': response['strategy'], 'review_status': verification.get('status'),
            'reviewed_source_count': details.get('reviewed_source_count'),
            'compact_packets': details.get('compact_packets', 0), 'context_overflow': details.get('context_overflow'),
            'publication_filtered': bool(details.get('publication_filtered')),
            'publication_rejections': details.get('publication_rejections'),
            'stage_seconds': stage_seconds,
            'sources': [{'path': item['metadata']['source'], 'found_by': item['found_by'],
                         'range': item['metadata'].get('source_range'),
                         'prompt_coverage': item['metadata'].get('prompt_coverage')}
                        for item in response['results'] if 'source' in item['metadata']]}


def stream_client(app):
    import httpx
    from local_access import API_TOKEN

    transport = httpx.ASGITransport(app=app, client=('127.0.0.1', 12345))
    headers = {'Origin': 'http://127.0.0.1:5173', 'X-Fortuna-Token': API_TOKEN}
    return httpx.AsyncClient(transport=transport, base_url='http://127.0.0.1', headers=headers)


async def ask_stream(app, query):
    import json
    from pydantic_models import QueryResponse

    async with stream_client(app) as client:
        response = await client.post('/assistant/stream', json=query.model_dump(mode='json', exclude_none=True))
        response.raise_for_status()
    events = [json.loads(line) for line in response.text.split('\n') if line.strip()]
    final = [event['response'] for event in events if event['type'] == 'result']
    errors = [event for event in events if event['type'] == 'error']
    if errors or len(final) != 1:
        raise RuntimeError(f'Invalid assistant stream result: {len(final)} results, {len(errors)} errors')
    tokens = []
    for event in events:
        if event['type'] == 'reset':
            tokens.clear()
        elif event['type'] == 'token':
            tokens.append(event['text'])
    if ''.join(tokens) != final[0]['answer']:
        raise RuntimeError('Assistant stream emitted a text different from its final answer')
    return QueryResponse.model_validate(final[0])
