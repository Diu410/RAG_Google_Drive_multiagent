"""Evaluate workspace retrieval and publication using an isolated corpus snapshot."""

import argparse
import asyncio
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
from unittest.mock import patch

from workspace_rag_cases import DOCUMENTS, PAIRS, QUESTIONS, RETRIEVAL_ONLY
from workspace_rag_diagnostics import ask_stream, describe_answer, sha256_file, source_snapshot

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def no_competing_servers():
    import psutil
    running = [process.pid for process in psutil.process_iter(['name'])
               if (process.info['name'] or '').casefold() in {'llama-server', 'llama-server.exe'}]
    if running:
        raise RuntimeError(f'Another llama-server is active (PIDs {running}). Close the application before evaluating.')


def evidence_found(rows, expected):
    return {f'{path} | {literal}': any(row['path'] == path and literal.casefold() in row['content'].casefold()
                                       for row in rows)
            for path, literals in expected.items() for literal in literals}


def hits(patterns, text):
    return [pattern for pattern in patterns if re.search(pattern, text, re.I)]


def latency(rows):
    secs = sorted(row['seconds'] for row in rows)
    return {'samples': len(secs), 'p50_seconds': secs[math.ceil(0.50 * len(secs)) - 1] if secs else None,
            'p95_seconds': secs[math.ceil(0.95 * len(secs)) - 1] if secs else None}


def load_suite(args):
    if args.rubric:
        rubric = json.loads(args.rubric.read_text(encoding='utf-8-sig'))
        return ({path: None for path in rubric['files']}, rubric['questions'],
                rubric.get('retrieval_only', []), rubric.get('pairs', []))
    if args.suite == 'holdout':
        from workspace_rag_holdout import DOCUMENTS as holdout_documents, QUESTIONS as holdout_questions
        from workspace_rag_holdout import PAIRS as holdout_pairs
        return holdout_documents, holdout_questions, (), holdout_pairs
    return DOCUMENTS, QUESTIONS, RETRIEVAL_ONLY, PAIRS


def snapshot_source(root, relative):
    from file_policy import has_credential_content, is_secret_file
    from workspace_source_scope import source_path

    source_path(relative)
    parts = relative.split('/')
    original = root
    for part in parts:
        if part.startswith('.'):
            raise ValueError(f'Hidden component in benchmark source: {relative}')
        original /= part
        if original.is_symlink() or original.is_junction():
            raise ValueError(f'Linked benchmark source: {relative}')
    if (not original.resolve(strict=True).is_relative_to(root) or not original.is_file()
            or is_secret_file(original) or has_credential_content(original)):
        raise ValueError(f'Unsupported benchmark source: {relative}')
    return original


def checked_evidence(case, excerpts):
    matched = evidence_found(excerpts, case['evidence'])
    return matched, all(matched.values()) if case.get('answerable', True) else None


def validate_questions(documents, questions):
    ids = set()
    for case in questions:
        if case['id'] in ids:
            raise ValueError(f'Duplicate benchmark question: {case["id"]}')
        ids.add(case['id'])
        evidence = case['evidence']
        if (case.get('answerable', True) and not evidence) or any(
                path not in documents or not quotes or not all(quote.strip() for quote in quotes)
                for path, quotes in evidence.items()):
            raise ValueError(f'Invalid benchmark evidence for question: {case["id"]}')
        parts = case.get('requirements', ())
        if len({part['id'] for part in parts}) != len(parts):
            raise ValueError(f'Duplicate requirement ID: {case["id"]}')
        patterns = [*case.get('required', ()), *case.get('forbidden', ())]
        for part in parts:
            patterns.append(part['answer'])
            if part.get('auditor_predicate'):
                patterns.append(part['auditor_predicate'])
            if any(path not in documents or not quotes or not all(quote.strip() for quote in quotes)
                   for path, quotes in part.get('evidence', {}).items()):
                raise ValueError(f'Invalid requirement evidence: {case["id"]}/{part["id"]}')
        for pattern in patterns:
            try:
                re.compile(pattern, re.I | re.S)
            except re.error as exc:
                raise ValueError(f'Invalid benchmark pattern for {case["id"]}: {exc}') from exc


async def evaluate(args):
    no_competing_servers()
    sys.path.insert(0, str(ROOT / 'api'))
    documents, questions, retrieval_only, pairs = load_suite(args)
    validate_questions(documents, (*questions, *retrieval_only))
    if args.case:
        selected = set(args.case)
        available = {case['id'] for case in (*questions, *retrieval_only)}
        if not selected <= available:
            raise ValueError(f'Unknown benchmark cases: {sorted(selected - available)}')
        questions = [case for case in questions if case['id'] in selected]
        retrieval_only = [case for case in retrieval_only if case['id'] in selected]
        pairs = ()
    if args.corpus and args.out.is_relative_to(args.corpus):
        raise ValueError('Benchmark output must be outside the original corpus')
    args.out.mkdir(parents=True, exist_ok=False)
    corpus = args.out / 'workspace'
    corpus.mkdir()
    originals = {}
    for path, body in documents.items():
        if args.corpus:
            originals[path] = snapshot_source(args.corpus, path)
        target = corpus / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path in originals:
            target.write_bytes(originals[path].read_bytes())
        else:
            target.write_text(body, encoding='utf-8', newline='\n')
    digests = {path: hashlib.sha256((corpus / path).read_bytes()).hexdigest() for path in documents}
    write_json(args.out / 'rubric.json', {'sources_sha256': digests, 'questions': questions,
                                         'retrieval_only': retrieval_only, 'pairs': pairs})
    chat_port, embedding_port = free_port(), free_port()
    while embedding_port == chat_port:
        embedding_port = free_port()
    os.environ.update(KONTUR_DATA_DIR=str(args.out), RAG_DB_PATH=str(args.out / 'rag.db'),
                      CHROMA_PATH=str(args.out / 'chroma'), LLAMA_MODEL_PATH=str(args.chat_model),
                      EMBEDDING_MODEL_PATH=str(args.embedding_model), LLAMA_AUTOSTART='true',
                      LLAMA_SERVER_URL=f'http://127.0.0.1:{chat_port}',
                      EMBEDDING_SERVER_URL=f'http://127.0.0.1:{embedding_port}', EMBEDDING_GPU_LAYERS='0',
                      ANSWER_REVIEW_MODE='contextual', VERIFIER_ENABLED='true', VERIFIER_NATIVE_ENABLED='false',
                      VERIFIER_SHADOW_ENABLED='false', WORKSPACE_TEXT_INDEX_ENABLED='true', ANONYMIZED_TELEMETRY='False')
    import main
    import settings
    from answer_publication import publish_workspace_answer
    from answer_review import review_answer
    from chroma_utils import vectorstore, workspace_vectorstore
    from embedding_provider import get_embedding_provider
    from model_runtime import get_llm_provider
    from model_profiles import get_profile
    from prompt_budget import select_source_blocks
    from pydantic_models import QueryInput
    from workspace_source_scope import WorkspaceSourceScope

    provider, embedding = get_llm_provider(), get_embedding_provider()
    workspace = main.workspace_repository.select(str(corpus))
    skill = main.assistant_core.workspace_skill
    retrieval, answers, reviews = [], [], []
    baseline = patch('evidence_recovery.recover_literal_evidence', return_value=None) if args.baseline else None
    indexed_documents = None
    deployment = get_profile(args.profile)
    write_json(args.out / 'configuration.json', {
        'worktree': source_snapshot(ROOT), 'chat_weights_sha256': sha256_file(deployment.model_path)
        if args.phase != 'retrieval' else None,
        'embedding_weights_sha256': sha256_file(args.embedding_model) if args.phase != 'review' else None,
        'profile': args.profile, 'context_tokens': deployment.context_size, 'max_output_tokens': deployment.max_tokens,
        'request_seconds': deployment.request_seconds, 'retrieval_comparison_max_characters': 3600,
        'answer_review_mode': settings.ANSWER_REVIEW_MODE, 'repeats': args.repeats,
        'phase': args.phase, 'answer_retrieval': args.answer_retrieval,
        'answer_transport': 'assistant/stream',
    })

    def scope_for(case):
        value = case.get('scope', {'kind': 'workspace'})
        return WorkspaceSourceScope.model_validate(value) if value is not None else None

    def retrieve(mode, semantic, graph):
        with patch.object(settings, 'GRAPH_RETRIEVAL_ENABLED', graph):
            for case in (*questions, *retrieval_only):
                scope = scope_for(case)
                started = time.perf_counter()
                trace = {'candidate_trace': {}}
                rows = skill.relevant_context(case['question'], workspace.id, semantic=semantic, max_characters=3600,
                                              source_scope=scope, retrieval_info=trace)
                matched, full_evidence = checked_evidence(case, rows)
                retrieval.append({'mode': mode, 'case': case['id'], 'seconds': time.perf_counter() - started,
                                  'evidence': matched, 'full_evidence': full_evidence,
                                  'out_of_scope': sorted({row['path'] for row in rows if scope and not scope.contains(row['path'])}),
                                  'paths': list(dict.fromkeys(row['path'] for row in rows)),
                                  'trace': trace,
                                  'selected': [{'path': row['path'], 'range': row['source_range'],
                                                'found_by': row['found_by']} for row in rows],
                                  'characters': sum(len(row['content']) for row in rows)})

    try:
        if baseline:
            baseline.start()
        if args.phase in {'retrieval', 'both'}:
            with patch.object(main.filesystem_provider, 'text_index', None):
                retrieve('cold_lexical', False, False)
        if args.phase != 'review':
            await asyncio.to_thread(embedding.manager.ensure_ready)
            indexed = await asyncio.to_thread(main.workspace_vector_index.sync, workspace.id, extract_relations=False)
            if indexed.failed or indexed.indexed != len(documents):
                raise RuntimeError(f'Benchmark corpus was not fully indexed: {indexed}')
            indexed_documents = indexed.indexed
        if args.phase in {'retrieval', 'both'}:
            retrieve('indexed_lexical', False, False)
            retrieve('hybrid', True, False)
            retrieve('hybrid_graph', True, True)
            write_json(args.out / 'retrieval.json', retrieval)
            print('Retrieval comparison written', flush=True)
        if args.phase != 'retrieval':
            await asyncio.to_thread(provider.manager.ensure_ready)
            await asyncio.to_thread(provider.generate, [{'role': 'user', 'content': 'OK'}],
                                    profile=args.profile, max_tokens=8, thinking=False)
            for repeat in range(1, args.repeats + 1):
                for case in questions if args.phase != 'review' else ():
                    scope = scope_for(case)
                    modes = ('normal', 'without_recovery') if case.get('compare_recovery') and not args.baseline else ('normal',)
                    for mode in modes:
                        recovery = (patch('evidence_recovery.recover_literal_evidence', return_value=None)
                                    if mode == 'without_recovery' else nullcontext())
                        lexical = (patch.object(skill, 'vector_indexer', None)
                                   if args.answer_retrieval == 'indexed-lexical' else nullcontext())
                        writer_blocks = None

                        def capture_writer(blocks, *selection_args):
                            nonlocal writer_blocks
                            selection = select_source_blocks(blocks, *selection_args)
                            writer_blocks = blocks[:selection.selected_count]
                            return selection

                        started = time.perf_counter()
                        with recovery, lexical, patch('prompt_budget.select_source_blocks', side_effect=capture_writer):
                            result = await ask_stream(main.app, QueryInput(question=case['question'],
                                workspace_id=workspace.id, source_scope=scope, model=args.profile, use_multi_agent=True))
                        excerpts = [{'path': row.metadata['source'], 'content': row.text} for row in result.results]
                        matched, full_evidence = checked_evidence(case, excerpts)
                        response = result.model_dump(mode='json')
                        answers.append({'id': case['id'], 'repeat': repeat, 'mode': mode,
                                        'answerable': case.get('answerable', True), 'seconds': time.perf_counter() - started,
                                        'evidence': matched, 'full_evidence': full_evidence,
                                        'out_of_scope': sorted({row['path'] for row in excerpts if scope and not scope.contains(row['path'])}),
                                        'required_hits': hits(case['required'], result.answer),
                                        'required_total': len(case['required']),
                                        'forbidden_hits': hits(case['forbidden'], result.answer),
                                        'diagnostics': describe_answer(case, response, excerpts, writer_blocks),
                                        'response': response})
                        write_json(args.out / 'answers.json', answers)
                        print(result.strategy, case['id'], mode, result.verification.status if result.verification else None, flush=True)
                for case in pairs:
                    pair_documents = case['sources'] if 'sources' in case else {case['id'] + '.md': case['source']}
                    sources = [{'chunk_id': f'pair:{case["id"]}:{index}', 'text': text, 'metadata': {'source': path}}
                               for index, (path, text) in enumerate(pair_documents.items())]
                    for valid in (True, False):
                        draft = case['valid' if valid else 'invalid']
                        started = time.perf_counter()
                        reviewed, check = await asyncio.to_thread(review_answer, case['question'], draft, sources,
                                                                 'WORKSPACE_QA', args.profile, client=provider)
                        result = publish_workspace_answer({'strategy': 'WORKSPACE_QA', 'final': reviewed,
                            'draft': draft, 'verification': check, 'results': sources}, case['question'])
                        original_supported = any(claim.text == draft and claim.status == 'SUPPORTED' for claim in check.claims)
                        expected_statuses = case.get('valid_statuses', ('SUPPORTED',))
                        required = case.get('valid_required', ())
                        published = result['verification'].status in expected_statuses and len(hits(required, result['final'])) == len(required)
                        unavailable = result['verification'].status == 'UNAVAILABLE'
                        reviews.append({'id': case['id'], 'repeat': repeat, 'valid': valid, 'draft': draft,
                                        'seconds': time.perf_counter() - started,
                                        'review_status': check.status, 'false_support': not valid and original_supported,
                                        'valid_refused': valid and not unavailable and not published,
                                        'false_publication': not valid and bool(hits([case['forbidden']], result['final'])),
                                        'final': result['final'], 'review': check.model_dump(mode='json'),
                                        'publication': result['verification'].model_dump(mode='json')})
                        write_json(args.out / 'paired_review.json', reviews)
                        print('Paired review', case['id'], valid, check.status, flush=True)
            if args.stream_smoke:
                from workspace_rag_stream_smoke import verify_workspace_chat
                smoke = await verify_workspace_chat(main, args.out, args.profile)
                write_json(args.out / 'stream_smoke.json', smoke)
    finally:
        if baseline:
            baseline.stop()
        try:
            provider.close()
        finally:
            provider.manager.stop()
            embedding.manager.stop()
            for system in {store._client._system for store in (vectorstore, workspace_vectorstore) if store is not None}:
                system.stop()
        intact = all(hashlib.sha256((corpus / path).read_bytes()).hexdigest() == digest for path, digest in digests.items())
        originals_intact = (all(hashlib.sha256(path.read_bytes()).hexdigest() == digests[name]
                                for name, path in originals.items()) if originals else None)
        coverage = {}
        for mode in dict.fromkeys(row['mode'] for row in retrieval):
            rows = [row for row in retrieval if row['mode'] == mode]
            coverage[mode] = {'full_evidence': sum(row['full_evidence'] is True for row in rows),
                              'answerable': sum(row['full_evidence'] is not None for row in rows),
                              'scope_violations': sum(bool(row['out_of_scope']) for row in rows), **latency(rows)}
        normal = [row for row in answers if row['mode'] == 'normal']
        comparisons = [row for row in answers if row['mode'] == 'without_recovery']
        stages = sorted({stage for row in normal for stage in row['diagnostics']['stage_seconds']})
        stage_latency = {stage: latency([{'seconds': row['diagnostics']['stage_seconds'][stage]}
                                          for row in normal if stage in row['diagnostics']['stage_seconds']])
                         for stage in stages}
        summary = {'corpus_unchanged': intact, 'original_sources_unchanged': originals_intact,
                   'documents': len(documents), 'indexed_documents': indexed_documents,
                   'phase': args.phase, 'profile': args.profile,
                   'answer_retrieval': args.answer_retrieval,
                   'literal_recovery': not args.baseline,
                   'chat_model': args.chat_model.name,
                   'embedding_model': args.embedding_model.name, 'retrieval': coverage,
                   'answers': {**latency(normal), 'full_evidence': sum(row['full_evidence'] is True for row in normal),
                               'stages': stage_latency,
                               'answerable': sum(row['answerable'] for row in normal),
                               'all_required_markers': sum(len(row['required_hits']) == row['required_total'] for row in normal),
                               'all_diagnosed_parts_published': sum(all(part['stages']['published'] for part in
                                   row['diagnostics']['requirements']) for row in normal),
                               'review_unavailable': sum(row['diagnostics']['review_status'] == 'UNAVAILABLE' for row in normal),
                               'scope_violations': sum(bool(row['out_of_scope']) for row in normal),
                               'forbidden_publication_markers': sum(bool(row['forbidden_hits']) for row in normal)},
                   'without_recovery': {**latency(comparisons),
                                       'all_required_markers': sum(len(row['required_hits']) == row['required_total'] for row in comparisons),
                                       'forbidden_publication_markers': sum(bool(row['forbidden_hits']) for row in comparisons)},
                   'paired_review': {**latency(reviews),
                                     **{key: sum(row[key] for row in reviews) for key in ('false_support', 'valid_refused', 'false_publication')},
                                     'unavailable': sum(row['review_status'] == 'UNAVAILABLE' for row in reviews)}}
        write_json(args.out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        if not intact or originals_intact is False:
            raise RuntimeError('Source documents changed while evaluating')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=lambda path: Path(path).resolve(), required=True, help='New isolated output directory')
    parser.add_argument('--chat-model', type=lambda path: Path(path).resolve(), default=ROOT / 'api/models/chat.gguf')
    parser.add_argument('--embedding-model', type=lambda path: Path(path).resolve(), default=ROOT / 'api/models/nomic-embed-text.gguf')
    parser.add_argument('--phase', choices=('retrieval', 'model', 'review', 'both'), default='both')
    parser.add_argument('--suite', choices=('demo', 'holdout'), default='demo')
    parser.add_argument('--corpus', type=lambda path: Path(path).resolve(strict=True), help='Original corpus directory, read only')
    parser.add_argument('--rubric', type=lambda path: Path(path).resolve(strict=True), help='JSON listing files and annotated questions')
    parser.add_argument('--case', action='append', help='Restrict retrieval and answer runs to this question ID')
    parser.add_argument('--answer-retrieval', choices=('default', 'indexed-lexical'), default='default',
                        help='Change the retrieval used by the end-to-end answer run')
    parser.add_argument('--profile', choices=('FAST', 'BALANCED', 'REASONING'), default='FAST')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--stream-smoke', action='store_true', help='Check routing, revision and history over the assistant stream')
    parser.add_argument('--baseline', action='store_true', help='Disable literal recovery for a controlled comparison')
    options = parser.parse_args()
    if bool(options.corpus) != bool(options.rubric) or (options.corpus and options.suite != 'demo'):
        parser.error('--corpus and --rubric must be used together without --suite holdout')
    if options.repeats < 1:
        parser.error('--repeats must be at least one')
    if ((options.phase != 'review' and not options.embedding_model.is_file())
            or (options.phase != 'retrieval' and not options.chat_model.is_file())):
        parser.error('Required local GGUF weights are missing')
    asyncio.run(evaluate(options))
