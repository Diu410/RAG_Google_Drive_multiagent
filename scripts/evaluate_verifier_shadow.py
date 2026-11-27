"""Explicit prospective local comparison. No training or production database access.

Run models sequentially in separate processes to release RAM. Only saved inputs
enter generation; labels are read in the final scoring phase. Primary comparison
is the real EvidenceAuditor with full-source quote, NOT the whole RAG workflow.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'api'))


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def record(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def small(args, inputs):
    from evidence_verifier_worker import VerdictModel, SYSTEM
    started = time.perf_counter()
    model = VerdictModel(args.model_dir)
    (args.out / f'{args.mode}.load.json').write_text(json.dumps(dict(
        seconds=time.perf_counter()-started, manifest=model.manifest), indent=2), encoding='utf-8')
    # Warmup measured separately, labels never loaded here.
    model.predict(inputs[0]['messages'], base=args.mode == 'base', timeout=30)
    for index, row in enumerate(inputs):
        assert row['messages'][0] == {'role': 'system', 'content': SYSTEM}
        try:
            result = model.predict(row['messages'], base=args.mode == 'base', timeout=30)
        except Exception as exc:
            result = dict(verdict='UNAVAILABLE', error_type=type(exc).__name__)
        record(args.out / f'{args.mode}.predictions.jsonl', dict(id=row['id'], **result))
        if (index + 1) % 10 == 0:
            print(args.mode, index + 1, '/', len(inputs), flush=True)


def primary(args, inputs):
    import socket
    from evidence_audit import EvidenceAuditor
    from llama_provider import LlamaCppProvider
    from llama_process import LlamaServerProcess
    from llm_contract import generation_scope
    from model_profiles import get_profile
    from pydantic_models import VerificationClaim
    from verifier import Verifier
    if os.name == 'nt':
        active = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq llama-server.exe', '/FO', 'CSV', '/NH'],
                                capture_output=True, text=True, check=True)
        if 'llama-server.exe' in active.stdout.lower():
            raise RuntimeError('Existing llama-server: refusing competing GPU benchmark')
    # Bind a free loopback port. Manager stops only its own process.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    profile = get_profile('BALANCED')
    manager = LlamaServerProcess(f'http://127.0.0.1:{port}', profile, autostart=True)
    manager.log_path = args.out / 'primary-llama.log'
    provider = LlamaCppProvider(url=manager.url, manager=manager)
    started = time.perf_counter()
    try:
        manager.ensure_ready()
        (args.out / 'primary.load.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started,
            model_path=str(profile.model_path), model_sha256=digest(profile.model_path),
            profile=profile.name, context_size=profile.context_size), indent=2), encoding='utf-8')
        for index, row in enumerate(inputs):
            payload = json.loads(row['messages'][1]['content'])
            sources = [dict(chunk_id='s' + str(i+1), document_title=s['title'], text=s['text'])
                       for i, s in enumerate(payload['sources'])]
            claim = VerificationClaim(text=payload['claim'], status='SUPPORTED', basis='EXPLICIT',
                source_chunk_ids=[s['chunk_id'] for s in sources],
                evidence_quote=' … '.join(s['text'] for s in sources))
            auditor = EvidenceAuditor(provider, Verifier(provider).bounded_sources)
            start = time.perf_counter()
            try:
                with generation_scope(row['id']) as scope:
                    scope.deadline = time.perf_counter() + 90
                    supported = auditor.supports(claim, sources, 'BALANCED', question=claim.text, think=False)
                    result = dict(supported=bool(supported),
                        assessment=auditor.last_assessment.model_dump(mode='json'),
                        guard_rejection=auditor.guard_rejection, usage=scope.usage.as_dict())
            except Exception as exc:
                result = dict(supported=None, error_type=type(exc).__name__)
            record(args.out / 'primary.predictions.jsonl', dict(id=row['id'],
                elapsed_seconds=time.perf_counter()-start, **result))
            if (index + 1) % 10 == 0:
                print('primary', index + 1, '/', len(inputs), flush=True)
    finally:
        provider.close()
        manager.stop()


def summarize(args):
    # Deliberately import the frozen scorer only after predictions are saved.
    sys.path.insert(0, str(ROOT / 'training/evidence_verifier'))
    from evaluate_verdict_only import score
    labels = read(args.release / 'fresh-holdout.labels.jsonl')
    gold = {r['id']: r['expected']['verdict'] for r in labels}
    reports = {}
    for mode in ('base', 'lora', 'primary'):
        rows = read(args.out / f'{mode}.predictions.jsonl')
        assert len(rows) == len(gold) and {r['id'] for r in rows} == set(gold)
        def positive(r):
            return r['supported'] if mode == 'primary' else (
                r.get('verdict') == 'SUPPORTED' if r.get('verdict') in
                {'SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT'} else None)
        confusion = Counter((gold[r['id']] == 'SUPPORTED', positive(r)) for r in rows)
        times = [r['elapsed_seconds'] for r in rows if 'elapsed_seconds' in r]
        reports[mode] = dict(total=len(rows),
            binary_correct=sum(gold[r['id']] == 'SUPPORTED' if positive(r) else gold[r['id']] != 'SUPPORTED'
                               for r in rows if positive(r) is not None),
            false_confirmations=sum(gold[r['id']] != 'SUPPORTED' and positive(r) is True for r in rows),
            false_rejections=sum(gold[r['id']] == 'SUPPORTED' and positive(r) is False for r in rows),
            unavailable=sum(positive(r) is None for r in rows),
            supported_total=sum(v == 'SUPPORTED' for v in gold.values()),
            non_supported_total=sum(v != 'SUPPORTED' for v in gold.values()),
            median_seconds=statistics.median(times) if times else None,
            total_measured_seconds=sum(times),
            errors=[dict(id=r['id'], gold=gold[r['id']], supported=positive(r)) for r in rows
                    if positive(r) is None or positive(r) != (gold[r['id']] == 'SUPPORTED')])
        if mode != 'primary':
            reports[mode]['three_class'] = score(labels, rows)
    reports['limits'] = ['one run, not robust latency estimate', 'same-author provisional labels',
        '20 correlated source groups, not independent final benchmark',
        'primary is real single-claim EvidenceAuditor with full-source quote, not full contextual review/RAG',
        'CPU 0.6B vs GPU primary: timing is deployment-specific; loading excluded',
        'no claim that agreement proves truth; no runtime publication change']
    (args.out / 'report.json').write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:{n:v for n,v in r.items() if n not in {'errors','three_class'}}
                      for k,r in reports.items() if isinstance(r,dict)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', type=Path, default=ROOT / '.training-output/natural-verdict-mixed-v2')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'api/models/evidence-verifier-492')
    parser.add_argument('--mode', choices=['all','base','lora','primary','score'], default='all')
    args = parser.parse_args()
    inputs_path = args.release / 'fresh-holdout.inputs.jsonl'
    if args.mode == 'all':
        args.out.mkdir(exist_ok=False, parents=True)
        protocol = dict(input_sha256=digest(inputs_path),
            label_sha256=digest(args.release / 'fresh-holdout.labels.jsonl'),
            model_order=['base','lora','primary'], seed=20261101, train=False,
            max_new_tokens=64, temperature=0, cpu_threads=2,
            primary='single real EvidenceAuditor, full selected source as quote',
            script_sha256=digest(Path(__file__)),
            source_sha256={name: digest(ROOT / 'api' / name) for name in
                ('evidence_verifier_worker.py', 'evidence_audit.py', 'llama_provider.py', 'verifier.py')})
        (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
        env = dict(os.environ, VERIFIER_SHADOW_ENABLED='false', CUDA_VISIBLE_DEVICES='',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONIOENCODING='utf-8',
                   TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        for mode in ('base','lora','primary','score'):
            child_env = dict(env)
            if mode == 'primary':
                child_env.pop('CUDA_VISIBLE_DEVICES', None)
            subprocess.run([sys.executable, str(Path(__file__)), '--release', str(args.release),
                '--out', str(args.out), '--model-dir', str(args.model_dir), '--mode', mode],
                env=child_env, check=True)
    elif args.mode == 'score':
        protocol = json.loads((args.out / 'protocol.json').read_text())
        assert digest(inputs_path) == protocol['input_sha256']
        assert digest(args.release / 'fresh-holdout.labels.jsonl') == protocol['label_sha256']
        summarize(args)
    else:
        protocol = json.loads((args.out / 'protocol.json').read_text())
        assert digest(inputs_path) == protocol['input_sha256']
        assert all(digest(ROOT / 'api' / name) == value for name, value in protocol['source_sha256'].items())
        path = args.out / f'{args.mode}.predictions.jsonl'
        if path.exists():
            raise FileExistsError('Never overwrite predictions')
        inputs = read(inputs_path)
        if args.mode == 'primary':
            primary(args, inputs)
        else:
            small(args, inputs)


if __name__ == '__main__':
    main()
