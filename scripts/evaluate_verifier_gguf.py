"""Isolated F16 GGUF + saved LoRA conversion and native CUDA startup diagnostic.

Preparation uses the existing CUDA Python once, never at inference startup.
No training, app switch, source truncation, weight replacement or shared GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'api'))
from evidence_verifier_worker import SYSTEM, parse_verdict, verify_install, render_messages
from evaluate_verifier_gpu import score_rows

CONVERTER_COMMIT = '4260903678a7525f43419dc234a942b551a8951e'
SOURCE_URL = f'https://codeload.github.com/ggml-org/llama.cpp/zip/{CONVERTER_COMMIT}'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    if not path.is_file():return None
    with path.open('rb') as stream:return hashlib.file_digest(stream, 'sha256').hexdigest()


def jsonl(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def refuse_servers(owned=None):
    from profile_verifier_startup import refuse_servers as refuse
    if owned is None:refuse();return
    # This branch is only used after launch: do not stop an unrelated process.
    result = subprocess.run(['powershell', '-NoProfile', '-Command',
        "@(Get-Process -Name llama-server -ErrorAction SilentlyContinue).Id | ConvertTo-Json -Compress"],
        capture_output=True, text=True, check=True)
    ids = json.loads(result.stdout) if result.stdout.strip() else []
    ids = ids if isinstance(ids, list) else [ids]
    if set(ids) != {owned.pid}:raise RuntimeError('Foreign or missing llama-server during native diagnostic')


def render_prompt(messages):
    # Restricted contract: exactly the saved verifier's system/user pair, no
    # tools, history, or generated text. Checked against HF during preparation.
    if len(messages) != 2 or [m['role'] for m in messages] != ['system', 'user']:
        raise ValueError('Only the frozen system/user verifier contract is allowed')
    if messages[0]['content'] != SYSTEM or any(not isinstance(m['content'], str) for m in messages):
        raise ValueError('Changed verifier instructions or invalid content')
    return ''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in messages) + \
        '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def export_prompts(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir/'adapter', local_files_only=True, trust_remote_code=False)
    rows = jsonl(args.inputs)
    warmup = dict(id='startup-warmup', messages=render_messages('На складе четыре коробки.',
        [dict(id='s1', title='Источник', text='На складе четыре коробки.')]))
    result = []
    for row in [warmup, *rows]:
        text = render_prompt(row['messages'])
        actual = tokenizer.apply_chat_template(row['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False, truncation=False)
        if actual != text or len(ids)+64 > 1024:raise ValueError('Prompt changed or context overflow; no truncation')
        result.append(dict(id=row['id'], prompt=text, token_ids=ids))
    write(args.out, result)


def extract_sources(archive, destination):
    with zipfile.ZipFile(archive) as source:
        if sum(info.file_size for info in source.infolist()) > 512*1024*1024:
            raise ValueError('Unexpected source archive expansion')
        for info in source.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts) < 2:continue
            relative = PurePosixPath(*parts[1:])
            if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative) or \
                    any(':' in part for part in relative.parts):
                raise ValueError('Unsafe source archive path')
            allowed = relative.parts[0] in {'conversion', 'gguf-py'} or str(relative) in {
                'convert_hf_to_gguf.py', 'convert_lora_to_gguf.py', 'LICENSE'}
            if not allowed or info.is_dir():continue
            if info.file_size > 32*1024*1024:raise ValueError('Unexpected source file size')
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:stream.write(source.read(info))


def prepare(args):
    refuse_servers()
    manifest = verify_install(args.model_dir)
    args.out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(args.out).free < 3*1024**3:raise RuntimeError('Need at least 3 GiB free disk')
    before = {str((args.model_dir/name).resolve()): h for name,h in manifest['files'].items()}
    record = dict(status='preparing', converter_commit=CONVERTER_COMMIT, source_url=SOURCE_URL,
        precision='F16, not Q4/Q8', base_and_adapter_separate=True, training=False, protected=before)
    write(args.out/'build.json', record)
    try:
        archive = args.out/'converter-source.zip'
        with urllib.request.urlopen(SOURCE_URL, timeout=120) as response, archive.open('xb') as stream:
            total = 0
            while block := response.read(1024*1024):
                total += len(block)
                if total > 100*1024*1024:raise ValueError('Source archive exceeded 100 MiB')
                stream.write(block)
        record['source_archive_sha256'] = digest(archive)
        source = args.out/'converter'
        extract_sources(archive, source)
        # Converter-only dependencies, private --target directory. Neither venv
        # nor installed packages are modified, and inference never imports them.
        deps = args.out/'converter-deps'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            TOKENIZERS_PARALLELISM='false', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
            PYTHONPATH=str(deps.resolve()))
        commands = [
            ('converter-dependencies', [str(args.gpu_python), '-m', 'pip', 'install', '--target', str(deps),
                '--no-deps', 'sentencepiece==0.2.1', 'protobuf==6.33.0']),
            ('base-f16', [str(args.gpu_python), str(source/'convert_hf_to_gguf.py'), str(args.model_dir/'base'),
                '--outtype', 'f16', '--outfile', str(args.out/'base-f16.gguf')]),
            ('adapter-f16', [str(args.gpu_python), str(source/'convert_lora_to_gguf.py'), str(args.model_dir/'adapter'),
                '--base', str(args.model_dir/'base'), '--outtype', 'f16', '--outfile', str(args.out/'adapter-f16.gguf')]),
            ('export-prompts', [str(args.gpu_python), str(Path(__file__).resolve()), '--export-prompts',
                '--model-dir', str(args.model_dir), '--inputs', str(args.inputs), '--out', str(args.out/'prompts.json')])]
        record['steps'] = []
        for name, command in commands:
            start = time.perf_counter()
            with (args.out/f'{name}.log').open('w', encoding='utf-8') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            record['steps'].append(dict(name=name, exit_code=result.returncode, seconds=time.perf_counter()-start))
            write(args.out/'build.json', record)
            if result.returncode:raise RuntimeError(f'{name} failed; all partial outputs preserved')
        record.update(status='completed', files={name:digest(args.out/name) for name in
            ('base-f16.gguf', 'adapter-f16.gguf', 'prompts.json')}, inputs_sha256=digest(args.inputs))
    except BaseException as exc:
        record.update(status='failed', error=type(exc).__name__+': '+str(exc));raise
    finally:
        record['protected_unchanged'] = all(digest(Path(p)) == h for p,h in before.items())
        write(args.out/'build.json', record)


def validate_completion(response):
    # Native EOS is omitted from returned text. Length/time/stop-string endings
    # must not convert a valid-looking incomplete prefix into confirmation.
    if response.get('stop_type') != 'eos':return 'UNAVAILABLE'
    return parse_verdict(response.get('content', ''))


class NativeServer:
    def __init__(self, args, folder):
        import httpx
        refuse_servers()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0));port = sock.getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        self.client = httpx.Client(timeout=35, trust_env=False)
        self.log = (folder/'llama.log').open('w', encoding='utf-8')
        self.process = None
        self.command = [str(args.server), '--model', str(args.build/'base-f16.gguf'),
            '--lora', str(args.build/'adapter-f16.gguf'), '--alias', 'verifier-492-f16',
            '--host', '127.0.0.1', '--port', str(port), '--ctx-size', '1024', '--n-gpu-layers', '99',
            '--threads', '2', '--batch-size', '512', '--ubatch-size', '512', '--parallel', '1', '--no-webui']
        try:
            start = time.perf_counter()
            self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            while time.perf_counter()-start < 90:
                if self.process.poll() is not None:raise RuntimeError('Native server exited during load')
                try:
                    response = self.client.get(self.url+'/health', timeout=.5)
                    if response.status_code == 200:break
                except httpx.HTTPError:pass
                time.sleep(.05)
            else:raise RuntimeError('Native server readiness timeout')
            self.load_seconds = time.perf_counter()-start
            refuse_servers(self.process)
        except BaseException:
            self.close();raise

    def predict(self, row):
        tokens = self.client.post(self.url+'/tokenize', json=dict(content=row['prompt'], add_special=False,
            parse_special=True)).raise_for_status().json()['tokens']
        if tokens != row['token_ids']:raise ValueError('Native tokenizer differs from frozen HF token IDs')
        if len(tokens)+64 > 1024:raise ValueError('Context overflow, no truncation')
        start = time.perf_counter()
        response = self.client.post(self.url+'/completion', json=dict(prompt=tokens, n_predict=64,
            temperature=0, seed=20261101, repeat_penalty=1, cache_prompt=False, return_tokens=True,
            stream=False)).raise_for_status().json()
        if response.get('truncated') is not False or response.get('tokens_evaluated') != len(tokens) or \
                response.get('timings', {}).get('cache_n') != 0:
            raise ValueError('Native input coverage or no-cache contract was violated')
        return dict(id=row['id'], verdict=validate_completion(response), raw=response.get('content'),
            token_ids=response.get('tokens'), prompt_tokens=len(tokens), elapsed_seconds=time.perf_counter()-start,
            stop_type=response.get('stop_type'), timings=response.get('timings'),
            tokens_evaluated=response.get('tokens_evaluated'), truncated=response.get('truncated'))

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=10)
        self.client.close();self.log.close()


def compare_predictions(rows, reference):
    actual = {r['id']:r for r in rows};old = {r['id']:r for r in reference}
    if len(actual) != len(rows) or len(old) != len(reference) or actual.keys() != old.keys():
        raise ValueError('Missing, duplicate or unknown diagnostic IDs')
    return [dict(id=key, native=actual[key]['verdict'], reference=old[key]['verdict'],
        native_token_ids=actual[key]['token_ids'], reference_token_ids=old[key]['token_ids'])
        for key in actual if actual[key]['verdict'] != old[key]['verdict']]


def run(args):
    refuse_servers()
    build = read(args.build/'build.json')
    if build['status'] != 'completed' or not build['protected_unchanged']:
        raise RuntimeError('No completed integrity-checked build')
    if digest(args.inputs) != build['inputs_sha256']:
        raise RuntimeError('Diagnostic inputs changed after preparation')
    args.out.mkdir(parents=True, exist_ok=False)
    protected_files = [*sorted((ROOT/'api').glob('*.py')), ROOT/'api/.env', ROOT/'api/rag_app.db',
        ROOT/'api/rag_app.db-wal', ROOT/'api/chat-model-selection.json', args.server, args.inputs, args.labels,
        args.reference, Path(__file__).resolve(), *[args.build/name for name in build['files']]]
    protected = {str(p):digest(p) for p in protected_files}
    prompts = read(args.build/'prompts.json')
    labels = jsonl(args.labels)
    if {r['id'] for r in prompts[1:]} != {r['id'] for r in labels}:raise ValueError('Wrong inputs/labels')
    write(args.out/'protocol.json', dict(protected=protected, repeats=args.repeats,
        engine='existing llama-server, pinned converter matches runtime commit',
        precision='F16 base + F16 saved adapter, no integer quantization',
        frozen_prompt_and_input_tokens=True, no_truncation=True, training=False, production_switch=False,
        generation='greedy, 64 max new tokens, 1024 context, no grammar, no prompt cache',
        inspected_diagnostic_not_independent_test=True, acceptance='startup speed AND no increased false approvals'))
    summaries = []
    try:
        for repeat in range(1, args.repeats+1):
            folder = args.out/f'round-{repeat}';folder.mkdir()
            rows = [];server = None
            try:
                start = time.perf_counter()
                # Include per-launch hash validation in the ready metric, as the
                # original Python worker validates its complete installation.
                verify_start = time.perf_counter()
                for name, expected in build['files'].items():
                    if digest(args.build/name) != expected:raise RuntimeError('Build hash mismatch')
                hash_seconds = time.perf_counter()-verify_start
                server = NativeServer(args, folder)
                warmup = server.predict(prompts[0])
                ready_seconds = time.perf_counter()-start
                if warmup['verdict'] not in {'SUPPORTED','CONTRADICTED','INSUFFICIENT'}:
                    raise RuntimeError('No complete native warmup verdict')
                write(folder/'startup.json', dict(ready_seconds=ready_seconds, sha256_seconds=hash_seconds,
                    process_to_health_seconds=server.load_seconds, warmup=warmup, pid=server.process.pid,
                    command=server.command))
                for index, row in enumerate(prompts[1:]):
                    prediction = server.predict(row)
                    if prediction['truncated']:raise RuntimeError('Native server truncated context')
                    rows.append(prediction)
                    with (folder/'predictions.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(prediction, ensure_ascii=False)+'\n')
                    if (index+1)%20 == 0:print('NATIVE F16', repeat, index+1, '/', len(prompts)-1, flush=True)
                changes = compare_predictions(rows, jsonl(args.reference))
                score = score_rows(labels, rows, 'lora')
                write(folder/'changes.json', changes);write(folder/'score.json', score)
                summaries.append(dict(repeat=repeat, ready_seconds=ready_seconds,
                    process_to_health_seconds=server.load_seconds, sha256_seconds=hash_seconds,
                    warmup_seconds=warmup['elapsed_seconds'], verdict_changes=len(changes), score=score))
            finally:
                if server:server.close()
        write(args.out/'summary.json', dict(rounds=summaries,
            median_ready_seconds=statistics.median(r['ready_seconds'] for r in summaries),
            note='Separate startup/verdict diagnostic, not full chat acceleration or safety certification'))
    finally:
        write(args.out/'safety.json', dict(protected_unchanged=all(digest(Path(p))==h for p,h in protected.items()),
            training_started=False, production_switched=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--run', action='store_true')
    group.add_argument('--export-prompts', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--model-dir', type=Path, default=ROOT/'api/models/evidence-verifier-492')
    parser.add_argument('--gpu-python', type=Path, default=ROOT/'.user-evaluation/verifier-gpu-env-v1/Scripts/python.exe')
    parser.add_argument('--server', type=Path, default=ROOT/'runtime/llama/llama-server.exe')
    parser.add_argument('--inputs', type=Path, default=ROOT/'.training-output/natural-verdict-mixed-v2/fresh-holdout.inputs.jsonl')
    parser.add_argument('--labels', type=Path, default=ROOT/'.training-output/natural-verdict-mixed-v2/fresh-holdout.labels.jsonl')
    parser.add_argument('--reference', type=Path, default=ROOT/'.user-evaluation/verifier-gpu-20261102-v1/round-1/lora.predictions.jsonl')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:parser.error('Positive repeats required')
    if args.run and not args.build:parser.error('--build required')
    for name, value in vars(args).items():
        if isinstance(value, Path):setattr(args, name, value.resolve())
    prepare(args) if args.prepare else run(args) if args.run else export_prompts(args)
