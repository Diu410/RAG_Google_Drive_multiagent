"""Run existing local real-pipeline benchmarks sequentially on isolated data.

Requires local tests/ and examples/ (not shipped in a fresh clone). Does not
change the selected desktop model or relax model prompts, budgets or checks.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from benchmark_saved_chat_models import digest, gpu, servers

MODELS = {
    'gemma': 'gemma-4-E4B_q4_0-it.gguf',
    'nemotron': 'NVIDIA-Nemotron-3-Nano-4B-UD-Q8_K_XL.gguf',
    'omnicoder': 'omnicoder-9b-q4_k_m.gguf',
}


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def main(args):
    if servers():
        raise RuntimeError('Foreign llama-server detected; refusing concurrent inference')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protected = [ROOT / 'api/rag_app.db', ROOT / 'api/rag_app.db-wal',
                 ROOT / 'api/chat-model-selection.json', *sorted((ROOT / 'api').glob('*.py')),
                 *sorted((ROOT / 'tests').glob('*.py')),
                 *sorted(p for p in (ROOT / 'examples/complex_workspace').rglob('*') if p.is_file()),
                 *sorted(p for p in (ROOT / 'examples/agent_workspace').rglob('*') if p.is_file())]
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    write(out / 'inputs.json', {'protected_hashes': before, 'models': args.models,
          'repeats': args.repeats, 'profile': 'BALANCED', 'context': 4096,
          'note': 'One repeat is exploratory, not a statistically stable ranking.'})
    records = []
    try:
        for repeat in range(1, args.repeats + 1):
            order = args.models if repeat % 2 else list(reversed(args.models))
            for label in order:
                model = (ROOT / 'api/models' / MODELS[label]).resolve(strict=True)
                model_hash = digest(model)
                for suite, script, options in [
                    ('complex', 'benchmark_complex_workspace.py', ['--phase', 'both', '--repeats', '1']),
                    ('repository', 'benchmark_repository_agent.py', []),
                ]:
                    if servers():
                        raise RuntimeError('Foreign llama-server detected; not stopping it')
                    target = out / f'round-{repeat}-{label}-{suite}'
                    target.mkdir()
                    env = dict(os.environ)
                    for key in list(env):
                        if key.startswith(('EVALUATION_', 'LLAMA_', 'EMBEDDING_', 'VERIFIER_NATIVE_', 'VERIFIER_SHADOW_')):
                            env.pop(key)
                    env.update(EVALUATION_RUN_DIR=str(target), EVALUATION_MODEL_PATH=str(model),
                        LLAMA_CONTEXT_SIZE='4096', LLAMA_THREADS='6', LLAMA_BATCH_SIZE='256',
                        LLAMA_GPU_LAYERS='auto', LLAMA_MODEL_ALIAS='assistant',
                        EMBEDDING_GPU_LAYERS='0', PYTHONIOENCODING='utf-8',
                        VERIFIER_SHADOW_ENABLED='false', VERIFIER_NATIVE_ENABLED='false')
                    command = [sys.executable, str(ROOT / 'tests' / script), '--profile', 'BALANCED', *options]
                    record = dict(model=label, model_path=str(model), model_sha256=model_hash,
                                  suite=suite, repeat=repeat, command=command, gpu_before=gpu())
                    started = time.perf_counter()
                    print('START', label, suite, 'repeat', repeat, flush=True)
                    with (target / 'console.log').open('w', encoding='utf-8') as log:
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                        samples = []
                        while True:
                            try:
                                process.wait(timeout=15)
                                break
                            except subprocess.TimeoutExpired:
                                samples.append({'seconds': time.perf_counter() - started, 'gpu': gpu(),
                                                'server_pids': list(servers())})
                    record.update(exit_code=process.returncode, seconds=time.perf_counter() - started,
                                  gpu_after=gpu(), samples=samples, remaining_servers=servers())
                    write(target / 'execution.json', record)
                    records.append(record)
                    write(out / 'runs.json', records)
                    print('FINISH', label, suite, 'exit', process.returncode,
                          'seconds', round(record['seconds'], 2), flush=True)
                    if record['remaining_servers']:
                        raise RuntimeError('Server remains after worker; refusing next model')
    finally:
        after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
        write(out / 'safety.json', {'protected_unchanged': before == after,
            'changed_paths': [p for p in before if before[p] != after[p]],
            'remaining_servers': servers(), 'gpu_after': gpu()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=list(MODELS), default=['gemma'],
                        help='Retired Nemotron/OmniCoder require explicit selection and reinstallation')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    main(args)
