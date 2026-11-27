"""Opt-in MACaQ preparation/comparison plans; never changes desktop settings.

Prints argv arrays, does not download, install, quantize or launch inference.
The full MACaQ artifact requires Huawei's bundled runtime, not stock llama.cpp.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

UPSTREAM_REVISION = '3810efca0b9e819c8eb51addd93c3c87225b7476'
BASE_MODEL = 'Qwen/Qwen3-4B'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def validate_artifact(model):
    """Check official recipe completion/codec/integrity, not publisher authenticity.

    A filename alone cannot establish MACaQ provenance. Keep the HF revision and
    upstream source revision separately; a recipe is not a signed attestation.
    """
    model = Path(model)
    with model.open('rb') as stream:
        if stream.read(4) != b'GGUF':
            raise ValueError('Not a GGUF file')
    recipe = json.loads(model.with_suffix('.recipe.json').read_text(encoding='utf-8'))
    if (recipe.get('completed') is not True or recipe.get('format') != 'IQ4_XS'
            or recipe.get('vq') is not True
            or recipe.get('method') != 'MACAQ D1 + Hadamard + vector-codebook refinement'
            or recipe.get('hadamard_block') != 64):
        raise ValueError('Expected completed official MACaQ IQ4_XS Hadamard-64 recipe')
    output = recipe.get('output', {})
    if output.get('bytes') != model.stat().st_size or output.get('sha256') != digest(model):
        raise ValueError('GGUF does not match the recipe size/SHA-256')
    return {'sha256': output['sha256'], 'bytes': output['bytes'],
            'format': recipe['format'], 'hf': recipe.get('hf'),
            'hf_config_sha256': recipe.get('hf_config_sha256'),
            'note': 'Integrity only: verify source is Qwen/Qwen3-4B at the recorded HF revision.'}


def preparation_plan(root, python, device='cpu', gpu_layers=0):
    root = PurePosixPath(str(root).replace('\\', '/'))
    source = root / 'models/Qwen3-4B'
    f16 = root / 'models/qwen3-4b-f16.gguf'
    model = root / 'models/qwen3-4b-macaq-iq4_xs.gguf'
    binary = root / 'llamacpp/llama.cpp/build/bin'
    return {
        'status': 'PLAN_ONLY_NO_WEIGHTS_INSTALLED', 'base_model': BASE_MODEL,
        'upstream_revision': UPSTREAM_REVISION,
        'requirements': 'Separate official Python 3.12 environment and bundled CUDA runtime; see experiments/MACAQ.md',
        'commands': [
            [str(python), str(root / 'llamacpp/llama.cpp/convert_hf_to_gguf.py'),
             str(source), '--outtype', 'f16', '--outfile', str(f16)],
            [str(python), str(root / 'llamacpp/macaq.py'), 'quantize',
             '--model', str(f16), '--hf', str(source),
             '--calibration', str(root / 'data/calibration.txt'),
             '--format', 'IQ4_XS', '--had-block', '64', '--vq-sweeps', '2',
             '--device', device, '--gpu', '0', '--gpu-layers', str(gpu_layers),
             '--threads', '6', '--context', '512', '--ubatch', '128', '--chunks', '32',
             '--output', str(model), '--work-dir', str(root / 'work/qwen3-4b-macaq')],
            [str(binary / 'llama-quantize'), str(f16),
             str(root / 'models/qwen3-4b-Q4_K_M.gguf'), 'Q4_K_M', '6'],
        ],
        'warning': 'CPU preparation avoids full FP16 GPU offload, but 16 GB RAM may still be insufficient. '
                   'Fresh output/work paths required. No calibration/evaluation overlap.',
    }


def comparison_plan(root, python, prompt):
    """Same bundled runtime and generation arguments for both arms.

    No stock-runtime comparison is silently substituted. Actual measurements and
    independent source review must be collected after both artifacts exist.
    """
    root = PurePosixPath(str(root).replace('\\', '/'))
    binary = root / 'llamacpp/llama.cpp/build/bin'
    rows = []
    for name, filename in [('q4_k_m', 'qwen3-4b-Q4_K_M.gguf'),
                           ('macaq_iq4_xs', 'qwen3-4b-macaq-iq4_xs.gguf')]:
        model = root / 'models' / filename
        rows.append({'model': name,
            'throughput_argv': [str(binary / 'llama-bench'), '-m', str(model),
                                '-p', '512', '-n', '128', '-r', '4', '-ngl', '99', '-t', '6'],
            'answer_argv': [str(python), str(root / 'llamacpp/macaq.py'), 'run',
                '--model', str(model), '--bin-dir', str(binary), '--gpu', '0',
                '--gpu-layers', '99', '--context', '4096', '--max-tokens', '512',
                '--prompt', prompt]})
    return {'status': 'PLAN_ONLY_NOT_BENCHMARK_RESULTS', 'sequential': True,
            'same_runtime': True, 'thinking': False, 'arms': rows,
            'required_metrics': ['prefill_tokens_per_second', 'decode_tokens_per_second',
                'vram_idle_mib', 'vram_peak_mib', 'model_load_seconds', 'request_seconds',
                'answer_text', 'source_based_manual_review', 'errors_and_timeouts'],
            'warning': 'Validate MACaQ recipe before running; confirm both GGUF architectures/source revisions. '
                       'Do not run with desktop/GPU inference active. Keep raw logs and hashes. '
                       'llama-bench is not the application RAG pipeline.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prepare = sub.add_parser('prepare-plan')
    compare = sub.add_parser('compare-plan')
    for child in (prepare, compare):
        child.add_argument('--root', required=True, help='Separate Linux/WSL2 MACaQ checkout path')
        child.add_argument('--python', required=True, help='Separate official environment Python')
    prepare.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    prepare.add_argument('--gpu-layers', type=int, default=0)
    compare.add_argument('--prompt', required=True)
    validate = sub.add_parser('validate')
    validate.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == 'validate':
            result = validate_artifact(args.model)
        elif args.action == 'prepare-plan':
            if args.gpu_layers < 0:
                parser.error('gpu-layers must be nonnegative')
            result = preparation_plan(args.root, args.python, args.device, args.gpu_layers)
        else:
            result = comparison_plan(args.root, args.python, args.prompt)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
