"""Opt-in GPU diagnostic; does not enable GPU in the application's CPU observer.

Use a separate CUDA Python. Frozen prompts/weights/FP32/limits are unchanged;
primary uses the original backend Python. Each model exits before the next loads.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'api'))
from evidence_verifier_worker import VerdictModel, SYSTEM, parse_verdict
from evaluate_verifier_shadow import digest, read, record


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def gpu_status():
    result = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,memory.free',
        '--format=csv,noheader'], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def refuse_llama():
    if os.name == 'nt':
        result = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq llama-server.exe', '/FO', 'CSV', '/NH'],
            capture_output=True, text=True, check=True)
        if 'llama-server.exe' in result.stdout.lower():
            raise RuntimeError('Existing llama-server; not stopping it or competing for VRAM')


def require_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: no CPU fallback; use the separate CUDA environment')
    free, _ = torch.cuda.mem_get_info(0)
    if free < 3500*1024*1024:
        raise RuntimeError('Less than 3500 MiB free VRAM; refusing competing/unsafe FP32 load')


class GpuVerdictModel(VerdictModel):
    def __init__(self, directory):
        import torch
        require_cuda(torch)
        torch.manual_seed(20261101)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        super().__init__(directory)
        self.model.to('cuda:0')
        if not all(p.device.type == 'cuda' for p in self.model.parameters()):
            raise RuntimeError('Model parameters are not entirely on CUDA')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def predict(self, messages, *, base=False, timeout=30):
        # Same CPU contract; only device and explicit synchronization differ.
        from transformers import StoppingCriteria, StoppingCriteriaList
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False, truncation=False)
        if len(ids) + 64 > 1024:
            return dict(verdict='UNAVAILABLE', reason='context_overflow', prompt_tokens=len(ids))
        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return time.perf_counter() - started >= timeout
        inputs = self.torch.tensor([ids], dtype=self.torch.long, device='cuda:0')
        with self.torch.inference_mode(), self.model.disable_adapter() if base else nullcontext():
            outputs = self.model.generate(input_ids=inputs, attention_mask=self.torch.ones_like(inputs),
                do_sample=False, num_beams=1, max_new_tokens=64,
                pad_token_id=self.tokenizer.pad_token_id,
                stopping_criteria=StoppingCriteriaList([Deadline()]))
        tokens = outputs[0, len(ids):].tolist()
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
        self.torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos or []
        complete = bool(tokens and tokens[-1] in eos)
        verdict = parse_verdict(raw) if complete else 'UNAVAILABLE'
        return dict(verdict=verdict, raw=raw, token_ids=tokens, prompt_tokens=len(ids),
            completion_tokens=len(tokens), elapsed_seconds=elapsed,
            reason=None if complete else 'deadline_or_length')


def small(args, inputs):
    refuse_llama()
    started = time.perf_counter()
    model = GpuVerdictModel(args.model_dir)
    torch = model.torch
    write(args.out/f'{args.phase}.load.json', dict(seconds=time.perf_counter()-started,
        torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
        dtype='float32', tf32=False, manifest=model.manifest, gpu=gpu_status()))
    warmup = model.predict(inputs[0]['messages'], base=args.phase == 'base')
    write(args.out/f'{args.phase}.warmup.json', warmup)
    for index, row in enumerate(inputs):
        refuse_llama()
        assert row['messages'][0] == {'role': 'system', 'content': SYSTEM}
        try:
            result = model.predict(row['messages'], base=args.phase == 'base')
        except Exception as exc:
            result = dict(verdict='UNAVAILABLE', error_type=type(exc).__name__)
        record(args.out/f'{args.phase}.predictions.jsonl', dict(id=row['id'], **result))
        if (index+1) % 10 == 0:
            print(args.phase, index+1, '/', len(inputs), flush=True)
    write(args.out/f'{args.phase}.resources.json', dict(gpu=gpu_status(),
        max_allocated_bytes=torch.cuda.max_memory_allocated(),
        max_reserved_bytes=torch.cuda.max_memory_reserved()))


def score_rows(labels, rows, mode):
    gold = {r['id']: r['expected']['verdict'] for r in labels}
    if len(rows) != len(gold) or {r['id'] for r in rows} != set(gold):
        raise ValueError('Missing, duplicate or unknown prediction IDs')
    def positive(row):
        if mode == 'primary':
            value = row.get('supported')
            return value if isinstance(value, bool) else None
        return row['verdict'] == 'SUPPORTED' if row.get('verdict') in {
            'SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT'} else None
    times = [r['elapsed_seconds'] for r in rows if 'elapsed_seconds' in r]
    return dict(total=len(rows), binary_correct=sum(
        positive(r) == (gold[r['id']] == 'SUPPORTED') for r in rows if positive(r) is not None),
        false_confirmations=sum(positive(r) is True and gold[r['id']] != 'SUPPORTED' for r in rows),
        false_rejections=sum(positive(r) is False and gold[r['id']] == 'SUPPORTED' for r in rows),
        unavailable=sum(positive(r) is None for r in rows),
        three_class_correct=None if mode == 'primary' else sum(r.get('verdict') == gold[r['id']] for r in rows),
        median_seconds=statistics.median(times) if times else None,
        errors=[dict(id=r['id'], gold=gold[r['id']], supported=positive(r)) for r in rows
            if positive(r) is None or positive(r) != (gold[r['id']] == 'SUPPORTED')])


def summarize(args):
    labels = read(args.release/'fresh-holdout.labels.jsonl')
    reports = []
    for repeat in range(1, args.repeats+1):
        for mode in ('base', 'lora', 'primary'):
            directory = args.out/f'round-{repeat}'
            reports.append(dict(repeat=repeat, mode=mode,
                **score_rows(labels, read(directory/f'{mode}.predictions.jsonl'), mode)))
    cpu = json.loads((args.baseline/'report.json').read_text(encoding='utf-8'))
    lines = ['# GPU: тот же замороженный набор, не обучение', '',
        'Все модели последовательно на одной GPU. 0.6B — FP32 без TF32; '
        'основная Gemma — прежняя GGUF-квантизация и обычный EvidenceAuditor. '
        'Это разные модели/контракты, не одинаковый объём вычислений. Загрузка исключена.', '',
        '| Повтор | Проверяющий | Верно бинарно | Ложные подтверждения | Ложные отказы | Без вердикта | Медиана, с |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in reports:
        lines.append(f'| {r["repeat"]} | {r["mode"]} | {r["binary_correct"]}/{r["total"]} | '
            f'{r["false_confirmations"]}/80 | {r["false_rejections"]}/40 | {r["unavailable"]} | '
            f'{r["median_seconds"]:.3f} |')
    lines += ['', '## Прежняя CPU-серия (не парный одновременный замер)', '',
        '| Режим 0.6B | CPU медиана, с | GPU медианы повторов, с |', '| --- | ---: | --- |']
    for mode in ('base', 'lora'):
        times = ', '.join(f'{r["median_seconds"]:.3f}' for r in reports if r['mode'] == mode)
        lines.append(f'| {mode} | {cpu[mode]["median_seconds"]:.3f} | {times} |')
    lines += ['', 'Уже просмотренные 120 примеров/20 групп: диагностика того же составителя, '
        'не независимый final benchmark; метки и prompt не менялись, в обучение не переносить.',
        'Полный чат с одновременным GPU-shadow не запускался: это не измерение задержки RAG-ответа.']
    write(args.out/'report.json', reports)
    (args.out/'SUMMARY.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)


def verify_protocol(args):
    protocol = json.loads((args.out/'protocol.json').read_text(encoding='utf-8'))
    if digest(args.release/'fresh-holdout.inputs.jsonl') != protocol['input_sha256']:
        raise RuntimeError('Frozen inputs changed')
    for path, expected in protocol['protected_sha256'].items():
        file = Path(path)
        if (digest(file) if file.is_file() else None) != expected:
            raise RuntimeError('Protected file changed: '+path)


def run(args):
    refuse_llama()
    args.out.mkdir(parents=True, exist_ok=False)
    old_protocol = json.loads((args.baseline/'protocol.json').read_text(encoding='utf-8'))
    if digest(args.release/'fresh-holdout.inputs.jsonl') != old_protocol['input_sha256']:
        raise RuntimeError('Inputs differ from the CPU comparison')
    if digest(args.release/'fresh-holdout.labels.jsonl') != old_protocol['label_sha256']:
        raise RuntimeError('Labels differ from the CPU comparison')
    protected = [*sorted((ROOT/'api').glob('*.py')), Path(__file__),
        ROOT/'scripts/evaluate_verifier_shadow.py', args.release/'fresh-holdout.labels.jsonl',
        ROOT/'api/rag_app.db', ROOT/'api/rag_app.db-wal', ROOT/'api/chat-model-selection.json',
        ROOT/'api/.env', ROOT/'.env', *sorted(args.baseline.glob('*.json*')),
        ROOT/'.venv/Lib/site-packages/torch/version.py']
    before = {str(p.resolve()): digest(p) if p.is_file() else None for p in protected}
    write(args.out/'protocol.json', dict(input_sha256=old_protocol['input_sha256'],
        label_sha256=old_protocol['label_sha256'], train=False, dtype='float32', tf32=False,
        max_new_tokens=64, context_tokens=1024, deadline_seconds=30, greedy=True,
        rounds=args.repeats, order='base,lora,primary then primary,lora,base',
        gpu_before=gpu_status(), cuda_python=str(args.gpu_python.resolve()),
        primary_python=str(args.primary_python.resolve()), protected_sha256=before,
        primary_warmup='unchanged original auditor; first call included, model loading separate',
        limits=['inspected provisional labels, not independent gold', 'same GPU, different models and contracts',
                'no live chat co-residency, no runtime changes']))
    env = dict(os.environ, VERIFIER_SHADOW_ENABLED='false', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', PYTHONIOENCODING='utf-8', TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='0')
    stages = []
    try:
        for repeat in range(1, args.repeats+1):
            directory = args.out/f'round-{repeat}'
            directory.mkdir()
            for phase in (('base','lora','primary') if repeat % 2 else ('primary','lora','base')):
                refuse_llama()
                verify_protocol(args)
                python = args.primary_python if phase == 'primary' else args.gpu_python
                command = [str(python.resolve()), str(Path(__file__).resolve()), '--phase', phase,
                    '--out', str(args.out.resolve()), '--round-out', str(directory.resolve()),
                    '--release', str(args.release.resolve()), '--model-dir', str(args.model_dir.resolve()),
                    '--baseline', str(args.baseline.resolve())]
                print('GPU STAGE', repeat, phase, flush=True)
                started = time.perf_counter()
                result = subprocess.run(command, env=env, cwd=ROOT)
                stages.append(dict(repeat=repeat, phase=phase, exit_code=result.returncode,
                    seconds=time.perf_counter()-started, gpu_after=gpu_status()))
                write(args.out/'stages.json', stages)
                if result.returncode:
                    raise RuntimeError('Phase failed; saved outputs preserved, no automatic retry')
        verify_protocol(args)
        summarize(args)
    finally:
        after = {p: digest(Path(p)) if Path(p).is_file() else None for p in before}
        write(args.out/'safety.json', dict(protected_unchanged=before == after,
            gpu_after=gpu_status(), production_switched=False, training_started=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--round-out', type=Path)
    parser.add_argument('--phase', choices=['all','base','lora','primary'], default='all')
    parser.add_argument('--gpu-python', type=Path)
    parser.add_argument('--primary-python', type=Path, default=ROOT/'.venv/Scripts/python.exe')
    parser.add_argument('--model-dir', type=Path, default=ROOT/'api/models/evidence-verifier-492')
    parser.add_argument('--release', type=Path, default=ROOT/'.training-output/natural-verdict-mixed-v2')
    parser.add_argument('--baseline', type=Path,
        default=ROOT/'.user-evaluation/verifier-shadow-20261102-v1/natural-complete-v1')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.phase == 'all':
        if not args.gpu_python or not args.gpu_python.is_file():
            parser.error('--gpu-python must point to the separate CUDA Python')
        run(args)
    else:
        verify_protocol(args)
        inputs = read(args.release/'fresh-holdout.inputs.jsonl')
        if not args.round_out or not args.round_out.is_dir():
            parser.error('Worker requires an existing --round-out')
        args.out = args.round_out
        if (args.out/f'{args.phase}.predictions.jsonl').exists():
            raise FileExistsError('Never overwrite predictions')
        if args.phase == 'primary':
            from model_profiles import get_profile
            baseline = json.loads((args.baseline/'primary.load.json').read_text(encoding='utf-8'))
            if digest(get_profile('BALANCED').model_path) != baseline['model_sha256']:
                raise RuntimeError('Primary model differs from the frozen CPU comparison')
            from evaluate_verifier_shadow import primary
            primary(args, inputs)
        else:
            small(args, inputs)


if __name__ == '__main__':
    main()
