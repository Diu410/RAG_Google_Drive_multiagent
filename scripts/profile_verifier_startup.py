"""Opt-in, model-free-at-import profiler for saved-verifier CUDA cold startup.

Reproduces the current FP32-on-CPU -> adapter -> FP16-on-CUDA loader; never
changes the CPU observer, saved weights, environment packages or app settings.
Run only after other experiments/app inference have stopped.
"""
import time
ENTRY = time.perf_counter()
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'api'))


def digest(path):
    if not path.is_file():return None
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def refuse_servers():
    if os.name=='nt':
        found=subprocess.run(['tasklist','/FI','IMAGENAME eq llama-server.exe','/FO','CSV','/NH'],
            capture_output=True,text=True,check=True)
        if 'llama-server.exe' in found.stdout.casefold():
            raise RuntimeError('Existing llama-server: refusing competing profiling; not stopping it')


def summarize(profiles):
    if not profiles or any(p.get('status')!='completed' for p in profiles):
        raise ValueError('Incomplete startup profiles are not successful measurements')
    names=[r['stage'] for r in profiles[0]['stages']]
    if any([r['stage'] for r in p['stages']]!=names for p in profiles):
        raise ValueError('Different stage contracts')
    startup=[name for name in names if not name.startswith('hot_prediction_')]
    return dict(repeats=len(profiles),
        ready_seconds=statistics.median(p['ready_seconds'] for p in profiles),
        stages=[dict(stage=name,median_seconds=statistics.median(next(r['seconds'] for r in p['stages']
            if r['stage']==name) for p in profiles),startup_stage=name in startup) for name in names],
        note='Fresh Python each repeat, not necessarily cold OS disk cache; disjoint stage times, CUDA synchronized.')


def worker(args):
    refuse_servers()
    report=dict(status='running',stages=[],contract='current CPU-FP32 -> saved adapter -> CUDA-FP16',
        no_training=True,no_downloads=True)
    @contextmanager
    def stage(name):
        started=time.perf_counter()
        try:yield
        finally:
            report['stages'].append(dict(stage=name,seconds=time.perf_counter()-started))
            write(args.profile_file,report)
    try:
        with stage('import_torch'):
            import torch
        with stage('cuda_probe_and_config'):
            if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
            free,total=torch.cuda.mem_get_info(0)
            if free<1800*1024*1024:raise RuntimeError('Insufficient CUDA memory for this profiler')
            torch.manual_seed(20261101)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        with stage('import_transformers_symbols'):
            from transformers import AutoModelForCausalLM,AutoTokenizer
        with stage('import_peft'):
            from peft import PeftModel
        from evidence_verifier_worker import verify_install,render_messages
        with stage('verify_install_sha256'):
            manifest=verify_install(args.model_dir)
        with stage('cpu_thread_limit'):
            torch.set_num_threads(2)
        with stage('load_tokenizer'):
            tokenizer=AutoTokenizer.from_pretrained(args.model_dir/'adapter',local_files_only=True,trust_remote_code=False)
        with stage('load_base_cpu_fp32'):
            base=AutoModelForCausalLM.from_pretrained(args.model_dir/'base',local_files_only=True,
                trust_remote_code=False,use_safetensors=True,dtype=torch.float32,
                low_cpu_mem_usage=True,attn_implementation='sdpa')
        with stage('load_adapter_and_cpu_eval'):
            model=PeftModel.from_pretrained(base,args.model_dir/'adapter',local_files_only=True,
                is_trainable=False).to('cpu').eval()
        with stage('move_cuda_fp16_sync'):
            torch.cuda.synchronize()
            model.to(device='cuda:0',dtype=torch.float16)
            torch.cuda.synchronize()
            if not all(p.device.type=='cuda' for p in model.parameters()):raise RuntimeError('Partial CUDA residency')
            torch.cuda.reset_peak_memory_stats()
        # Reuse exactly the frozen greedy/tokenization/parser/deadline contract,
        # bypassing only its constructor because its individual steps are above.
        from evaluate_verifier_gpu import GpuVerdictModel
        verdict_model=GpuVerdictModel.__new__(GpuVerdictModel)
        verdict_model.torch=torch;verdict_model.model=model;verdict_model.tokenizer=tokenizer
        verdict_model.manifest=manifest
        messages=render_messages('На складе четыре коробки.',
            [dict(id='s1',title='Источник',text='На складе четыре коробки.')])
        with stage('warmup_verdict'):
            warmup=verdict_model.predict(messages,timeout=30)
            torch.cuda.synchronize()
        report['ready_seconds']=time.perf_counter()-ENTRY
        report['warmup']=warmup
        if warmup['verdict'] not in {'SUPPORTED','CONTRADICTED','INSUFFICIENT'}:
            raise RuntimeError('No valid completed warmup verdict')
        for index in (1,2):
            with stage('hot_prediction_'+str(index)):
                result=verdict_model.predict(messages,timeout=30)
                torch.cuda.synchronize()
                if result['verdict'] not in {'SUPPORTED','CONTRADICTED','INSUFFICIENT'}:
                    raise RuntimeError('No valid hot verdict')
        report.update(status='completed',device=torch.cuda.get_device_name(0),torch=torch.__version__,
            cuda=torch.version.cuda,free_before=free,total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated(),max_allocated_bytes=torch.cuda.max_memory_allocated())
    except BaseException as exc:
        report.update(status='failed',error=type(exc).__name__+': '+str(exc))
        raise
    finally:write(args.profile_file,report)


def run(args):
    refuse_servers()
    args.out.mkdir(parents=True,exist_ok=False)
    protected=[*sorted((ROOT/'api').glob('*.py')),*sorted(args.model_dir.rglob('*.*')),
        ROOT/'api/.env',ROOT/'api/rag_app.db',ROOT/'api/rag_app.db-wal',ROOT/'api/chat-model-selection.json',
        ROOT/'tests/verifier_replacement_worker.py',ROOT/'tests/verifier_sequential_adapter.py',
        ROOT/'scripts/evaluate_verifier_gpu.py',Path(__file__)]
    before={str(p.resolve()):digest(p) for p in protected if not p.is_dir()}
    write(args.out/'protocol.json',dict(protected=before,repeats=args.repeats,
        runtime=str(args.gpu_python.resolve()),weights_unchanged=True,train=False,
        optimized_loader=False,scope='current cold startup, no main model loaded'))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false',PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    profiles=[]
    try:
        for repeat in range(1,args.repeats+1):
            refuse_servers()
            target=args.out/f'profile-{repeat}.json'
            started=time.perf_counter()
            with (args.out/f'profile-{repeat}.log').open('w',encoding='utf-8') as log:
                done=subprocess.run([str(args.gpu_python.resolve()),'-u',str(Path(__file__).resolve()),
                    '--worker','--profile-file',str(target.resolve()),'--model-dir',str(args.model_dir.resolve())],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            write(args.out/f'process-{repeat}.json',dict(exit_code=done.returncode,seconds=time.perf_counter()-started))
            if done.returncode:raise RuntimeError('Profiling failed; existing outputs preserved')
            profiles.append(json.loads(target.read_text(encoding='utf-8')))
        summary=summarize(profiles)
        write(args.out/'summary.json',summary)
        lines=['# Saved 492 verifier cold startup, measured stages','',
            '| Stage | Median seconds |','| --- | ---: |']
        lines.extend(f'| {r["stage"]} | {r["median_seconds"]:.3f} |' for r in summary['stages'])
        lines+=['',f'Total to ready, median: {summary["ready_seconds"]:.3f} s.',summary['note'],
            'No optimized loader or application setting changes in this measurement.']
        (args.out/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('\n'.join(lines),flush=True)
    finally:
        write(args.out/'safety.json',dict(protected_unchanged=all(digest(Path(p))==h for p,h in before.items()),
            training_started=False,production_switched=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--profile-file',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--model-dir',type=Path,default=ROOT/'api/models/evidence-verifier-492')
    parser.add_argument('--gpu-python',type=Path,default=ROOT/'.user-evaluation/verifier-gpu-env-v1/Scripts/python.exe')
    parser.add_argument('--repeats',type=int,default=2)
    args=parser.parse_args()
    if args.repeats<1:parser.error('Positive repeats required')
    if args.worker and not args.profile_file:parser.error('--profile-file is required for worker')
    if not args.worker and not args.out:parser.error('--out is required')
    worker(args) if args.worker else run(args)
