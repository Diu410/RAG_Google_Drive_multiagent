"""Best-effort bounded asynchronous comparison; never a publication gate.

Only the contextual positive-claim audit is observed. Model runs in an owned
CPU subprocess, separate from llama/GPU. Queue and dependency failures are inert.
Persist verdicts/IDs/hashes, never private source text or generated raw output.
"""
import atexit
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid


class ShadowObserver:
    def __init__(self, directory, output, *, python=sys.executable, worker_script=None):
        self.directory, self.output, self.python = Path(directory), Path(output), python
        self.worker_script = worker_script or Path(__file__).with_name('evidence_verifier_worker.py')
        self.jobs = queue.Queue(maxsize=8)
        self.closed = threading.Event()
        self.process = None
        self.thread = None
        self.lock = threading.Lock()
        self.retry_after = 0

    def submit(self, messages, metadata, scope=None):
        # Bound bytes before queue admission, not only after tokenization.
        raw = json.dumps(messages, ensure_ascii=False)
        if len(raw.encode('utf-8')) > 32768:
            return {'status': 'skipped_input_limit'}
        job_id = str(uuid.uuid4())
        with self.lock:
            if self.closed.is_set():
                return {'status': 'skipped_closed'}
            if time.monotonic() < self.retry_after:
                return {'status': 'skipped_worker_cooldown'}
            try:
                self.jobs.put_nowait((messages, dict(metadata, id=job_id,
                    input_sha256=hashlib.sha256(raw.encode()).hexdigest()), scope, time.monotonic()))
            except queue.Full:
                return {'status': 'skipped_queue_full'}
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, daemon=True, name='verifier-shadow')
                self.thread.start()
        return {'status': 'queued', 'id': job_id}

    def _stop_process(self):
        with self.lock:
            process, self.process = self.process, None
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill(); process.wait(timeout=3)
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()

    def close(self):
        self.closed.set()
        self._stop_process()
        if self.thread:
            self.thread.join(timeout=5)

    def _start(self):
        replies = queue.Queue()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                   PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
        with self.lock:
            if self.closed.is_set():
                raise RuntimeError('closed')
            process = subprocess.Popen([self.python, '-u', str(self.worker_script),
                '--directory', str(self.directory)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, encoding='utf-8', env=env,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.process = process
        def read():
            try:
                for line in process.stdout:
                    replies.put(json.loads(line))
            except Exception:
                pass
            finally:
                replies.put({'error': 'worker_stopped'})
        threading.Thread(target=read, daemon=True).start()
        if replies.get(timeout=90) != {'ready': True}:
            raise RuntimeError('worker_not_ready')
        return process, replies

    def _record(self, row):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        # Stop recording rather than grow indefinitely; source text is never stored.
        if self.output.exists() and self.output.stat().st_size >= 10 * 1024 * 1024:
            return
        with self.output.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def _run(self):
        process = replies = None
        while not self.closed.is_set():
            try:
                messages, metadata, scope, enqueued = self.jobs.get(timeout=.25)
            except queue.Empty:
                continue
            try:
                if scope and scope.cancelled.is_set():
                    result = dict(verdict='UNAVAILABLE', reason='cancelled')
                elif time.monotonic() - enqueued > 120:
                    result = dict(verdict='UNAVAILABLE', reason='queue_expired')
                else:
                    if time.monotonic() < self.retry_after:
                        raise RuntimeError('worker_cooldown')
                    if process is None:
                        process, replies = self._start()
                    if self.closed.is_set() or scope and scope.cancelled.is_set():
                        result = dict(verdict='UNAVAILABLE', reason='cancelled')
                    else:
                        process.stdin.write(json.dumps({'messages': messages}, ensure_ascii=False) + '\n')
                        process.stdin.flush()
                        end = time.monotonic() + 30
                        while True:
                            if self.closed.is_set() or scope and scope.cancelled.is_set():
                                raise RuntimeError('cancelled')
                            if time.monotonic() >= end:
                                raise RuntimeError('worker_timeout')
                            try:
                                result = replies.get(timeout=.1)
                                break
                            except queue.Empty:
                                continue
                        if 'error' in result:
                            raise RuntimeError('worker_stopped')
                safe = {k: v for k, v in result.items() if k in
                        {'verdict', 'reason', 'elapsed_seconds', 'prompt_tokens', 'completion_tokens'}}
                self._record(dict(metadata, **safe, recorded_at=time.time()))
            except Exception:
                self.retry_after = time.monotonic() + 60
                self._stop_process()
                process = replies = None
                try:
                    self._record(dict(metadata, verdict='UNAVAILABLE', reason='worker_unavailable'))
                except Exception:
                    pass
            finally:
                self.jobs.task_done()


_observer = None
_lock = threading.Lock()


def observe(claim, sources, supported, statement_id):
    """Never return a model verdict to the primary checker."""
    import settings
    if not settings.VERIFIER_SHADOW_ENABLED:
        return None
    if getattr(sys, 'frozen', False):
        return {'status': 'skipped_packaged_backend'}
    try:
        from llm_contract import current_scope
        from evidence_verifier_worker import render_messages
        by_id = {str(s.get('chunk_id')): s for s in sources}
        selected = [by_id[str(i)] for i in claim.source_chunk_ids if str(i) in by_id]
        if not selected:
            return {'status': 'skipped_no_sources'}
        payload = [dict(id='s' + str(i + 1), title=s.get('document_title') or s.get('title') or 'Источник',
                        text=s['text']) for i, s in enumerate(selected)]
        scope = current_scope.get()
        global _observer
        with _lock:
            if _observer is None:
                _observer = ShadowObserver(settings.VERIFIER_SHADOW_MODEL_DIR,
                    settings.DATA_DIR / 'verifier-shadow/results.jsonl')
        return _observer.submit(render_messages(claim.text, payload),
            dict(task_id=scope.task_id if scope else None, statement_id=statement_id,
                 primary_supported=bool(supported), model='natural-492',
                 input_contract='selected_full_chunks_not_question_or_answer_context'), scope)
    except Exception:
        return {'status': 'skipped_unavailable'}


def close():
    global _observer
    with _lock:
        observer, _observer = _observer, None
    if observer:
        try:
            observer.close()
        except Exception:
            # Shadow cleanup must never prevent the primary model shutdown.
            pass


atexit.register(close)
