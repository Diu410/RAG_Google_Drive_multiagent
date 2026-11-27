"""Default-off experimental first audit, with exclusive native GPU residency.

The saved 492 adapter emits verdicts, not relation fields, comments or edits.
Native corrections stay native. This is deliberately not equivalent safety.
"""
import hashlib
import json
import os
import queue
import secrets
import socket
import subprocess
import threading
import time

from evidence_verifier_worker import SYSTEM, parse_verdict, render_messages
from llm_contract import check_execution, current_scope, current_progress, GenerationDeadlineExceeded

FILES = {
    'base-f16.gguf': '9abe28172be400358181a7a38ec0696c7d777b1ac7dd3dce1a94b3038bf9e696',
    'adapter-f16.gguf': '122b4359af360653eb7778ea9ef4b97c0002781ec840794ed4a9cfeac945fad7',
}
NOTICE = ('Экспериментальная сверка 492-LoRA: возможны ложные подтверждения. '
          'Малая модель выдаёт только вердикт; часть смысловых защит обычного аудитора не воспроизведена.')
_lock = threading.Lock()
_enabled = False
_active = None
_shutdown = threading.Event()


def check_running():
    check_execution()
    if _shutdown.is_set():
        raise GenerationDeadlineExceeded('Малый проверяющий остановлен вместе с backend.')


def _http_client(**kwargs):
    import httpx
    return httpx.Client(**kwargs)


def directory():
    from settings import VERIFIER_NATIVE_MODEL_DIR
    return VERIFIER_NATIVE_MODEL_DIR


def verify_assets(root, *, hashes=True):
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or manifest.get('format') != 'fortuna-verifier-492-f16-v1' or manifest.get('files') != FILES:
        raise ValueError('Неизвестная сборка малого проверяющего.')
    for name, expected in FILES.items():
        path = root/name
        if not path.is_file():raise ValueError('F16-сборка малого проверяющего не установлена.')
        if hashes:
            check_execution()
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected:raise ValueError('Не совпала SHA-256 проверка малой модели.')
    return manifest


def status():
    try:
        verify_assets(directory(), hashes=False)
        available, reason = True, None
    except (OSError, ValueError):
        available, reason = False, 'Локальная F16-сборка 492-LoRA не установлена или повреждена.'
    with _lock:
        return dict(enabled=_enabled, available=available, active=_active is not None,
                    notice=NOTICE, unavailable_reason=reason)


def select(enabled, provider):
    global _enabled
    from llm_contract import ProviderError
    if enabled:
        import settings
        if not settings.VERIFIER_ENABLED or settings.ANSWER_REVIEW_MODE != 'contextual':
            raise ProviderError('Эксперимент требует включённой контекстной сверки.')
        manager = getattr(provider, 'manager', None)
        if not manager or not manager.autostart:
            raise ProviderError('Требуется управляемый приложением llama-server с автозапуском.')
        if not manager.child and manager.health()['server_ready']:
            raise ProviderError('Чужой сервер нельзя выгружать для экспериментальной сверки.')
        verify_assets(directory())
    with provider.deployment_change():
        with _lock:
            if _active is not None:raise ProviderError('Дождитесь завершения малой сверки.')
            _enabled = enabled
            if enabled:_shutdown.clear()
    return status()


def close():
    global _enabled
    with _lock:
        _shutdown.set()
        _enabled = False
        active = _active
    if active:active.close()


def prompt_for(messages):
    if len(messages) != 2 or [m['role'] for m in messages] != ['system', 'user'] or messages[0]['content'] != SYSTEM:
        raise ValueError('Неверный контракт малого проверяющего.')
    return ''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n' for m in messages) + \
        '<|im_start|>assistant\n<think>\n\n</think>\n\n'


class NativeBatch:
    def __init__(self, executable, root, log_path, *, guard):
        self.process = None
        self.closed = threading.Event()
        self.close_lock = threading.Lock()
        api_key = secrets.token_urlsafe(32)
        self.client = _http_client(timeout=20, trust_env=False, headers={'Authorization': 'Bearer '+api_key})
        environment = dict(os.environ, LLAMA_API_KEY=api_key)
        # An empty API-key-file value is not "disabled": the pinned server
        # attempts to open it. Do not inherit another server's credential file.
        environment.pop('LLAMA_ARG_API_KEY_FILE', None)
        self.log = log_path.open('ab')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0));port = sock.getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        self.command = [str(executable), '--model', str(root/'base-f16.gguf'),
            '--lora', str(root/'adapter-f16.gguf'), '--alias', 'fortuna-verifier-492-f16',
            '--host', '127.0.0.1', '--port', str(port), '--ctx-size', '1024', '--n-gpu-layers', '99', '--device', 'CUDA0',
            '--threads', '2', '--batch-size', '512', '--ubatch-size', '512', '--parallel', '1', '--no-webui']
        try:
            global _active
            with _lock:
                check_running()
                self.process = subprocess.Popen(self.command, stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log,
                    env=environment,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                guard['process'] = self.process
                _active = self
            started = time.perf_counter()
            while time.perf_counter()-started < 90:
                check_running()
                if self.closed.is_set() or self.process.poll() is not None:
                    raise ValueError('Не удалось запустить малую модель.')
                try:
                    if self.client.get(self.url+'/health', timeout=.25).status_code == 200:return
                except Exception:pass
                self.closed.wait(.05)
            raise ValueError('Истекло время запуска малой модели.')
        except BaseException:
            self.close();raise

    def request(self, endpoint, body):
        """Cooperative wait; cancellation stops only our process and its socket."""
        check_running()
        result = queue.Queue(maxsize=1)
        def run():
            try:
                response = self.client.post(self.url+endpoint, json=body)
                response.raise_for_status();value = response.json()
            except Exception as exc:value = exc
            result.put(value)
        thread = threading.Thread(target=run, daemon=True, name='native-verifier-http')
        thread.start()
        deadline = time.perf_counter()+25
        while True:
            check_running()
            if self.closed.is_set():raise ValueError('Малая сверка остановлена.')
            if time.perf_counter() >= deadline:raise ValueError('Малая сверка не ответила вовремя.')
            try:value = result.get(timeout=.05)
            except queue.Empty:continue
            if isinstance(value, Exception):raise ValueError('Ошибка транспорта малой сверки.') from value
            return value

    def predict(self, messages):
        prompt = prompt_for(messages)
        tokens = self.request('/tokenize', dict(content=prompt, add_special=False, parse_special=True)).get('tokens')
        if not isinstance(tokens, list) or any(type(t) is not int for t in tokens):
            raise ValueError('Неверный tokenizer малой модели.')
        if len(tokens)+64 > 1024:raise ValueError('context_overflow')
        scope = current_scope.get()
        if scope:scope.reserve_call()
        response = self.request('/completion', dict(prompt=tokens, n_predict=64, temperature=0,
            seed=20261101, repeat_penalty=1, cache_prompt=False, return_tokens=True, stream=False))
        if response.get('stop_type') != 'eos' or response.get('truncated') is not False or \
                response.get('tokens_evaluated') != len(tokens) or response.get('timings', {}).get('cache_n') != 0:
            raise ValueError('incomplete_native_verdict')
        verdict = parse_verdict(response.get('content'))
        if verdict not in {'SUPPORTED', 'CONTRADICTED', 'INSUFFICIENT'}:raise ValueError('invalid_native_verdict')
        if scope:
            with scope.usage.lock:
                scope.usage.prompt_tokens += len(tokens)
                scope.usage.completion_tokens += len(response.get('tokens', []))
        return verdict

    def close(self):
        global _active
        with self.close_lock:
            self.closed.set()
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=5)
            self.client.close();self.log.close()
            with _lock:
                if _active is self:_active = None


def audit_initial(client, question, claims, sources, model, statements, details, native):
    """Only the explicit first review hook calls this; never patch native globals."""
    with _lock:
        if not _enabled:return False
    experiment = details.setdefault('native_verifier', dict(enabled=True, experimental=True,
        stage='initial_independent_audit_only', small_only_verdict=True, relation_fields_available=False,
        assessment_dependent_guards_not_reproduced=True, notice=NOTICE,
        attempted=0, replaced=0, fallback=0, events=[]))
    pending = [(key, c) for key,c in claims.items() if c.status in {'SUPPORTED','PARTIALLY_SUPPORTED'}
               or c.status == 'UNSUPPORTED' and c.evidence_quote]
    if not pending:return True
    from verifier import _quote_source_ids
    from evidence_calculations import arithmetic_checks
    from evidence_audit import suggested_speech_scope, example_only_self_attribute
    from evidence_grammar import future_as_present
    original = {key:c.status for key,c in pending}
    for _,claim in pending:claim.status = 'UNAVAILABLE'
    deferred = []
    started = time.perf_counter()
    completed = set()
    batch = None
    def fallback(key, claim):
        check_running()
        claim.status = original[key]
        try:
            native(client, question, {key:claim}, sources, model, statements, details)
        except GenerationDeadlineExceeded:
            claim.status = 'UNAVAILABLE'
            raise
        except Exception as failure:
            claim.status = 'UNAVAILABLE'
            details.setdefault('audit_errors', []).append(type(failure).__name__)
        except BaseException:
            claim.status = 'UNAVAILABLE'
            raise
        finally:
            experiment['fallback'] += 1
    try:
        check_running()
        verify_assets(directory())
        progress = current_progress.get()
        if progress:progress('Эксперимент: выгружаю основную модель для малой сверки.')
        # The provider FIFO covers unloading, every small check, and full exit.
        with client.auxiliary_inference() as guard:
            try:
                from settings import DATA_DIR
                batch = NativeBatch(client.manager.executable, directory(), DATA_DIR/'verifier-native.log', guard=guard)
                experiment['load_seconds'] = time.perf_counter()-started
                if progress:progress('Экспериментальная 492-LoRA сверяет утверждения по источникам.')
                for key,claim in pending:
                    check_running()
                    experiment['attempted'] += 1
                    selected = [s for s in sources if s['chunk_id'] in claim.source_chunk_ids]
                    event = dict(statement_id=key)
                    tick = time.perf_counter()
                    try:
                        if not selected or not _quote_source_ids(claim.evidence_quote, {s['chunk_id']:s['text'] for s in selected}):
                            raise ValueError('missing_literal_evidence')
                        payload = [dict(id='s'+str(i+1), title=s.get('document_title') or
                            (s.get('metadata') or {}).get('source') or 'Источник', text=s['text']) for i,s in enumerate(selected)]
                        verdict = batch.predict(render_messages(claim.text, payload))
                        guard = ('arithmetic_mismatch' if any(not r['correct'] for r in arithmetic_checks(claim.text)) else
                            'suggested_speech_scope' if suggested_speech_scope(claim,selected) else
                            'example_only_self_attribute' if example_only_self_attribute(claim.text,selected) else
                            'future_as_present' if future_as_present(claim.text,claim.evidence_quote) else None)
                        supported = verdict == 'SUPPORTED' and not guard
                        claim.status = original[key] if supported else 'UNSUPPORTED'
                        if not supported:claim.note = 'Экспериментальная 492-LoRA не подтвердила всё утверждение по выбранным источникам.'
                        details.setdefault('evidence_audits', []).append(dict(statement_id=key, supported=supported,
                            text=claim.text, source_chunk_ids=claim.source_chunk_ids, evidence_quote=claim.evidence_quote,
                            comparison=dict(provider='native-492-f16', verdict=verdict, relation_fields_available=False),
                            guard_rejection=guard, guard_details=None))
                        experiment['replaced'] += 1
                        event['verdict'] = verdict
                        completed.add(key)
                    except GenerationDeadlineExceeded:raise
                    except Exception as exc:
                        event['fallback_reason'] = type(exc).__name__
                        deferred.append((key,claim));completed.add(key)
                    finally:
                        event['seconds'] = time.perf_counter()-tick
                        experiment['events'].append(event)
            finally:
                if batch:batch.close()
        # No main inference is possible until the small owned process has exited.
        for key,claim in deferred:
            fallback(key, claim)
    except GenerationDeadlineExceeded:
        details.setdefault('audit_errors', []).append('Истёк срок экспериментальной сверки; ожидающие утверждения не подтверждены.')
    except Exception as exc:
        check_running()
        # Setup/transport failures return to native after the small exit. A
        # technical failure never keeps the initial positive label as an audit.
        experiment['error'] = type(exc).__name__
        remaining = [(key,c) for key,c in pending if key not in completed or c.status == 'UNAVAILABLE']
        for key,claim in remaining:
            try:fallback(key, claim)
            except GenerationDeadlineExceeded:
                details.setdefault('audit_errors', []).append('Не завершён возврат к обычной сверке.')
                break
            except Exception as failure:
                details.setdefault('audit_errors', []).append(type(failure).__name__)
    finally:
        experiment['total_seconds'] = time.perf_counter()-started
        for _,claim in pending:
            if claim.status == 'UNAVAILABLE':claim.note = 'Экспериментальная сверка не завершилась; утверждение не подтверждено.'
    return True
