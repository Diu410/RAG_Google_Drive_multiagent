"""Bounded tasks that outlive a chat turn and belong to this desktop session."""
import asyncio
from collections import OrderedDict
from contextvars import Context
from dataclasses import dataclass
import time
from uuid import uuid4

from llm_contract import GenerationScope, GenerationCancelled, GenerationDeadlineExceeded, check_execution, current_scope


@dataclass
class LocalJob:
    id: str
    kind: str
    session: str
    workspace: str
    title: str
    scope: GenerationScope
    status: str = 'RUNNING'
    message: str = ''
    log: bytes = b''
    task: asyncio.Task | None = None
    finished_at: float | None = None
    watch_path: str = ''
    baseline: frozenset[str] = frozenset()

    def view(self):
        return {'id': self.id, 'kind': self.kind, 'title': self.title, 'status': self.status,
                'message': self.message, 'finished_at': self.finished_at}


class LocalJobs:
    def __init__(self):
        self._jobs = OrderedDict()

    def _start(self, kind, session, workspace, title, seconds, worker, *, watch_path='', baseline=()):
        active = [job for job in self._jobs.values() if job.finished_at is None]
        if kind == 'watch':
            existing = next((job for job in active if job.kind == kind and job.session == session
                             and job.workspace == workspace and job.title == title and job.status == 'RUNNING'), None)
            if existing:
                return existing
        if len(active) >= 8:
            raise ValueError('Достигнут лимит фоновых задач. Можно остановить одну в списке задач.')
        while len(self._jobs) >= 32:
            self._jobs.pop(next(job.id for job in self._jobs.values() if job.finished_at is not None))
        if kind == 'build' and any(job.kind == kind and job.workspace == workspace for job in active):
            raise ValueError('В этой рабочей папке уже запущена фоновая сборка.')
        uid = uuid4().hex
        job = LocalJob(uid, kind, session, workspace, title, GenerationScope(uid, deadline=time.perf_counter() + seconds),
                       watch_path=watch_path, baseline=frozenset(baseline))
        self._jobs[uid] = job
        job.task = asyncio.create_task(self._execute(job, worker), context=Context())
        return job

    async def _execute(self, job, worker):
        token = current_scope.set(job.scope)
        try:
            job.status, job.message = await worker(job)
        except GenerationCancelled:
            job.status, job.message = 'CANCELLED', 'Задача остановлена.'
        except GenerationDeadlineExceeded:
            job.status, job.message = 'EXPIRED', 'Истекло время ожидания.'
        except ValueError as exc:
            job.status, job.message = 'FAILED', str(exc).split('\n', 1)[0][:300] or 'Фоновая задача недоступна.'
        except (OSError, LookupError):
            job.status, job.message = 'FAILED', 'Рабочая папка или проверка недоступна.'
        except Exception:
            job.status, job.message = 'FAILED', 'Фоновая задача завершилась с ошибкой.'
        finally:
            job.finished_at = time.time()
            current_scope.reset(token)

    def start_build(self, session, workspace, checks):
        async def build(job):
            def output(chunk):
                job.log = chunk[-12000:]

            result = await asyncio.to_thread(checks.run, workspace, 'npm-build', background_output=output)
            if result['passed']:
                return 'COMPLETED', 'Сборка прошла.'
            if result['timed_out']:
                return 'EXPIRED', 'Сборка достигла лимита в 3 минуты.'
            exit_code = result['exit_code']
            return 'FAILED', f'Сборка не прошла. Код выхода {exit_code}.'

        return self._start('build', session, workspace, 'Сборка проекта', 200, build)

    def start_watch(self, session, workspace, path, baseline, scan):
        async def watch(job):
            while True:
                check_execution()
                paths = await asyncio.to_thread(scan)
                check_execution()
                appeared = sorted(paths - job.baseline)
                if appeared:
                    return 'COMPLETED', 'Появились PDF: ' + ', '.join(appeared[:5])
                await asyncio.sleep(2)

        return self._start('watch', session, workspace, 'Новый PDF в ' + (path or 'рабочей папке'), 4 * 3600, watch,
                           watch_path=path, baseline=baseline)

    def latest(self, kind, session, workspace, *, active=False):
        return next((job for job in reversed(self._jobs.values())
                     if job.kind == kind and job.session == session and job.workspace == workspace
                     and (not active or job.finished_at is None)), None)

    def list(self):
        return [job.view() for job in reversed(self._jobs.values())]

    def cancel(self, job_id):
        job = self._jobs.get(job_id)
        if job is None or job.finished_at is not None:
            return False
        job.scope.cancelled.set()
        job.status, job.message = 'STOPPING', 'Останавливаю задачу.'
        return True

    async def close(self):
        active = [job for job in self._jobs.values() if job.finished_at is None and job.task]
        for job in active:
            self.cancel(job.id)
        if active:
            await asyncio.gather(*(job.task for job in active), return_exceptions=True)
