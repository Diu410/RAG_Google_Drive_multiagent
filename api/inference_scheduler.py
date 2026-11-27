"""Bounded FIFO admission to a single local inference slot.

Waiting consumes the task deadline, but not the per-generation timeout.
No inference socket or GPU work is started for a cancelled waiter.
"""
from collections import deque
from contextlib import contextmanager
import threading
import time

from llm_contract import ProviderError, current_progress, check_execution


class InferenceScheduler:
    def __init__(self, max_pending=32):
        self.max_pending = max_pending
        self._condition = threading.Condition()
        self._pending = deque()
        self._busy = False
        self._closed = False

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _check_open(self):
        if self._closed:
            raise ProviderError('Провайдер модели остановлен.')

    @contextmanager
    def slot(self):
        started = time.perf_counter()
        ticket = object()
        acquired = False
        check_execution()
        with self._condition:
            self._check_open()
            if len(self._pending) >= self.max_pending:
                raise ProviderError('Очередь модели заполнена. Повторите запрос после завершения текущих задач.')
            self._pending.append(ticket)
            waiting = self._busy or self._pending[0] is not ticket
        try:
            progress = current_progress.get()
            if waiting and progress:
                progress('Ожидаю свободный слот локальной модели.')
            with self._condition:
                while self._busy or self._pending[0] is not ticket:
                    self._check_open()
                    check_execution()
                    self._condition.wait(.05)
                check_execution()
                self._check_open()
                self._pending.popleft()
                self._busy = acquired = True
            yield (time.perf_counter() - started) * 1000
        finally:
            with self._condition:
                if acquired:
                    self._busy = False
                elif ticket in self._pending:
                    self._pending.remove(ticket)
                self._condition.notify_all()
