"""Фоновая очередь задач анализа. Ею владеет Gateway (L2).

Реплики диалога разбираются вне обработки HTTP-запроса, чтобы каскад отвечал
в бюджет 3 секунды (F4.2-С1), а `finish` умеет дождаться хвоста очереди.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

log = logging.getLogger(__name__)


class AnalysisQueue:
    """Один рабочий поток: модели держатся в памяти и не грузятся параллельно."""

    def __init__(self, workers: int = 1) -> None:
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analysis")
        self._pending: dict[int, list[Future]] = {}
        self._lock = threading.Lock()

    def submit(self, group: int, task: Callable[[], None]) -> Future:
        future = self._pool.submit(self._guard(task))
        with self._lock:
            self._pending.setdefault(group, []).append(future)
        return future

    def _guard(self, task: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            try:
                task()
            except Exception:  # noqa: BLE001 — фоновая задача не должна ронять сервер
                log.exception("фоновый разбор упал")
        return run

    def drain(self, group: int, timeout: float | None = None) -> None:
        """Дождаться разбора всех реплик группы (сессии)."""
        with self._lock:
            futures = list(self._pending.get(group, ()))
        for future in futures:
            try:
                future.result(timeout=timeout)
            except Exception:  # noqa: BLE001 — уже залогировано в _guard
                pass
        with self._lock:
            self._pending.pop(group, None)

    def pending(self, group: int) -> int:
        with self._lock:
            return sum(1 for f in self._pending.get(group, ()) if not f.done())

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
