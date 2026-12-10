"""Trace writer dan cache instrumentation untuk RAGAS v2."""

from __future__ import annotations

import contextvars
import json
import math
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ragas.cache import DiskCacheBackend


def make_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return make_jsonable(value.model_dump())
    return str(value)


class TraceWriter:
    """Append-only JSONL writer; aman untuk beberapa metric async."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: dict[str, Any]) -> None:
        payload = make_jsonable(event)
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


class TraceCache(DiskCacheBackend):
    """Disk cache yang mencatat hit/miss pada trace metric yang aktif."""

    def __init__(self, cache_dir: str) -> None:
        super().__init__(cache_dir)
        self._current: contextvars.ContextVar[dict[str, Any] | None] = (
            contextvars.ContextVar("ragas_trace_cache", default=None)
        )

    @contextmanager
    def bind(self, trace: dict[str, Any]) -> Iterator[None]:
        token = self._current.set(trace)
        try:
            yield
        finally:
            self._current.reset(token)

    def _record(self, hit: bool) -> None:
        trace = self._current.get()
        if trace is None:
            return
        trace.setdefault("cache", []).append("hit" if hit else "miss")

    def has_key(self, key: str) -> bool:
        hit = super().has_key(key)
        self._record(hit)
        return hit

    def get(self, key: str) -> Any:
        # cacher memanggil has_key() lebih dulu; jangan mencatat dua kali.
        return super().get(key)
