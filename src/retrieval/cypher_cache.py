"""Cache Cypher hasil LLM per query.

Satu query benchmark dipakai oleh beberapa mode (graph, hybrid, expand,
weighted). Cache mencegah LLM dipanggil berulang untuk query yang sama.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from src.common import config
from src.retrieval.cypher_llm import PROMPT_VERSION, CypherQuery


class CypherCache:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self._memory: dict[str, CypherQuery] = {}
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            self._load()

    @staticmethod
    def key(query: str, filters: dict[str, Any] | None = None) -> str:
        return json.dumps(
            {
                "query": query,
                "filters": filters or {},
                "prompt_version": PROMPT_VERSION,
                "model": config.CYPHER_LLM_MODEL,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

    def _load(self) -> None:
        assert self.path is not None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = str(record["key"])
                generated = CypherQuery.from_dict(record["generated"])
                self._memory[key] = generated
            except Exception:  # noqa: BLE001 - cache rusak tidak boleh mematikan run
                continue

    def get(
        self, query: str, filters: dict[str, Any] | None = None
    ) -> CypherQuery | None:
        with self._lock:
            return self._memory.get(self.key(query, filters))

    def put(
        self,
        query: str,
        generated: CypherQuery,
        filters: dict[str, Any] | None = None,
    ) -> None:
        key = self.key(query, filters)
        with self._lock:
            self._memory[key] = generated
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {"key": key, "generated": generated.to_dict()},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    def clear(self) -> None:
        with self._lock:
            self._memory.clear()
