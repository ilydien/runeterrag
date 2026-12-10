"""Cache dan checkpoint content-aware untuk anotasi v0.5."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

ANNOTATION_CONTRACT = "v05-index-json-1"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_ROOT = ROOT / "benchmarks" / "runs" / "v05" / "checkpoints"
DEFAULT_AUDIT_PATH = ROOT / "benchmarks" / "runs" / "v05" / "audit" / "semantic_judgments.jsonl"
DEFAULT_PILOT_ROOT = ROOT / "benchmarks" / "runs" / "v05" / "pilot"


def content_key(
    messages: list[dict[str, str]],
    *,
    model: str,
    temperature: float,
    contract: str = ANNOTATION_CONTRACT,
) -> str:
    """Hash dari pesan aktual, model, temperature, dan kontrak anotasi."""
    payload = {
        "contract": contract,
        "model": model,
        "temperature": float(temperature),
        "messages": messages,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def valid_judgments(
    rows: Any,
    *,
    n_cards: int,
    negative_audit_indices: set[int],
) -> bool:
    if not isinstance(rows, list) or len(rows) != n_cards:
        return False
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, dict):
            return False
        index = row.get("i")
        relevance = row.get("r")
        if not isinstance(index, int) or isinstance(index, bool):
            return False
        if index < 0 or index >= n_cards or index in seen:
            return False
        if not isinstance(relevance, int) or isinstance(relevance, bool):
            return False
        if relevance not in (0, 1):
            return False
        reason = str(row.get("reason") or "").strip()
        if relevance == 1 and not reason:
            return False
        if relevance == 0 and index in negative_audit_indices and not reason:
            return False
        seen.add(index)
    return len(seen) == n_cards


class BatchCheckpoint:
    def __init__(self, root: Path | str = DEFAULT_CHECKPOINT_ROOT) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def path(self, spec_id: str, key: str) -> Path:
        return self.root / "semantic" / spec_id / f"{key}.json"

    def load(
        self,
        spec_id: str,
        key: str,
        *,
        card_codes: list[str],
        negative_audit_indices: set[int],
        model: str,
        temperature: float,
    ) -> dict[str, Any] | None:
        path = self.path(spec_id, key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - checkpoint rusak dianggap cache miss
            return None
        if data.get("key") != key:
            return None
        if data.get("contract") != ANNOTATION_CONTRACT:
            return None
        if data.get("spec_id") != spec_id:
            return None
        if data.get("model") != model:
            return None
        try:
            if float(data.get("temperature")) != float(temperature):
                return None
        except (TypeError, ValueError):
            return None
        if list(data.get("card_codes") or []) != list(card_codes):
            return None
        if not valid_judgments(
            data.get("judgments"),
            n_cards=len(card_codes),
            negative_audit_indices=negative_audit_indices,
        ):
            return None
        return data

    def save(self, spec_id: str, key: str, data: dict[str, Any]) -> Path:
        path = self.path(spec_id, key)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(path)
        return path


def append_audit(path: Path | str, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
