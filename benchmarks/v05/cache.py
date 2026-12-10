"""Cache dan checkpoint content-aware untuk anotasi v0.5."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from benchmarks.v05.mechanics import mechanics_context
from benchmarks.v05.specs import SemanticSpec

ANNOTATION_CONTRACT = "v05-index-json-1"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT_ROOT = ROOT / "benchmarks" / "runs" / "v05" / "checkpoints"
DEFAULT_AUDIT_PATH = ROOT / "benchmarks" / "runs" / "v05" / "audit" / "semantic_judgments.jsonl"


def content_key(
    spec: SemanticSpec,
    cards: list[dict[str, Any]],
    *,
    model: str,
    prompt_version: str,
) -> str:
    """Hash yang berubah bila kriteria, konteks, kartu, model, atau kontrak berubah."""
    payload = {
        "contract": ANNOTATION_CONTRACT,
        "prompt_version": prompt_version,
        "model": model,
        "spec": {
            "spec_id": spec.spec_id,
            "query": spec.query,
            "inclusion": spec.inclusion,
            "exclusion": spec.exclusion,
            "mechanics": mechanics_context(spec.mechanics),
            "operational_limits": list(spec.operational_limits),
        },
        "cards": [
            {
                "card_code": card.get("cardCode"),
                "name": card.get("name"),
                "type": card.get("type"),
                "cost": card.get("cost"),
                "regions": card.get("regions") or [],
                "keywords": card.get("keywords") or [],
                "text": card.get("descriptionRaw") or "",
                "level_up": card.get("levelupDescriptionRaw") or "",
            }
            for card in cards
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


class BatchCheckpoint:
    def __init__(self, root: Path | str = DEFAULT_CHECKPOINT_ROOT) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()

    def path(self, spec_id: str, key: str) -> Path:
        return self.root / "semantic" / spec_id / f"{key}.json"

    def load(self, spec_id: str, key: str) -> dict[str, Any] | None:
        path = self.path(spec_id, key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - checkpoint rusak dianggap belum ada
            return None
        if data.get("key") != key:
            return None
        if data.get("contract") != ANNOTATION_CONTRACT:
            return None
        if data.get("spec_id") != spec_id:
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
