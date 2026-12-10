"""Anotasi semantic v0.5: prompt tetap, respons berindeks, cache content-aware."""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import httpx

from benchmarks.v04.schema import label
from benchmarks.v05.cache import (
    ANNOTATION_CONTRACT,
    BatchCheckpoint,
    append_audit,
    content_key,
)
from benchmarks.v05.context import build_user_message
from benchmarks.v05.specs import SemanticSpec
from src.common import config

PROMPT_VERSION = "v05-annotation-1"
MAX_WORKERS = 16
FULL_ANNOTATION_BATCH_SIZE = 140
PILOT_SPEC_IDS = ("SEM01", "SEM02", "SEM08")

SYSTEM_PROMPT = """You are a relevance assessor for the RuneTerraG card retrieval benchmark.

Evaluate every supplied card independently against the given information need, inclusion criteria, exclusion criteria, and game mechanics definitions.

Rules:

1. Follow the supplied inclusion and exclusion criteria strictly.
2. Use the supplied game mechanics definitions to interpret card effects.
3. Do not infer an effect solely from a similar card name, theme, or gameplay association.
4. Do not confuse possessing a keyword with granting that keyword.
5. Do not confuse direct effects with possible indirect consequences unless explicitly permitted by the criteria.
6. Conditional effects are relevant when they satisfy the criteria under their stated conditions.
7. Do not invent card effects or mechanics absent from the supplied information.
8. Assign exactly one binary relevance judgment to every supplied card.
9. For every positive judgment, provide a concise reason grounded in the supplied card information.
10. Provide negative reasons only for cards explicitly designated as negative audit candidates.
11. Return valid JSON only. Do not omit any card or duplicate any card index."""


class LLMError(RuntimeError):
    pass


class LLMValidationError(LLMError):
    pass


class LLMRetryableError(LLMError):
    pass


class MissingJudgmentsError(LLMValidationError):
    pass


class LLMClient:
    """Klien HTTP dengan connection pooling, retry, dan backoff."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
        max_retries: int | None = None,
        temperature: float | None = None,
        session_id: str | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.CYPHER_LLM_API_KEY
        self.base_url = base_url or config.CYPHER_LLM_BASE_URL
        self.model = model or config.CYPHER_LLM_MODEL
        self.timeout = int(timeout if timeout is not None else config.CYPHER_LLM_TIMEOUT)
        self.max_retries = int(
            max_retries if max_retries is not None else config.CYPHER_LLM_MAX_RETRIES
        )
        self.temperature = (
            temperature if temperature is not None else config.CYPHER_LLM_TEMPERATURE
        )
        self.session_id = session_id or config.CYPHER_LLM_SESSION_ID
        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "RuneTerraG/0.1 (benchmark-v05)",
                "x-opencode-session": self.session_id,
            },
        )

    @property
    def ready(self) -> bool:
        return bool(self.api_key and self.model)

    def close(self) -> None:
        self._client.close()

    def _url(self) -> str:
        base = self.base_url.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 8000,
    ) -> str:
        if not self.ready:
            raise LLMError("CYPHER_LLM_API_KEY/CYPHER_LLM_MODEL belum diisi")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": messages,
            "stream": False,
        }
        try:
            response = self._client.post(
                self._url(),
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise LLMRetryableError(f"request LLM gagal: {exc}") from exc
        if response.status_code in {408, 425, 429} or response.status_code >= 500:
            raise LLMRetryableError(
                f"LLM HTTP {response.status_code}: {response.text[:300]}"
            )
        if response.status_code >= 400:
            raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:500]}")
        try:
            data = response.json()
            message = data["choices"][0]["message"]
            content = message.get("content") or message.get("reasoning_content")
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"respons LLM tidak dikenali: {exc}") from exc
        text = _content_text(content).strip()
        if not text:
            raise LLMError("respons LLM kosong")
        return text

    def chat_json(
        self,
        messages: list[dict[str, str]],
        validate: Callable[[Any], Any],
        *,
        stage: str,
        max_tokens: int = 8000,
    ) -> Any:
        attempts = self.max_retries + 1
        last_error = "unknown"
        current = list(messages)
        for attempt in range(1, attempts + 1):
            try:
                content = self.chat(current, max_tokens=max_tokens)
            except LLMRetryableError as exc:
                last_error = str(exc)
                if attempt >= attempts:
                    break
                time.sleep(min(2 ** (attempt - 1), 8))
                continue
            try:
                return validate(extract_json(content))
            except (ValueError, LLMValidationError) as exc:
                last_error = str(exc)
                if attempt >= attempts:
                    break
                current.append({"role": "assistant", "content": content})
                current.append(
                    {
                        "role": "user",
                        "content": (
                            "The previous response failed validation: "
                            f"{last_error}. Return only valid JSON that covers every "
                            "index exactly once."
                        ),
                    }
                )
        raise LLMValidationError(f"{stage} gagal setelah {attempts} percobaan: {last_error}")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text") if isinstance(item, dict) else item) for item in content
        )
    return str(content or "")


def extract_json(text: str) -> Any:
    import json

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
    if not starts:
        raise ValueError("respons bukan JSON")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end <= start:
        raise ValueError("JSON tidak lengkap")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON tidak valid: {exc}") from exc


def validate_response(
    payload: Any,
    n_cards: int,
    negative_audit_indices: set[int],
) -> list[dict[str, Any]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("judgments"), list):
        raise LLMValidationError("respons harus objek dengan list judgments")
    rows = payload["judgments"]
    if len(rows) > n_cards:
        raise LLMValidationError(f"jumlah judgment {len(rows)} melebihi {n_cards} kartu")
    result: list[dict[str, Any] | None] = [None] * n_cards
    seen: set[int] = set()
    for item in rows:
        if not isinstance(item, dict):
            raise LLMValidationError("setiap judgment harus objek")
        index = item.get("i")
        relevance = item.get("r")
        if not isinstance(index, int) or isinstance(index, bool):
            raise LLMValidationError("indeks i harus integer")
        if index < 0 or index >= n_cards:
            raise LLMValidationError(f"indeks di luar batch: {index}")
        if index in seen:
            raise LLMValidationError(f"indeks duplikat: {index}")
        if not isinstance(relevance, int) or isinstance(relevance, bool) or relevance not in (0, 1):
            raise LLMValidationError(f"r harus 0 atau 1 pada indeks {index}")
        reason = str(item.get("reason") or "").strip()
        if relevance == 1 and not reason:
            raise LLMValidationError(f"judgment positif tanpa alasan: {index}")
        if relevance == 0 and index in negative_audit_indices and not reason:
            raise LLMValidationError(f"audit negatif tanpa alasan: {index}")
        seen.add(index)
        result[index] = {"i": index, "r": relevance, "reason": reason}
    missing = [index for index in range(n_cards) if index not in seen]
    if missing:
        raise MissingJudgmentsError(
            f"judgment hilang untuk {len(missing)} indeks: {missing[:10]}"
        )
    return [row for row in result if row is not None]


def annotate_batch(
    spec: SemanticSpec,
    cards: list[dict[str, Any]],
    *,
    batch_index: int,
    client: LLMClient,
    checkpoint: BatchCheckpoint,
    audit_path: Path | str | None,
    prompt_version: str = PROMPT_VERSION,
    max_tokens: int = 8000,
) -> dict[str, Any]:
    from benchmarks.v05.context import negative_audit_indices

    audit_indices = negative_audit_indices(cards, spec)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_user_message(spec, cards, batch_index=batch_index),
        },
    ]
    card_codes = [str(card.get("cardCode") or "") for card in cards]
    key = content_key(
        messages,
        model=client.model,
        temperature=client.temperature,
    )
    cached = checkpoint.load(
        spec.spec_id,
        key,
        card_codes=card_codes,
        negative_audit_indices=set(audit_indices),
        model=client.model,
        temperature=client.temperature,
    )
    if cached is not None:
        return {**cached, "cached": True}

    judgments = client.chat_json(
        messages,
        lambda payload: validate_response(payload, len(cards), set(audit_indices)),
        stage=f"annotate:{spec.spec_id}:batch-{batch_index}",
        max_tokens=max_tokens,
    )
    data = {
        "key": key,
        "contract": ANNOTATION_CONTRACT,
        "prompt_version": prompt_version,
        "model": client.model,
        "temperature": float(client.temperature),
        "spec_id": spec.spec_id,
        "pair_id": spec.pair_id,
        "batch_index": batch_index,
        "card_codes": card_codes,
        "negative_audit_indices": audit_indices,
        "judgments": judgments,
    }
    checkpoint.save(spec.spec_id, key, data)
    if audit_path is not None:
        append_audit(audit_path, data)
    return {**data, "cached": False}


def annotate_semantic(
    specs: list[SemanticSpec] | tuple[SemanticSpec, ...],
    corpus: Any,
    client: LLMClient,
    *,
    checkpoint: BatchCheckpoint,
    batch_size: int,
    max_workers: int = MAX_WORKERS,
    audit_path: Path | str | None = None,
    prompt_version: str = PROMPT_VERSION,
    progress: Any | None = None,
) -> dict[str, dict[str, Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size harus positif")
    workers = max(1, min(int(max_workers), MAX_WORKERS))
    cards = list(corpus.cards)
    tasks: list[tuple[SemanticSpec, int, list[dict[str, Any]]]] = []
    for spec in specs:
        for start in range(0, len(cards), batch_size):
            tasks.append((spec, start // batch_size, cards[start : start + batch_size]))

    results: dict[str, dict[int, dict[str, Any]]] = {spec.spec_id: {} for spec in specs}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                annotate_batch,
                spec,
                batch,
                batch_index=index,
                client=client,
                checkpoint=checkpoint,
                audit_path=audit_path,
                prompt_version=prompt_version,
            ): (spec, index)
            for spec, index, batch in tasks
        }
        for future in as_completed(futures):
            spec, index = futures[future]
            try:
                results[spec.spec_id][index] = future.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{spec.spec_id}:batch-{index}: {exc}")
            if progress is not None:
                progress.update(1)
    if failures:
        raise LLMValidationError(
            f"{len(failures)} batch gagal; checkpoint batch gagal tidak disimpan: "
            + "; ".join(failures[:5])
        )

    assembled: dict[str, dict[str, Any]] = {}
    audit_dir = Path(audit_path).parent if audit_path is not None else None
    for spec in specs:
        spec_batches = results[spec.spec_id]
        labels: list[dict[str, Any]] = []
        assessed = 0
        cached_batches = 0
        audit_size = 0
        audit_rows: list[dict[str, Any]] = []
        for index in sorted(spec_batches):
            batch = spec_batches[index]
            if batch.get("cached"):
                cached_batches += 1
            audit_size += len(batch.get("negative_audit_indices") or [])
            codes = batch.get("card_codes") or []
            assessed += len(codes)
            for row in batch.get("judgments") or []:
                card_index = int(row["i"])
                code = str(codes[card_index])
                audit_rows.append(
                    {
                        "spec_id": spec.spec_id,
                        "batch_index": index,
                        "i": card_index,
                        "card_code": code,
                        "r": row.get("r"),
                        "reason": row.get("reason") or "",
                    }
                )
                if row.get("r") != 1:
                    continue
                labels.append(
                    label(
                        code,
                        method="llm_annotation",
                        evidence={
                            "reason": row.get("reason") or "",
                            "batch_index": index,
                            "prompt_version": prompt_version,
                        },
                        confidence="medium",
                    )
                )
        if audit_dir is not None:
            audit_dir.mkdir(parents=True, exist_ok=True)
            target = audit_dir / f"{spec.spec_id}_judgments.jsonl"
            target.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in audit_rows) + "\n",
                encoding="utf-8",
            )
        assembled[spec.spec_id] = {
            "spec": spec,
            "labels": labels,
            "assessed_cards": assessed,
            "positive": len(labels),
            "negative": assessed - len(labels),
            "batches": len(spec_batches),
            "cached_batches": cached_batches,
            "batch_size": batch_size,
            "negative_audit_size": audit_size,
            "model": client.model,
            "temperature": float(client.temperature),
            "prompt_version": prompt_version,
        }
    return assembled


def pilot_sample(
    corpus: Any,
    *,
    pilot_cards: int = 420,
    seed: int = 13,
) -> list[dict[str, Any]]:
    """Sampel pilot deterministik, sama untuk setiap ukuran batch."""
    cards = list(corpus.cards)
    rng = random.Random(seed)
    sample = rng.sample(cards, min(max(1, int(pilot_cards)), len(cards)))
    sample.sort(key=lambda card: str(card.get("cardCode") or ""))
    return sample


def run_pilot(
    specs: list[SemanticSpec] | tuple[SemanticSpec, ...],
    corpus: Any,
    client: LLMClient,
    *,
    root: Path | str,
    batch_sizes: tuple[int, ...] = (70, 100, 140),
    max_workers: int = MAX_WORKERS,
    pilot_cards: int = 420,
    seed: int = 13,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any]:
    """Pilot dengan sampel kartu identik untuk setiap ukuran batch.

    Checkpoint dan audit dipisah per ukuran batch dan dari full annotation.
    Pemilihan batch size tidak dilakukan otomatis; hasilnya untuk review manusia.
    """
    sample = pilot_sample(corpus, pilot_cards=pilot_cards, seed=seed)

    class _PilotCorpus:
        pass

    pilot = _PilotCorpus()
    pilot.cards = sample
    root_path = Path(root)
    by_code = {str(card.get("cardCode") or ""): card for card in sample}
    judgments_by_size: dict[int, dict[tuple[str, str], dict[str, Any]]] = {}
    configs: list[dict[str, Any]] = []

    for batch_size in batch_sizes:
        checkpoint_dir = root_path / "checkpoints" / f"b{batch_size}"
        audit_dir = root_path / "audit" / f"b{batch_size}"
        audit_path = audit_dir / "batches.jsonl"
        started = time.perf_counter()
        result = annotate_semantic(
            specs,
            pilot,
            client,
            checkpoint=BatchCheckpoint(checkpoint_dir),
            batch_size=batch_size,
            max_workers=max_workers,
            audit_path=audit_path,
            prompt_version=prompt_version,
        )
        elapsed = time.perf_counter() - started
        requests = sum(item["batches"] - item["cached_batches"] for item in result.values())
        positive = sum(item["positive"] for item in result.values())
        cached = sum(item["cached_batches"] for item in result.values())
        configs.append(
            {
                "batch_size": batch_size,
                "specs": len(result),
                "cards": sum(item["assessed_cards"] for item in result.values()),
                "requests": requests,
                "positive": positive,
                "cached_batches": cached,
                "elapsed_seconds": round(elapsed, 3),
                "checkpoint_dir": str(checkpoint_dir),
                "audit_dir": str(audit_dir),
            }
        )
        rows: dict[tuple[str, str], dict[str, Any]] = {}
        for spec in specs:
            path = audit_dir / f"{spec.spec_id}_judgments.jsonl"
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (spec.spec_id, str(row.get("card_code") or ""))
                rows[key] = {"r": int(row.get("r") or 0), "reason": row.get("reason") or ""}
        judgments_by_size[int(batch_size)] = rows

    keys = sorted({key for rows in judgments_by_size.values() for key in rows})
    comparison: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    sizes = [int(size) for size in batch_sizes]
    for query_id, code in keys:
        values = {
            str(size): judgments_by_size.get(size, {}).get(
                (query_id, code), {"r": None, "reason": ""}
            )
            for size in sizes
        }
        card = by_code.get(code, {})
        row = {
            "query_id": query_id,
            "card_code": code,
            "name": card.get("name"),
            "text": card.get("descriptionRaw") or "",
            "level_up": card.get("levelupDescriptionRaw") or "",
            "judgments": values,
        }
        comparison.append(row)
        relevance = {value["r"] for value in values.values()}
        if len(relevance) > 1:
            disagreements.append(row)

    return {
        "seed": seed,
        "pilot_cards": len(sample),
        "sample_card_codes": [str(card.get("cardCode") or "") for card in sample],
        "batch_sizes": sizes,
        "configs": configs,
        "comparison": comparison,
        "disagreements": disagreements,
        "changed_cards": len(disagreements),
        "compared_cards": len(comparison),
    }
