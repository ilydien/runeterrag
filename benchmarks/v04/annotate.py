"""Anotasi relevansi benchmark v0.4.

Kategori objektif memakai implementasi aturan independen dari retriever.
Kategori semantic dan mixed memakai LLM dengan batch, checkpoint, dan validasi
kelengkapan. Kandidat yang gagal dinilai tidak pernah dianggap non-relevan.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from benchmarks.v04.corpus import Corpus, matches_filters
from benchmarks.v04.llm import Checkpoint, LLMClient, LLMError
from benchmarks.v04.schema import label
from benchmarks.v04.specs import QuerySpec

try:
    from tqdm import tqdm
except ImportError:  # noqa: BLE001 - tests can still run without notebook extras
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(kwargs.get("total", 0))

RULE_CATEGORIES = {"entity_lookup", "structured_filter", "relational", "multi_hop"}
LLM_CATEGORIES = {"semantic", "mixed"}
DEFAULT_BATCH_SIZE = 100
DEFAULT_MAX_WORKERS = 8


class AnnotationError(RuntimeError):
    pass


def _dedupe_labels(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for item in labels:
        code = str(item.get("card_code") or "")
        if code and code not in result:
            result[code] = item
    return [result[code] for code in sorted(result)]


def _entity_labels(spec: QuerySpec, corpus: Corpus) -> list[dict[str, Any]]:
    name = str(spec.filters.get("name") or "").strip()
    if not name:
        return []
    constraints = dict(spec.filters)
    constraints.pop("name", None)
    set_display = (spec.evidence or {}).get("constraints", {}).get("set_display")
    codes = []
    for code in corpus.name_codes(name):
        card = corpus.card(code)
        if constraints and not matches_filters(card, constraints):
            continue
        if set_display and card.get("setDisplayName") != set_display:
            continue
        codes.append(code)
    return [
        label(
            code,
            method="deterministic_rule",
            evidence={"field": "name", "value": name, "constraints": constraints},
        )
        for code in sorted(set(codes))
    ]


def _relational_labels(spec: QuerySpec, corpus: Corpus) -> list[dict[str, Any]]:
    source = str((spec.relation or {}).get("source") or "")
    role = str((spec.relation or {}).get("role") or "")
    if not source or not role:
        return []
    if role == "REFERENCES_IN":
        targets = corpus.references_to(source)
        method = "markup_reference"
    else:
        targets = corpus.relation_targets(source, role)
        method = "associated_role"
    return [
        label(target, method=method, evidence={"source": source, "role": role})
        for target in sorted(set(targets))
    ]


def _multi_hop_labels(spec: QuerySpec, corpus: Corpus) -> list[dict[str, Any]]:
    source = str((spec.relation or {}).get("source") or "")
    path = str((spec.relation or {}).get("path") or "")
    if not source or not path:
        return []
    if path.startswith("assoc:") and path.endswith("->ref"):
        role = path.split(":", 1)[1].rsplit("->", 1)[0]
        targets: set[str] = set()
        for mid in corpus.relation_targets(source, role):
            targets.update(corpus.references_to(mid))
        method = "markup_reference"
    elif path == "ref->ref":
        targets = set()
        for mid in corpus.references_to(source):
            targets.update(corpus.references_to(mid))
        method = "markup_reference"
    elif path == "ref->assoc":
        targets = set()
        for mid in corpus.references_to(source):
            for edge in corpus.out_edges.get(mid, []):
                if edge.get("rel") == "ASSOCIATED_WITH":
                    target = str(edge.get("dstKey") or "")
                    if target:
                        targets.add(target)
        method = "associated_role"
    elif path == "assoc->assoc":
        targets = set()
        mids = corpus.relation_targets(source, "LEVELS_INTO") + corpus.relation_targets(source, "CHAMPION_SPELL")
        for mid in mids:
            for edge in corpus.out_edges.get(mid, []):
                if edge.get("rel") == "ASSOCIATED_WITH":
                    target = str(edge.get("dstKey") or "")
                    if target:
                        targets.add(target)
        method = "associated_role"
    else:
        return []
    return [
        label(target, method=method, evidence={"source": source, "path": path})
        for target in sorted(targets)
    ]


def rule_labels(spec: QuerySpec, corpus: Corpus) -> list[dict[str, Any]]:
    if spec.category == "entity_lookup":
        return _entity_labels(spec, corpus)
    if spec.category == "structured_filter":
        matched = corpus.filter_cards(spec.filters)
        return [
            label(
                str(card["cardCode"]),
                method="deterministic_rule",
                evidence={"filters": spec.filters},
            )
            for card in matched
        ]
    if spec.category == "relational":
        return _relational_labels(spec, corpus)
    if spec.category == "multi_hop":
        return _multi_hop_labels(spec, corpus)
    return []


def _card_payload(card: dict[str, Any], *, text_limit: int = 500) -> dict[str, Any]:
    return {
        "card_code": card.get("cardCode"),
        "name": card.get("name"),
        "type": card.get("type"),
        "regions": card.get("regions") or [],
        "cost": card.get("cost"),
        "keywords": card.get("keywords") or [],
        "text": (card.get("descriptionRaw") or "")[:text_limit],
        "level_up_text": (card.get("levelupDescriptionRaw") or "")[:text_limit],
    }


def _annotation_messages(spec: QuerySpec, cards: list[dict[str, Any]]) -> list[dict[str, str]]:
    system = """Anda anotator relevansi yang ketat untuk benchmark retrieval RuneTerraG.

Tugas: nilai setiap kartu pada batch apakah relevan dengan query dan relevance criteria.

Aturan:
- Nilai SETIAP card_code tepat satu kali. Jangan menghilangkan kartu.
- Relevan hanya jika kartu memenuhi relevance criteria, bukan karena judulnya mirip.
- Untuk efek semantik, nilainya berdasarkan efek yang benar-benar dilakukan kartu.
- Jangan memakai hasil retriever, popularitas kartu, atau tebakan.
- reason harus singkat dan dapat diperiksa.
- Kembalikan HANYA JSON array:
  [{"card_code": "...", "relevant": true|false, "reason": "..."}]
"""
    user = json.dumps(
        {
            "query": spec.query,
            "relevance_criteria": spec.relevance_criteria,
            "category": spec.category,
            "semantic_criterion": spec.semantic_criterion,
            "hard_filters": spec.hard_filters,
            "cards": [_card_payload(card) for card in cards],
        },
        ensure_ascii=False,
        indent=2,
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _validate_rows(payload: Any, expected_codes: list[str]) -> list[dict[str, Any]]:
    if not isinstance(payload, list):
        raise ValueError("respons harus JSON array")
    expected = set(expected_codes)
    seen: set[str] = set()
    rows = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("setiap item harus object")
        code = str(item.get("card_code") or "")
        if code not in expected:
            raise ValueError(f"card_code tidak dikenal: {code}")
        if code in seen:
            raise ValueError(f"card_code duplikat: {code}")
        seen.add(code)
        relevant = item.get("relevant")
        if not isinstance(relevant, bool):
            raise ValueError(f"relevant harus boolean untuk {code}")
        reason = str(item.get("reason") or "").strip()
        if not reason:
            raise ValueError(f"reason kosong untuk {code}")
        rows.append({"card_code": code, "relevant": relevant, "reason": reason})
    missing = expected - seen
    if missing:
        raise ValueError(f"card_code belum dinilai: {', '.join(sorted(missing))}")
    return rows


def _annotate_batch(
    spec: QuerySpec,
    cards: list[dict[str, Any]],
    client: LLMClient,
    checkpoint: Checkpoint,
    *,
    batch_index: int,
) -> list[dict[str, Any]]:
    codes = [str(card["cardCode"]) for card in cards]
    key = f"{spec.spec_id}/batch-{batch_index:03d}"
    cached = checkpoint.load("annotate", key)
    if cached is not None:
        try:
            return _validate_rows(cached.get("rows"), codes)
        except ValueError:
            pass
    payload = client.chat_json(
        _annotation_messages(spec, cards),
        lambda value: _validate_rows(value, codes),
        stage=f"annotate:{spec.spec_id}:batch-{batch_index}",
        max_tokens=6000,
    )
    rows = _validate_rows(payload, codes)
    checkpoint.save("annotate", key, {"spec_id": spec.spec_id, "batch": batch_index, "cards": codes, "rows": rows})
    return rows


def annotate_llm(
    spec: QuerySpec,
    corpus: Corpus,
    client: LLMClient,
    checkpoint: Checkpoint,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = DEFAULT_MAX_WORKERS,
    progress: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if spec.category == "mixed":
        candidates = corpus.filter_cards(spec.hard_filters)
        if not candidates:
            raise AnnotationError(f"{spec.spec_id}: tidak ada kandidat yang lolos hard filter")
        method = "structured_and_llm"
    else:
        candidates = list(corpus.cards)
        method = "llm_annotation"
    candidates = sorted(candidates, key=lambda card: str(card["cardCode"]))
    batches = [
        (start // batch_size, candidates[start : start + batch_size])
        for start in range(0, len(candidates), batch_size)
    ]
    batch_results: dict[int, list[dict[str, Any]]] = {}
    workers = max(1, min(int(max_workers), len(batches)))
    if workers == 1:
        for batch_index, batch in batches:
            batch_results[batch_index] = _annotate_batch(
                spec, batch, client, checkpoint, batch_index=batch_index
            )
            if progress is not None:
                progress.update(1)
    else:
        # Batch calls are independent. Bound concurrency to protect the API
        # from a burst of hundreds of requests; checkpoint writes are locked.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="qrels-llm") as pool:
            futures = {
                pool.submit(
                    _annotate_batch,
                    spec,
                    batch,
                    client,
                    checkpoint,
                    batch_index=batch_index,
                ): batch_index
                for batch_index, batch in batches
            }
            for future in as_completed(futures):
                batch_index = futures[future]
                # Propagate failures. Unfinished batches remain uncheckpointed
                # and will resume on the next notebook run.
                batch_results[batch_index] = future.result()
                if progress is not None:
                    progress.update(1)
                    progress.set_postfix_str(spec.spec_id, refresh=False)

    positive: list[dict[str, Any]] = []
    negative_sample: list[dict[str, Any]] = []
    assessed = 0
    for batch_index, _batch in batches:
        rows = batch_results[batch_index]
        assessed += len(rows)
        for row in rows:
            if row["relevant"]:
                positive.append(
                    label(
                        row["card_code"],
                        method=method,
                        evidence={
                            "reason": row["reason"],
                            "relevance_criteria": spec.relevance_criteria,
                            "semantic_criterion": spec.semantic_criterion,
                            "hard_filters": spec.hard_filters,
                        },
                        confidence="medium",
                        judgment_status="judged",
                    )
                )
            elif len(negative_sample) < 8:
                negative_sample.append(
                    {"card_code": row["card_code"], "reason": row["reason"]}
                )
    positive = _dedupe_labels(positive)
    if not positive:
        raise AnnotationError(f"{spec.spec_id}: tidak ada kartu relevan menurut LLM")
    stats = {
        "assessed_cards": assessed,
        "positive": len(positive),
        "negative_sample": negative_sample,
        "batch_size": batch_size,
        "candidate_scope": "all_cards" if spec.category == "semantic" else "hard_filter",
    }
    return positive, stats


def annotate_specs(
    specs: list[QuerySpec],
    corpus: Corpus,
    client: LLMClient | None,
    *,
    checkpoint: Checkpoint | None = None,
    enabled_llm: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> list[QuerySpec]:
    llm_rows = [spec for spec in specs if spec.category in LLM_CATEGORIES]
    if llm_rows and (not enabled_llm or client is None or not client.ready):
        raise AnnotationError(
            "anotasi semantic/mixed memerlukan LLM: isi CYPHER_LLM_API_KEY dan jalankan ulang"
        )
    checkpoint = checkpoint or Checkpoint()
    llm_specs = [spec for spec in specs if spec.category in LLM_CATEGORIES]
    total_batches = 0
    for spec in llm_specs:
        candidate_count = (
            len(corpus.filter_cards(spec.hard_filters))
            if spec.category == "mixed"
            else len(corpus.cards)
        )
        total_batches += (candidate_count + batch_size - 1) // batch_size

    progress = tqdm(total=total_batches, desc="Anotasi batch", unit="batch")
    try:
        for spec in specs:
            if spec.category in RULE_CATEGORIES:
                labels = rule_labels(spec, corpus)
                if not labels:
                    raise AnnotationError(f"{spec.spec_id}: label aturan kosong")
                spec.labels = labels
                spec.metadata["annotation_stats"] = {"method": spec.annotation_method, "positive": len(labels)}
                continue
            if spec.category not in LLM_CATEGORIES:
                raise AnnotationError(f"{spec.spec_id}: kategori tidak dikenal")
            progress.set_postfix_str(spec.spec_id, refresh=False)
            labels, stats = annotate_llm(
                spec,
                corpus,
                client,
                checkpoint,
                batch_size=batch_size,
                max_workers=max_workers,
                progress=progress,
            )
            spec.labels = labels
            spec.metadata["annotation_stats"] = stats
    finally:
        progress.close()
    return specs
