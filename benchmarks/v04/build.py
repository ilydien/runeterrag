"""Orkestrasi benchmark v0.4: generate, annotate, validate, export, analysis."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from benchmarks.v04.annotate import DEFAULT_MAX_WORKERS, annotate_specs
from benchmarks.v04.corpus import Corpus, load_corpus
from benchmarks.v04.generate import DRAFT_PATH, draft_records, paraphrase_specs, write_draft
from benchmarks.v04.llm import Checkpoint, LLMClient
from benchmarks.v04.schema import CATEGORIES, validate_dataset
from benchmarks.v04.specs import QuerySpec, build_specs

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmarks"
RESULTS = BENCH / "runs" / "v04"
ANNOTATED_PATH = RESULTS / "queries_annotated.jsonl"
OUTPUT_PATH = BENCH / "queries_v0.4.jsonl"


def records_to_specs(records: list[dict[str, Any]]) -> list[QuerySpec]:
    specs = []
    for record in records:
        annotation = record.get("annotation") or {}
        specs.append(
            QuerySpec(
                spec_id=str(record["query_id"]),
                category=str(record["category"]),
                query=str(record["query"]),
                relevance_criteria=str(record.get("relevance_criteria") or ""),
                annotation_method=str(annotation.get("method") or "deterministic_rule"),
                labels=list(record.get("silver_labels") or []),
                filters=dict(annotation.get("filters") or {}),
                relation=dict(annotation.get("relation") or {}),
                semantic_criterion=str(annotation.get("semantic_criterion") or ""),
                hard_filters=dict(annotation.get("hard_filters") or {}),
                evidence=dict(annotation.get("evidence") or {}),
                must_include=list(annotation.get("must_include") or []),
                metadata={k: v for k, v in annotation.items() if k not in {
                    "method", "filters", "hard_filters", "relation",
                    "semantic_criterion", "evidence", "must_include",
                }},
            )
        )
    return specs


def write_records(records: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def generate(
    *,
    corpus: Corpus | None = None,
    client: LLMClient | None = None,
    enabled_llm: bool = True,
    checkpoint: Checkpoint | None = None,
) -> list[dict[str, Any]]:
    corpus = corpus or load_corpus()
    client = client or LLMClient()
    if not client.ready:
        raise RuntimeError("LLM belum siap: isi CYPHER_LLM_API_KEY di .env")
    checkpoint = checkpoint or Checkpoint()
    specs = build_specs(corpus)
    specs = paraphrase_specs(
        specs,
        corpus,
        client,
        checkpoint=checkpoint,
        enabled_generation=enabled_llm,
    )
    records = draft_records(specs, client)
    write_draft(records)
    return records


def annotate(
    records: list[dict[str, Any]],
    *,
    corpus: Corpus | None = None,
    client: LLMClient | None = None,
    enabled_llm: bool = True,
    checkpoint: Checkpoint | None = None,
    batch_size: int = 70,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> list[dict[str, Any]]:
    corpus = corpus or load_corpus()
    client = client or LLMClient()
    if not client.ready:
        raise RuntimeError("LLM belum siap: isi CYPHER_LLM_API_KEY di .env")
    checkpoint = checkpoint or Checkpoint()
    specs = records_to_specs(records)
    annotated = annotate_specs(
        specs,
        corpus,
        client,
        checkpoint=checkpoint,
        enabled_llm=enabled_llm,
        batch_size=batch_size,
        max_workers=max_workers,
    )
    by_id = {spec.spec_id: spec for spec in annotated}
    for record in records:
        spec = by_id.get(str(record["query_id"]))
        if spec is None:
            continue
        record["query"] = spec.query
        record["relevance_criteria"] = spec.relevance_criteria
        record["silver_labels"] = spec.labels
        record["annotation"].update(spec.metadata)
        record["annotation"]["method"] = spec.annotation_method
        stats = spec.metadata.get("annotation_stats") or {}
        if stats.get("negative_sample"):
            record["annotation"]["negative_sample"] = stats["negative_sample"]
        record["query_status"] = "annotated" if spec.labels else "generated"
    write_records(records, ANNOTATED_PATH)
    return records


def assign_splits(records: list[dict[str, Any]]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("category"))].append(record)
    for category, rows in grouped.items():
        ordered = sorted(
            rows,
            key=lambda r: hashlib.sha256(str(r.get("query_id")).encode()).hexdigest(),
        )
        evaluation_count = max(1, round(len(ordered) * 0.30))
        evaluation = {str(r["query_id"]) for r in ordered[:evaluation_count]}
        for record in rows:
            record["split"] = "evaluation" if str(record["query_id"]) in evaluation else "development"


def export(
    records: list[dict[str, Any]],
    *,
    corpus: Corpus | None = None,
    output: Path | None = None,
) -> tuple[Path, list[str], list[str]]:
    corpus = corpus or load_corpus()
    assign_splits(records)
    errors, warnings = validate_dataset(records, corpus)
    if errors:
        raise ValueError("dataset tidak valid:\n- " + "\n- ".join(errors))
    path = output or OUTPUT_PATH
    write_records(records, path)
    return path, errors, warnings


def analysis(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, list[int]] = defaultdict(list)
    methods: Counter[str] = Counter()
    verification: Counter[str] = Counter()
    for record in records:
        labels = record.get("silver_labels") or []
        by_category[str(record.get("category"))].append(len(labels))
        for item in labels:
            methods[str(item.get("annotation_method"))] += 1
        verification[str((record.get("verification") or {}).get("status") or "unverified")] += 1

    def stats(values: list[int]) -> dict[str, float | int]:
        if not values:
            return {"n": 0, "min": 0, "median": 0, "max": 0, "mean": 0.0}
        return {
            "n": len(values),
            "min": min(values),
            "median": statistics.median(values),
            "max": max(values),
            "mean": round(statistics.mean(values), 2),
        }

    examples = []
    for category in CATEGORIES:
        record = next((r for r in records if r.get("category") == category), None)
        if not record:
            continue
        examples.append(
            {
                "category": category,
                "query_id": record.get("query_id"),
                "query": record.get("query"),
                "relevance_criteria": record.get("relevance_criteria"),
                "labels": [
                    {
                        "card_code": item.get("card_code"),
                        "method": item.get("annotation_method"),
                        "reason": (item.get("evidence") or {}).get("reason"),
                    }
                    for item in (record.get("silver_labels") or [])[:5]
                ],
            }
        )
    return {
        "total": len(records),
        "by_category": {c: len(by_category.get(c, [])) for c in CATEGORIES},
        "labels_per_query": stats([len(r.get("silver_labels") or []) for r in records]),
        "labels_per_category": {c: stats(by_category.get(c, [])) for c in CATEGORIES},
        "methods": dict(methods),
        "verification": dict(verification),
        "examples": examples,
    }
