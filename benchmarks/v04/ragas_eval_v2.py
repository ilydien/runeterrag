"""Evaluator RAGAS v2: exact contexts, hardened prompts, validation, trace.

Output berada di ``benchmarks/runs/v05/ragas_v2`` dan tidak menimpa artefak
evaluasi lama. Evaluator ini tidak menjalankan generation atau memanggil API
selain melalui RAGAS judge/embedding saat perintah evaluasi dijalankan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from openai import AsyncOpenAI

from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.run_config import RunConfig

from benchmarks.v04.embeddings import E5QueryEmbeddings
from benchmarks.v04.ragas_metrics import (
    TracedAnswerRelevancy,
    TracedFaithfulness,
)
from benchmarks.v04.ragas_prompts import (
    ANSWER_RELEVANCY_PROMPT_VERSION,
    NLI_PROMPT_VERSION,
    STATEMENT_PROMPT_VERSION,
    HardenedNLIStatementPrompt,
    HardenedResponseRelevancePrompt,
    HardenedStatementGeneratorPrompt,
)
from benchmarks.v04.ragas_trace import TraceCache, TraceWriter
from benchmarks.v04.ragas_validation import json_number
from src.common import config
from src.generation.context import CONTEXT_SCHEMA_VERSION, context_hash
from src.generation.prompt import PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUERIES = ROOT / "benchmarks" / "queries_v0.5.jsonl"
DEFAULT_DATASET_VERSION = "v0.5"
DEFAULT_INPUT = (
    ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2" / "generation_hybrid.jsonl"
)
DEFAULT_ROOT = ROOT / "benchmarks" / "runs" / "v05" / "ragas_v2"
EVALUATOR_VERSION = "ragas-v2"
STRICTNESS = 3
REQUIRED_GENERATION_FIELDS = (
    "retrieved_card_codes",
    "generation_card_codes",
    "generation_contexts",
    "generation_messages",
    "context_count",
    "context_hash",
    "context_schema_version",
    "generation_prompt_version",
    "response_status",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def git_value(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def is_legacy_generation(row: dict[str, Any]) -> bool:
    return any(field not in row for field in REQUIRED_GENERATION_FIELDS)


def validate_generation_row(row: dict[str, Any]) -> None:
    missing = [field for field in REQUIRED_GENERATION_FIELDS if field not in row]
    if missing:
        raise SystemExit(
            f"{row.get('query_id')}: generation legacy/tidak lengkap; field hilang: {missing}. "
            "RAGAS v2 tidak merekonstruksi exact context."
        )
    if row["context_schema_version"] != CONTEXT_SCHEMA_VERSION:
        raise SystemExit(
            f"{row.get('query_id')}: context schema {row['context_schema_version']} "
            f"!= {CONTEXT_SCHEMA_VERSION}"
        )
    if list(row["retrieved_card_codes"]) != list(row["generation_card_codes"]):
        raise SystemExit(
            f"{row.get('query_id')}: retrieved_card_codes != generation_card_codes"
        )
    contexts = list(row["generation_contexts"])
    if int(row["context_count"]) != len(row["generation_card_codes"]):
        raise SystemExit(
            f"{row.get('query_id')}: context_count != jumlah generation_card_codes"
        )
    expected_hash = context_hash(
        contexts, relation_evidence=row.get("relation_evidence") or []
    )
    if expected_hash != row["context_hash"]:
        raise SystemExit(
            f"{row.get('query_id')}: context_hash mismatch; evaluasi dibatalkan"
        )


def load_generation(
    path: Path,
    *,
    query_ids: set[str] | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(
            f"Generation v2 belum ada: {path}\n"
            "Jalankan generation v2 lebih dulu; jangan memakai artefak legacy."
        )
    rows = read_jsonl(path)
    if query_ids:
        rows = [row for row in rows if str(row.get("query_id")) in query_ids]
    if split:
        rows = [row for row in rows if row.get("split") == split]
    if limit is not None:
        rows = rows[: max(0, limit)]
    if not rows:
        raise SystemExit("Tidak ada generation v2 untuk dievaluasi.")
    for row in rows:
        if is_legacy_generation(row):
            raise SystemExit(
                f"{row.get('query_id')}: artefak legacy tanpa exact generation context. "
                "Gunakan generation v2, bukan rekonstruksi context."
            )
        validate_generation_row(row)
    return rows


def summary_from_frame(frame: pd.DataFrame) -> dict[str, Any]:
    result: dict[str, Any] = {"n": int(len(frame))}
    for metric in ("faithfulness", "answer_relevancy"):
        if metric not in frame:
            continue
        values = pd.to_numeric(frame[metric], errors="coerce")
        result[metric] = {
            "mean": json_number(values.mean()),
            "std": json_number(values.std()),
            "median": json_number(values.median()),
            "min": json_number(values.min()),
            "max": json_number(values.max()),
            "valid": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
        }
    return result


def grouped(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame:
        return {}
    return {
        str(key): summary_from_frame(group)
        for key, group in frame.groupby(column, dropna=False)
    }


def cache_config() -> dict[str, Any]:
    return {
        "cache_schema": "ragas-cache-v2",
        "evaluator_version": EVALUATOR_VERSION,
        "ragas_version": __import__("ragas").__version__,
        "judge_model": config.JUDGE_LLM_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "strictness": STRICTNESS,
        "statement_prompt_version": STATEMENT_PROMPT_VERSION,
        "entailment_prompt_version": NLI_PROMPT_VERSION,
        "answer_relevancy_prompt_version": ANSWER_RELEVANCY_PROMPT_VERSION,
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
    }


def cache_namespace(config_payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        config_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def prepare_cache(cache_dir: Path, config_payload: dict[str, Any]) -> Path:
    namespace = cache_namespace(config_payload)
    path = cache_dir / namespace
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "cache_manifest.json"
    if manifest.exists():
        current = json.loads(manifest.read_text(encoding="utf-8"))
        if current.get("config") != config_payload:
            raise SystemExit(
                f"Cache config mismatch di {path}; gunakan cache directory baru."
            )
    else:
        manifest.write_text(
            json.dumps(
                {"config": config_payload, "created_at": datetime.now(UTC).isoformat()},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return path


def build_metadata(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        question = str(row.get("question") or "").strip()
        if question in result:
            raise SystemExit(f"Pertanyaan duplikat tidak bisa dipetakan ke query_id: {question}")
        result[question] = {
            "query_id": row.get("query_id"),
            "category": row.get("category"),
            "split": row.get("split"),
            "context_hash": row.get("context_hash"),
            "retrieved_count": len(row.get("retrieved_card_codes") or []),
            "supplied_count": len(row.get("generation_card_codes") or []),
            "response_status": row.get("response_status"),
        }
    return result


def write_manifest(
    path: Path,
    *,
    input_path: Path,
    root: Path,
    cache_path: Path,
    config_payload: dict[str, Any],
    n: int,
    dataset_path: Path,
    dataset_version: str,
) -> None:
    manifest = {
        "evaluator_version": EVALUATOR_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_dirty": bool(git_value("status", "--porcelain")),
        "dataset_version": dataset_version,
        "dataset_path": str(dataset_path),
        "dataset_hash": sha256_file(dataset_path),
        "ragas_version": __import__("ragas").__version__,
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
        "generation_prompt_version": PROMPT_VERSION,
        "faithfulness_extraction_prompt_version": STATEMENT_PROMPT_VERSION,
        "entailment_prompt_version": NLI_PROMPT_VERSION,
        "answer_relevancy_prompt_version": ANSWER_RELEVANCY_PROMPT_VERSION,
        "judge_model": config.JUDGE_LLM_MODEL,
        "judge_base_url": config.JUDGE_LLM_BASE_URL,
        "judge_temperature": config.API_LLM_TEMPERATURE,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_device": config.RAGAS_EMBEDDING_DEVICE,
        "answer_relevancy_strictness": STRICTNESS,
        "retrieval_top_k": 10,
        "evaluator": "hardened RAGAS prompts + output validation (not vanilla)",
        "input": str(input_path),
        "output_root": str(root),
        "cache_namespace": cache_path.name,
        "cache_config": config_payload,
        "n": n,
    }
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAGAS v2 generation evaluation.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--query-id", action="append", default=None)
    parser.add_argument("--split", choices=("development", "evaluation"), default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    rows = load_generation(
        args.input,
        query_ids=set(args.query_id) if args.query_id else None,
        split=args.split,
        limit=args.limit,
    )
    if not config.JUDGE_LLM_API_KEY or not config.JUDGE_LLM_MODEL:
        raise SystemExit("JUDGE_LLM_API_KEY/JUDGE_LLM_MODEL belum diisi.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA tidak tersedia untuk embedding RAGAS v2.")

    args.root.mkdir(parents=True, exist_ok=True)
    results_path = args.root / "ragas_results.json"
    per_query_path = args.root / "ragas_per_query.jsonl"
    traces_path = args.root / "ragas_traces.jsonl"
    manifest_path = args.root / "manifest.json"
    cache_root = args.root / "ragas_cache"
    if args.overwrite:
        for path in (results_path, per_query_path, traces_path):
            path.unlink(missing_ok=True)
    config_payload = cache_config()
    cache_path = prepare_cache(cache_root, config_payload)
    write_manifest(
        manifest_path,
        input_path=args.input,
        root=args.root,
        cache_path=cache_path,
        config_payload=config_payload,
        n=len(rows),
        dataset_path=args.queries,
        dataset_version=args.dataset_version,
    )

    metadata_by_question = build_metadata(rows)
    dataset_rows = [
        {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": row["generation_contexts"],
        }
        for row in rows
    ]
    headers = {
        "User-Agent": "RuneTerraG/0.1 (ragas-v2-judge)",
        "x-opencode-session": config.JUDGE_LLM_SESSION_ID,
    }
    judge_client = AsyncOpenAI(
        api_key=config.JUDGE_LLM_API_KEY,
        base_url=config.JUDGE_LLM_BASE_URL,
        timeout=config.JUDGE_LLM_TIMEOUT,
        default_headers=headers,
    )
    embedder = E5QueryEmbeddings(
        config.RAGAS_EMBEDDING_MODEL,
        device=config.RAGAS_EMBEDDING_DEVICE,
        batch_size=config.RAGAS_EMBEDDING_BATCH_SIZE,
    )
    if not embedder.resolved_device.startswith("cuda"):
        raise SystemExit(
            f"Embedding RAGAS v2 tidak di GPU: {embedder.resolved_device!r}"
        )
    trace_cache = TraceCache(str(cache_path))
    trace_writer = TraceWriter(traces_path)
    judge = llm_factory(
        config.JUDGE_LLM_MODEL,
        provider="openai",
        client=judge_client,
        cache=trace_cache,
    )
    shared_metadata = {
        "judge_model": config.JUDGE_LLM_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "ragas_version": __import__("ragas").__version__,
        "evaluator_version": EVALUATOR_VERSION,
        "strictness": STRICTNESS,
        "statement_prompt_version": STATEMENT_PROMPT_VERSION,
        "entailment_prompt_version": NLI_PROMPT_VERSION,
        "answer_relevancy_prompt_version": ANSWER_RELEVANCY_PROMPT_VERSION,
        "context_schema_version": CONTEXT_SCHEMA_VERSION,
    }
    metrics = [
        TracedFaithfulness(
            llm=judge,
            statement_generator_prompt=HardenedStatementGeneratorPrompt(),
            nli_statements_prompt=HardenedNLIStatementPrompt(),
            trace_writer=trace_writer,
            trace_cache=trace_cache,
            metadata_by_question=metadata_by_question,
            shared_metadata=shared_metadata,
        ),
        TracedAnswerRelevancy(
            llm=judge,
            embeddings=LangchainEmbeddingsWrapper(embedder),
            question_generation=HardenedResponseRelevancePrompt(),
            strictness=STRICTNESS,
            trace_writer=trace_writer,
            trace_cache=trace_cache,
            metadata_by_question=metadata_by_question,
            shared_metadata=shared_metadata,
        ),
    ]
    dataset = EvaluationDataset.from_list(dataset_rows)
    print(
        f"RAGAS v2 n={len(rows)} judge={config.JUDGE_LLM_MODEL} "
        f"embedding={config.EMBEDDING_MODEL} device={embedder.resolved_device}"
    )
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=RunConfig(
            max_workers=args.max_workers,
            timeout=args.timeout,
            max_retries=args.max_retries,
        ),
        raise_exceptions=False,
        show_progress=True,
    )
    frame = result.to_pandas()
    metadata = [metadata_by_question[question] for question in frame["user_input"]]
    meta_frame = pd.DataFrame(metadata)
    frame = pd.concat([meta_frame.reset_index(drop=True), frame.reset_index(drop=True)], axis=1)
    for metric in ("faithfulness", "answer_relevancy"):
        if metric in frame:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    scores = []
    for row in frame.to_dict(orient="records"):
        scores.append(
            {
                key: json_number(value)
                if key in ("faithfulness", "answer_relevancy")
                else value
                for key, value in row.items()
            }
        )
    summary = {
        **summary_from_frame(frame),
        "judge_model": config.JUDGE_LLM_MODEL,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedding_device": embedder.resolved_device,
        "evaluator_version": EVALUATOR_VERSION,
        "strictness": STRICTNESS,
        "by_category": grouped(frame, "category"),
        "by_split": grouped(frame, "split"),
        "by_response_status": grouped(frame, "response_status"),
    }
    results_path.write_text(
        json.dumps(
            {"summary": summary, "scores": scores},
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with per_query_path.open("w", encoding="utf-8") as handle:
        for row in scores:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results: {results_path}")
    print(f"traces: {traces_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
