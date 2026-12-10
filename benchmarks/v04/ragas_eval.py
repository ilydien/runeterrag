"""Evaluasi generation v0.4 dengan RAGAS.

Metrik:
- faithfulness: apakah klaim jawaban didukung retrieved_contexts
- answer_relevancy: seberapa relevan jawaban terhadap pertanyaan

Judge memakai API yang sama dengan retrieval/generation, tetapi model berbeda:
``JUDGE_LLM_MODEL`` (default ``gpt-6-luna``). Embedding Answer Relevancy
memakai model lokal yang sama dengan Qdrant, ``intfloat/multilingual-e5-large``,
di GPU (``RAGAS_EMBEDDING_DEVICE=cuda``).

Contoh:
    python -m benchmarks.v04.ragas_eval --limit 5
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from openai import AsyncOpenAI

from ragas import EvaluationDataset, evaluate
from ragas.cache import DiskCacheBackend
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas.run_config import RunConfig

from benchmarks.v04.embeddings import E5QueryEmbeddings
from src.common import config

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "benchmarks" / "runs" / "v04" / "generation_hybrid.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "runs" / "v04" / "ragas_results.json"
DEFAULT_PER_QUERY = ROOT / "benchmarks" / "runs" / "v04" / "ragas_per_query.jsonl"
DEFAULT_CACHE = ROOT / "benchmarks" / "runs" / "v04" / "ragas_cache"

METRICS = ("faithfulness", "answer_relevancy")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_rows(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    meta = []
    for record in records:
        question = str(record.get("question") or "").strip()
        answer = str(record.get("answer") or "").strip()
        contexts = [str(value) for value in (record.get("contexts") or []) if value]
        if not question or not answer:
            continue
        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
            }
        )
        meta.append(
            {
                "query_id": record.get("query_id"),
                "category": record.get("category"),
                "split": record.get("split"),
                "card_codes": record.get("card_codes") or [],
                "contexts_count": len(contexts),
            }
        )
    return rows, meta


def json_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def summary_from_frame(frame: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"n": int(len(frame))}
    for metric in METRICS:
        if metric not in frame:
            continue
        series = pd.to_numeric(frame[metric], errors="coerce")
        summary[metric] = {
            "mean": json_number(series.mean()),
            "std": json_number(series.std()),
            "median": json_number(series.median()),
            "min": json_number(series.min()),
            "max": json_number(series.max()),
            "valid": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
        }
    return summary


def grouped(frame: pd.DataFrame, column: str) -> dict[str, Any]:
    if column not in frame:
        return {}
    result: dict[str, Any] = {}
    for key, group in frame.groupby(column, dropna=False):
        result[str(key)] = summary_from_frame(group)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAGAS evaluation untuk generation v0.4.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--per-query", type=Path, default=DEFAULT_PER_QUERY)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--split", choices=("development", "evaluation"), default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-retries", type=int, default=3)
    args = parser.parse_args(argv)

    if not args.input.exists():
        raise SystemExit(
            f"Input belum ada: {args.input}\n"
            "Jalankan generation dulu: make generate-v04"
        )

    records = read_jsonl(args.input)
    if args.split:
        records = [record for record in records if record.get("split") == args.split]
    if args.limit is not None:
        records = records[: max(0, args.limit)]
    if not records:
        raise SystemExit("Tidak ada record generation untuk dievaluasi.")

    rows, meta = build_rows(records)
    if not rows:
        raise SystemExit("Semua record kosong: question/answer tidak lengkap.")

    if not config.JUDGE_LLM_API_KEY or not config.JUDGE_LLM_MODEL:
        raise SystemExit("JUDGE_LLM_API_KEY/JUDGE_LLM_MODEL belum diisi.")
    if not config.RAGAS_EMBEDDING_DEVICE.startswith("cuda"):
        raise SystemExit(
            "RAGAS_EMBEDDING_DEVICE harus bernilai cuda/cuda:0. "
            f"Sekarang: {config.RAGAS_EMBEDDING_DEVICE!r}"
        )
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA tidak tersedia untuk embedding RAGAS. Pasang PyTorch CUDA:\n"
            '  .venv/bin/pip install --force-reinstall "torch==2.14.1+cu130" '
            "--index-url https://download.pytorch.org/whl/cu130"
        )

    headers = {
        "User-Agent": "RuneTerraG/0.1 (ragas-judge)",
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
    model_device = embedder.resolved_device
    if not model_device.startswith("cuda"):
        raise SystemExit(
            f"Embedding RAGAS tidak berada di GPU: {model_device!r}"
        )
    dimension = embedder.embedding_dimension
    if dimension is not None and dimension != config.EMBEDDING_DIM:
        raise SystemExit(
            f"Dimensi embedding RAGAS {dimension} != EMBEDDING_DIM "
            f"{config.EMBEDDING_DIM}"
        )

    cache = DiskCacheBackend(cache_dir=str(args.cache_dir))
    judge = llm_factory(
        config.JUDGE_LLM_MODEL,
        provider="openai",
        client=judge_client,
        cache=cache,
    )
    embeddings = LangchainEmbeddingsWrapper(embedder)
    metrics = [
        Faithfulness(llm=judge),
        AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=1),
    ]

    dataset = EvaluationDataset.from_list(rows)
    print(
        f"RAGAS n={len(rows)} judge={config.JUDGE_LLM_MODEL} "
        f"embedding={config.RAGAS_EMBEDDING_MODEL} "
        f"device={model_device} gpu={torch.cuda.get_device_name(0)}"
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
    # Metadata mengikuti urutan record valid yang masuk ke EvaluationDataset.
    meta_frame = pd.DataFrame(meta[: len(frame)])
    frame = pd.concat([meta_frame.reset_index(drop=True), frame.reset_index(drop=True)], axis=1)

    summary = {
        "judge_model": config.JUDGE_LLM_MODEL,
        "embedding_model": config.RAGAS_EMBEDDING_MODEL,
        "embedding_device": model_device,
        "embedding_gpu": torch.cuda.get_device_name(0),
        "embedding_batch_size": config.RAGAS_EMBEDDING_BATCH_SIZE,
        "input": str(args.input),
        "n": int(len(frame)),
        **summary_from_frame(frame),
        "by_category": grouped(frame, "category"),
        "by_split": grouped(frame, "split"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "scores": frame.to_dict(orient="records")}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    args.per_query.parent.mkdir(parents=True, exist_ok=True)
    with args.per_query.open("w", encoding="utf-8") as handle:
        for row in frame.to_dict(orient="records"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results: {args.output}")
    print(f"per-query: {args.per_query}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
