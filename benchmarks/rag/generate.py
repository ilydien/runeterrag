"""Generate jawaban untuk request benchmark lewat endpoint OpenAI-compatible.

Mendukung Ollama, llama.cpp server, vLLM, maupun API hosted, karena semuanya
memakai bentuk ``/v1/chat/completions``.

Contoh:
    python -m benchmarks.rag.generate \
        --requests benchmarks/rag/requests_v0.2.jsonl \
        --base-url http://localhost:11434/v1 \
        --model qwen2.5:3b-instruct \
        --output benchmarks/rag/answers_b2.jsonl

Mode kering (tanpa memanggil model):
    python -m benchmarks.rag.generate --dry-run --limit 1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import httpx

from src.common import config
from src.generation.prompt import PROMPT_VERSION, build_messages

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REQUESTS = ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl"
DEFAULT_OUTPUT = ROOT / "benchmarks" / "rag" / "answers.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def call_model(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> tuple[str, dict[str, Any]]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    response = httpx.post(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    data = response.json()
    content = data["choices"][0]["message"]["content"]
    return str(content).strip(), data.get("usage") or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate jawaban benchmark.")
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--base-url",
        default=config.LLM_BASE_URL,
        help="mis. http://localhost:11434/v1 untuk Ollama",
    )
    parser.add_argument("--model", default=config.LLM_MODEL or "qwen2.5:3b-instruct")
    parser.add_argument("--api-key", default=config.LLM_API_KEY or "local")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=config.LLM_TIMEOUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="lewati request yang sudah punya jawaban di file output",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="cetak prompt tanpa memanggil model",
    )
    args = parser.parse_args(argv)

    requests = read_jsonl(args.requests)
    if args.limit is not None:
        requests = requests[: max(0, args.limit)]
    if not requests:
        raise SystemExit(f"tidak ada request di {args.requests}")

    done: set[str] = set()
    if args.resume:
        done = {str(row.get("query_id")) for row in read_jsonl(args.output)}

    if args.dry_run:
        request = requests[0]
        messages = build_messages(request["query"], request.get("cards") or [])
        for message in messages:
            print(f"--- {message['role']}")
            print(message["content"])
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    written = 0
    with args.output.open(mode, encoding="utf-8") as handle:
        for index, request in enumerate(requests, start=1):
            query_id = str(request["query_id"])
            if query_id in done:
                continue
            messages = build_messages(request["query"], request.get("cards") or [])
            started = time.perf_counter()
            try:
                answer, usage = call_model(
                    messages,
                    base_url=args.base_url,
                    model=args.model,
                    api_key=args.api_key,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                )
                error = None
            except Exception as exc:  # noqa: BLE001 - dicatat per request
                answer = ""
                usage = {}
                error = str(exc)
            latency_ms = (time.perf_counter() - started) * 1000
            row = {
                "query_id": query_id,
                "category": request.get("category"),
                "split": request.get("split"),
                "answerable": request.get("answerable", True),
                "query": request["query"],
                "context_codes": request.get("context_codes") or [],
                "answer": answer,
                "error": error,
                "latency_ms": round(latency_ms, 1),
                "usage": usage,
                "model": args.model,
                "base_url": args.base_url,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "prompt_version": PROMPT_VERSION,
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            status = "ok" if not error else "ERROR"
            print(f"[{index}/{len(requests)}] {query_id} {status} {latency_ms:.0f}ms")

    print(f"wrote {written} answers to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
