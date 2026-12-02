"""Generate jawaban dengan transformers + PEFT (jalur yang sama untuk B2c/B3).

Dipakai untuk perbandingan yang adil: base model dan base+adapter dijalankan
di stack yang identik, kuantisasi identik, prompt identik, decoding identik.
Perbedaan satu-satunya adalah ada tidaknya adapter.

Contoh:
    .venv-train/bin/python -m benchmarks.rag.generate_peft \
        --output benchmarks/rag/answers_b2c.jsonl

    .venv-train/bin/python -m benchmarks.rag.generate_peft \
        --adapter benchmarks/rag/adapter \
        --output benchmarks/rag/answers_b3.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.generation.prompt import PROMPT_VERSION, build_messages

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REQUESTS = ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_model(model_name: str, adapter: Path | None, dtype: torch.dtype):
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant,
        device_map={"": 0},
        dtype=dtype,
        trust_remote_code=True,
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate dengan transformers + PEFT.")
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    requests = read_jsonl(args.requests)
    if args.limit is not None:
        requests = requests[: max(0, args.limit)]
    if not requests:
        raise SystemExit(f"tidak ada request di {args.requests}")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(args.model, args.adapter, dtype)

    done = set()
    if args.resume:
        done = {str(row.get("query_id")) for row in read_jsonl(args.output)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    written = 0
    with args.output.open(mode, encoding="utf-8") as handle:
        for index, request in enumerate(requests, start=1):
            query_id = str(request["query_id"])
            if query_id in done:
                continue
            messages = build_messages(request["query"], request.get("cards") or [])
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            started = time.perf_counter()
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = output[0][inputs["input_ids"].shape[-1] :]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            latency_ms = (time.perf_counter() - started) * 1000

            row = {
                "query_id": query_id,
                "category": request.get("category"),
                "split": request.get("split"),
                "answerable": request.get("answerable", True),
                "query": request["query"],
                "context_codes": request.get("context_codes") or [],
                "answer": answer,
                "error": None,
                "latency_ms": round(latency_ms, 1),
                "model": args.model,
                "adapter": str(args.adapter) if args.adapter else None,
                "quant": "nf4-4bit",
                "temperature": 0.0,
                "max_tokens": args.max_new_tokens,
                "prompt_version": PROMPT_VERSION,
                "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            print(f"[{index}/{len(requests)}] {query_id} {latency_ms:.0f}ms")

    print(f"wrote {written} answers to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
