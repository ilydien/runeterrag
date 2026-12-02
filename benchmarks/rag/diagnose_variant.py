"""Diagnostik mengapa model salah memilih varian kartu pada relasi level-up.

Lima kondisi diuji pada query ``level 2 dari X`` yang sama:

0. ``baseline``   : konteks asli (target dan kartu dasar bernama sama)
1. ``target_only``: konteks hanya berisi kartu target
2. ``marker``     : konteks asli + penanda ``variant=level2`` / ``variant=base``
3. ``reversed``   : urutan konteks dibalik (kartu dasar lebih dulu)
4. ``ask_code``   : konteks asli, pertanyaan diminta menjawab kode saja

Kalau ``target_only`` dan ``marker`` berhasil sementara ``baseline`` gagal,
masalahnya ada di disambiguasi konteks, bukan kapasitas model.

Contoh:
    .venv-train/bin/python -m benchmarks.rag.diagnose_variant \
        --adapter benchmarks/rag/adapter \
        --output benchmarks/rag/diagnose_b3.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from benchmarks.rag.generate_peft import load_model, read_jsonl
from src.generation.prompt import PROMPT_VERSION, build_messages
from src.generation.variants import annotate_cards

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
CODE_RE = re.compile(r"\b(\d{2}[A-Z]{2}\d{3}(?:T\d+)?)\b")
REL_RE = re.compile(r"(level\s*2|level\s*dua)", re.IGNORECASE)


def load_requests(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    selected = []
    for row in rows:
        if row.get("category") != "associated_relation":
            continue
        if not row["query"].strip().lower().startswith("level 2"):
            continue
        selected.append(row)
    return selected


def role_codes(request: dict[str, Any]) -> tuple[str | None, str | None]:
    target = None
    seed = None
    for item in request.get("required_evidence") or []:
        role = item.get("role")
        if role == "levels_into":
            target = item["card_code"]
        elif role == "seed":
            seed = item["card_code"]
    return target, seed


def card_by_code(request: dict[str, Any], code: str | None) -> dict[str, Any] | None:
    if not code:
        return None
    for card in request.get("cards") or []:
        if card.get("cardCode") == code:
            return dict(card)
    return None


def build_variants(
    request: dict[str, Any],
    edges: list[dict[str, Any]],
) -> dict[str, tuple[str, list[dict[str, Any]]]]:
    target, seed = role_codes(request)
    cards = [dict(card) for card in request.get("cards") or []]
    base_query = request["query"]
    variants: dict[str, tuple[str, list[dict[str, Any]]]] = {
        "baseline": (base_query, cards),
    }

    target_card = card_by_code(request, target)
    if target_card is not None:
        variants["target_only"] = (base_query, [target_card])

    # Penanda dari graph: bisa dihasilkan sistem tanpa tahu jawaban.
    variants["marker_graph"] = (base_query, annotate_cards(cards, edges))

    # Batas atas: penanda dari required_evidence (memakai informasi gold).
    marked_gold = []
    for card in cards:
        payload = dict(card)
        if payload.get("cardCode") == target:
            payload["variant"] = "level2"
        elif payload.get("cardCode") == seed:
            payload["variant"] = "base"
        marked_gold.append(payload)
    variants["marker_gold"] = (base_query, marked_gold)
    variants["reversed"] = (base_query, list(reversed(cards)))
    # Sel keempat: penanda graph pada urutan terbalik, untuk memisahkan
    # efek penanda dari efek posisi.
    variants["marker_reversed"] = (
        base_query,
        annotate_cards(list(reversed(cards)), edges),
    )

    name = (target_card or {}).get("name") or base_query.split("dari", 1)[-1].strip()
    variants["ask_code"] = (
        f"Kode kartu mana yang merupakan level 2 dari {name}? Jawab dengan satu cardCode.",
        cards,
    )
    return variants


def classify(answer: str, target: str) -> str:
    cited = set(CODE_RE.findall(answer or ""))
    lowered = (answer or "").lower()
    refusal = any(
        marker in lowered
        for marker in ("bukti tidak cukup", "tidak cukup", "tidak ada kartu")
    ) or not lowered.strip()
    if target in cited:
        match = re.search(re.escape(target), answer)
        window = answer[max(0, match.start() - 90) : match.start()] if match else ""
        return "correct" if REL_RE.search(window) else "correct_listed"
    if refusal:
        return "refusal"
    if cited:
        return "wrong_card"
    return "no_answer"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnostik pemilihan varian.")
    parser.add_argument(
        "--requests",
        type=Path,
        default=ROOT / "benchmarks" / "rag" / "requests_v0.2.jsonl",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--edges", type=Path, default=PROCESSED / "edges.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    edges = read_jsonl(args.edges)
    requests = load_requests(args.requests)
    if not requests:
        raise SystemExit("tidak ada query level 2 di requests")

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(args.model, args.adapter, dtype)

    rows: list[dict[str, Any]] = []
    for index, request in enumerate(requests, start=1):
        target, _seed = role_codes(request)
        if not target:
            continue
        variants = build_variants(request, edges)
        for name, (query, cards) in variants.items():
            messages = build_messages(query, cards)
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
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = output[0][inputs["input_ids"].shape[-1] :]
            answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            rows.append(
                {
                    "query_id": request["query_id"],
                    "query": request["query"],
                    "variant_test": name,
                    "target": target,
                    "answer": answer,
                    "label": classify(answer, target),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "prompt_version": PROMPT_VERSION,
                }
            )
        print(f"[{index}/{len(requests)}] {request['query_id']} selesai")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\nringkasan per kondisi")
    for name in (
        "baseline",
        "target_only",
        "marker_graph",
        "marker_gold",
        "reversed",
        "marker_reversed",
        "ask_code",
    ):
        subset = [row for row in rows if row["variant_test"] == name]
        counts: dict[str, int] = {}
        for row in subset:
            counts[row["label"]] = counts.get(row["label"], 0) + 1
        total = len(subset) or 1
        print(f"  {name:12s} n={len(subset):2d} " + " ".join(
            f"{key}={value}/{total}" for key, value in sorted(counts.items())
        ))
    print(f"\nresults: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
