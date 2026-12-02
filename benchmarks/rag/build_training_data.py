"""Bangun dataset QLoRA yang independen dari benchmark.

Aturan anti-kebocoran:

1. Tidak ada query benchmark yang dipakai ulang.
2. Kartu yang menjadi bukti pada split ``evaluation`` tidak pernah muncul,
   baik sebagai target jawaban maupun sebagai konteks.
3. Semua jawaban diambil dari field kartu atau edge graph, bukan dari
   jawaban model lain.

Task family sengaja dibuat berbeda dari template benchmark, tetapi masih
melatih kemampuan yang sama: jawab dari konteks, sebut cardCode, dan menolak
bila bukti tidak ada.

Contoh:
    python -m benchmarks.rag.build_training_data \
        --output benchmarks/rag/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from src.generation.prompt import PROMPT_VERSION, build_messages

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
DEFAULT_OUT = ROOT / "benchmarks" / "rag" / "train.jsonl"

REFUSAL_ANSWER = "Bukti tidak cukup."

_ATTRIBUTE_TEMPLATES = (
    "Kartu apa itu {name}, dan berapa biayanya?",
    "Sebutkan tipe dan region kartu bernama {name}.",
    "Berapa cost {name} dan dari region mana?",
)

_EFFECT_TEMPLATES = (
    "Apa efek kartu {name}?",
    "Jelaskan teks kemampuan {name}.",
    "Apa yang dilakukan kartu {name} menurut konteks?",
)

_KEYWORD_TEMPLATES = (
    "Keyword apa yang dimiliki {name}?",
    "Sebutkan keyword pada kartu {name}.",
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def card_line(card: dict[str, Any]) -> str:
    parts = [f"{card.get('name')} ({card.get('cardCode')})"]
    if card.get("type"):
        parts.append(f"type={card['type']}")
    if card.get("regions"):
        parts.append(f"regions={', '.join(card['regions'])}")
    if card.get("cost") is not None:
        parts.append(f"cost={card['cost']}")
    if card.get("keywords"):
        parts.append(f"keywords={', '.join(card['keywords'])}")
    if card.get("descriptionRaw"):
        parts.append(f"text={card['descriptionRaw']}")
    return " | ".join(parts)


def citation(card: dict[str, Any]) -> str:
    return f"{card.get('name')} ({card.get('cardCode')})"


def evaluation_holdout(queries_path: Path) -> set[str]:
    """CardCode yang menjadi bukti pada split evaluation."""
    holdout: set[str] = set()
    for query in read_jsonl(queries_path):
        if query.get("split") != "evaluation":
            continue
        for item in query.get("required_evidence") or []:
            code = item.get("card_code") if isinstance(item, dict) else item
            if code:
                holdout.add(str(code))
        for label in query.get("silver_labels") or []:
            if label.get("card_code"):
                holdout.add(str(label["card_code"]))
    return holdout


class Builder:
    def __init__(
        self,
        cards: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        holdout: set[str],
        seed: int,
    ) -> None:
        self.rng = random.Random(seed)
        self.holdout = holdout
        self.by_code = {card["cardCode"]: card for card in cards}
        self.cards = [card for card in cards if card["cardCode"] not in holdout]
        self.pool = list(self.cards)
        self.level_into: dict[str, list[str]] = defaultdict(list)
        self.champion_spell: dict[str, list[str]] = defaultdict(list)
        self.refs_to: dict[str, list[str]] = defaultdict(list)
        for edge in edges:
            role = edge["props"].get("role")
            if edge["rel"] == "ASSOCIATED_WITH" and role == "LEVELS_INTO":
                self.level_into[edge["srcKey"]].append(edge["dstKey"])
            elif edge["rel"] == "ASSOCIATED_WITH" and role == "CHAMPION_SPELL":
                self.champion_spell[edge["srcKey"]].append(edge["dstKey"])
            elif edge["rel"] == "REFERENCES":
                self.refs_to[edge["dstKey"]].append(edge["srcKey"])
        self.known_queries = {
            query["query"].strip().lower()
            for query in read_jsonl(ROOT / "benchmarks" / "queries_v0.2.jsonl")
        }

    def context(self, target: dict[str, Any], size: int = 7) -> list[dict[str, Any]]:
        """Target plus distractor, diacak deterministik."""
        others = [
            card
            for card in self.pool
            if card["cardCode"] != target["cardCode"]
            and card.get("descriptionRaw")
        ]
        self.rng.shuffle(others)
        selected = others[: max(0, size - 1)] + [target]
        self.rng.shuffle(selected)
        return selected

    def example(
        self,
        query: str,
        cards: list[dict[str, Any]],
        answer: str,
        family: str,
    ) -> dict[str, Any] | None:
        if query.strip().lower() in self.known_queries:
            return None
        messages = build_messages(query, cards)
        messages.append({"role": "assistant", "content": answer})
        return {
            "messages": messages,
            "meta": {
                "family": family,
                "context_codes": [card["cardCode"] for card in cards],
                "prompt_version": PROMPT_VERSION,
            },
        }

    def build(self) -> Iterator[dict[str, Any]]:
        for card in self.cards:
            # 1. Atribut dasar.
            answer = (
                f"{citation(card)} adalah {card.get('type')} dari "
                f"{', '.join(card.get('regions') or ['tidak diketahui'])} "
                f"dengan cost {card.get('cost')}."
            )
            query = self.rng.choice(_ATTRIBUTE_TEMPLATES).format(name=card["name"])
            example = self.example(query, self.context(card), answer, "attribute")
            if example:
                yield example

            # 2. Efek kartu.
            if card.get("descriptionRaw"):
                answer = f"Menurut konteks, {citation(card)} memiliki efek: {card['descriptionRaw']}"
                query = self.rng.choice(_EFFECT_TEMPLATES).format(name=card["name"])
                example = self.example(query, self.context(card), answer, "effect")
                if example:
                    yield example

            # 3. Keyword.
            if card.get("keywords"):
                answer = (
                    f"Keyword pada {citation(card)}: "
                    f"{', '.join(card['keywords'])}."
                )
                query = self.rng.choice(_KEYWORD_TEMPLATES).format(name=card["name"])
                example = self.example(query, self.context(card), answer, "keyword")
                if example:
                    yield example

        # 4. Daftar kartu yang lolos filter.
        for card in self.rng.sample(self.cards, min(400, len(self.cards))):
            regions = card.get("regions") or []
            if not regions or not card.get("type"):
                continue
            region = regions[0]
            type_ = card["type"]
            matching = [
                item
                for item in self.pool
                if region in (item.get("regions") or [])
                and item.get("type") == type_
                and item.get("descriptionRaw")
            ]
            if len(matching) < 3:
                continue
            matching = matching[:6]
            distractors = [
                item
                for item in self.pool
                if item["cardCode"] not in {m["cardCode"] for m in matching}
                and item.get("descriptionRaw")
            ]
            self.rng.shuffle(distractors)
            cards = matching + distractors[: max(0, 8 - len(matching))]
            self.rng.shuffle(cards)
            listing = ", ".join(citation(item) for item in matching)
            answer = f"Kartu di konteks yang cocok: {listing}."
            query = (
                f"Sebutkan {type_.lower()} dari {region} yang ada di konteks ini."
            )
            example = self.example(query, cards, answer, "filter_list")
            if example:
                yield example

        # 5. Relasi level up dan champion spell.
        for source_code, targets in self.level_into.items():
            source = self.by_code.get(source_code)
            if not source or source_code in self.holdout:
                continue
            for target_code in targets:
                target = self.by_code.get(target_code)
                if not target or target_code in self.holdout:
                    continue
                cards = self.context(target)
                answer = (
                    f"Kartu level 2 dari {source['name']} adalah {citation(target)}."
                )
                query = f"Versi level 2 milik {source['name']} yang mana?"
                example = self.example(query, cards, answer, "level_up")
                if example:
                    yield example
                break

        for source_code, targets in self.champion_spell.items():
            source = self.by_code.get(source_code)
            if not source or source_code in self.holdout:
                continue
            for target_code in targets:
                target = self.by_code.get(target_code)
                if not target or target_code in self.holdout:
                    continue
                cards = self.context(target)
                answer = (
                    f"Spell champion untuk {source['name']} adalah {citation(target)}."
                )
                query = f"Kartu spell apa yang terhubung dengan {source['name']}?"
                example = self.example(query, cards, answer, "champion_spell")
                if example:
                    yield example
                break

        # 6. Referensi tekstual.
        for target_code, sources in self.refs_to.items():
            target = self.by_code.get(target_code)
            if not target or target_code in self.holdout:
                continue
            usable = [
                self.by_code[code]
                for code in sources
                if code in self.by_code and code not in self.holdout
            ]
            if not usable:
                continue
            usable = usable[:5]
            distractors = [
                item
                for item in self.pool
                if item["cardCode"] not in {item2["cardCode"] for item2 in usable}
                and item.get("descriptionRaw")
            ]
            self.rng.shuffle(distractors)
            cards = usable + distractors[: max(0, 8 - len(usable))]
            self.rng.shuffle(cards)
            listing = ", ".join(citation(item) for item in usable)
            answer = f"Kartu di konteks yang menyebut {target['name']}: {listing}."
            query = f"Kartu mana saja yang menyebut {target['name']} di konteks?"
            example = self.example(query, cards, answer, "references")
            if example:
                yield example

        # 7. Penolakan ketika bukti tidak ada.
        meta_queries = (
            "Deck apa yang paling kuat di ranked saat ini?",
            "Berapa win rate kartu ini di turnamen terakhir?",
            "Kapan patch berikutnya dirilis?",
            "Siapa pemain profesional terbaik memakai kartu ini?",
            "Kartu mana yang akan di-nerf bulan depan?",
        )
        for _ in range(200):
            sample = self.rng.sample(
                [item for item in self.pool if item.get("descriptionRaw")],
                min(6, len(self.pool)),
            )
            query = self.rng.choice(meta_queries)
            example = self.example(query, sample, REFUSAL_ANSWER, "refusal")
            if example:
                yield example

        # 8. Penolakan ketika kartu yang ditanya tidak ada di konteks.
        for _ in range(200):
            target, other = self.rng.sample(self.cards, 2)
            if not target.get("descriptionRaw"):
                continue
            context_cards = [
                item
                for item in self.pool
                if item["cardCode"] != target["cardCode"]
                and item.get("descriptionRaw")
            ]
            self.rng.shuffle(context_cards)
            query = f"Apa efek kartu {target['name']}?"
            example = self.example(
                query, context_cards[:6], REFUSAL_ANSWER, "refusal_missing"
            )
            if example:
                yield example


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bangun dataset QLoRA.")
    parser.add_argument("--cards", type=Path, default=PROCESSED / "cards.jsonl")
    parser.add_argument("--edges", type=Path, default=PROCESSED / "edges.jsonl")
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "benchmarks" / "queries_v0.2.jsonl",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-examples", type=int, default=6000)
    args = parser.parse_args(argv)

    cards = read_jsonl(args.cards)
    edges = read_jsonl(args.edges)
    holdout = evaluation_holdout(args.queries)
    builder = Builder(cards, edges, holdout, args.seed)

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in builder.build():
        buckets[example["meta"]["family"]].append(example)

    quotas = {
        "attribute": 1200,
        "effect": 1200,
        "keyword": 800,
        "filter_list": 400,
        "level_up": 300,
        "champion_spell": 300,
        "references": 700,
        "refusal": 250,
        "refusal_missing": 250,
    }
    selected: list[dict[str, Any]] = []
    for family, quota in quotas.items():
        rows = buckets.get(family, [])
        random.Random(f"{args.seed}:{family}").shuffle(rows)
        selected.extend(rows[:quota])
    random.Random(args.seed).shuffle(selected)
    rows = selected[: args.max_examples]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    families: dict[str, int] = defaultdict(int)
    for row in rows:
        families[row["meta"]["family"]] += 1
    print(f"wrote {len(rows)} examples to {args.output}")
    for family, count in sorted(families.items()):
        available = len(buckets.get(family, []))
        print(f"  {family}: {count} (tersedia {available})")
    print(f"holdout evaluation cards: {len(holdout)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
