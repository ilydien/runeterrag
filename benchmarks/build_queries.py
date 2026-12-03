"""Bangun benchmark query set silver-standard dari artefak Data Dragon.

Jalankan:
    python -m benchmarks.build_queries
    python -m benchmarks.build_queries --extended

Output:
    benchmarks/queries.jsonl        # core 47 query, dibekukan untuk v0.1
    benchmarks/queries_v0.2.jsonl   # core + query graph-focused (--extended)

Label dibuat dari aturan deterministik dan referensi eksplisit, bukan dari
hasil vector/graph retrieval. Label semantic effect memakai aturan teks dan
ditandai confidence medium.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUT = ROOT / "benchmarks" / "queries.jsonl"
EXTENDED_OUTPUT = ROOT / "benchmarks" / "queries_v0.2.jsonl"
CORPUS_VERSION = "ddragon_7_11_0"


def split_for(query_id: str, evaluation_ratio: float = 0.35) -> str:
    """Pembagian deterministik development/evaluation.

    Memakai hash query_id agar stabil antar-run dan tidak bergantung urutan.
    """
    digest = hashlib.sha256(query_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 1000
    return "evaluation" if bucket < int(evaluation_ratio * 1000) else "development"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def card_label(
    code: str,
    *,
    evidence: dict[str, Any],
    method: str,
    confidence: str = "high",
    relevance: int = 1,
) -> dict[str, Any]:
    return {
        "card_code": code,
        "relevance": relevance,
        "evidence": evidence,
        "annotation_method": method,
        "confidence": confidence,
        "judgment_status": "judged",
    }


def dedupe(labels: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for label in labels:
        code = label["card_code"]
        if code and code not in seen:
            seen.add(code)
            result.append(label)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bangun query benchmark silver-standard.")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="tambah query graph-focused dan metadata evidence/split",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    extended = args.extended
    output = args.output or (EXTENDED_OUTPUT if extended else OUTPUT)

    cards = read_jsonl(PROCESSED / "cards.jsonl")
    edges = read_jsonl(PROCESSED / "edges.jsonl")
    by_code = {card["cardCode"]: card for card in cards}
    queries: list[dict[str, Any]] = []
    counter = 0
    seen_queries: set[str] = set()

    def add(
        query: str,
        category: str,
        capabilities: list[str],
        labels: list[dict[str, Any]],
        *,
        filters: dict[str, Any] | None = None,
        answerable: bool = True,
        language: str = "id",
        required_evidence: list[dict[str, Any]] | None = None,
    ) -> None:
        nonlocal counter
        labels = dedupe(labels)
        if answerable and not labels:
            return
        if query in seen_queries:
            return
        seen_queries.add(query)
        counter += 1
        entry: dict[str, Any] = {
            "query_id": f"Q{counter:03d}",
            "query": query,
            "category": category,
            "required_capabilities": capabilities,
            "answerable": answerable,
            "language": language,
            "corpus_version": CORPUS_VERSION,
            "filters": filters or {},
            "silver_labels": labels,
        }
        if extended:
            if required_evidence is None and labels:
                required_evidence = [
                    {"card_code": label["card_code"], "role": "answer"}
                    for label in labels
                ]
            entry["required_evidence"] = required_evidence or []
            entry["split"] = split_for(entry["query_id"])
        queries.append(entry)

    # 1. Structured filters, label dari field kartu.
    structured_specs = [
        ("unit Ionia dengan cost maksimal 2", {"region": "Ionia", "type": "Unit", "max_cost": 2}),
        ("spell Freljord dengan cost maksimal 3", {"region": "Freljord", "type": "Spell", "max_cost": 3}),
        ("unit Noxus dengan keyword Overwhelm", {"region": "Noxus", "keyword": "Overwhelm"}),
        ("unit Shadow Isles dengan keyword Fearsome", {"region": "Shadow Isles", "keyword": "Fearsome"}),
        ("landmark Targon", {"region": "Targon", "type": "Landmark"}),
        ("unit Demacia dengan keyword Challenger", {"region": "Demacia", "keyword": "Challenger"}),
        ("spell Ionia dengan keyword Burst", {"region": "Ionia", "keyword": "Burst"}),
        ("unit Bilgewater dengan keyword Elusive", {"region": "Bilgewater", "keyword": "Elusive"}),
        ("unit Piltover & Zaun dengan keyword Quick Attack", {"region": "Piltover & Zaun", "keyword": "Quick Attack"}),
        ("unit Shurima dengan keyword Overwhelm", {"region": "Shurima", "keyword": "Overwhelm"}),
        ("spell Shadow Isles dengan keyword Slow", {"region": "Shadow Isles", "keyword": "Slow"}),
        ("unit Freljord dengan keyword Tough", {"region": "Freljord", "keyword": "Tough"}),
        ("equipment Noxus", {"region": "Noxus", "type": "Equipment"}),
        ("unit Bandle City dengan keyword Elusive", {"region": "Bandle City", "keyword": "Elusive"}),
    ]
    for query, filters in structured_specs:
        matched = []
        for card in cards:
            if "region" in filters and filters["region"] not in card.get("regions", []):
                continue
            if "type" in filters and card.get("type") != filters["type"]:
                continue
            if "keyword" in filters and filters["keyword"] not in card.get("keywords", []):
                continue
            if "max_cost" in filters and int(card.get("cost") or 0) > filters["max_cost"]:
                continue
            matched.append(card)
        if not (3 <= len(matched) <= 60):
            continue
        labels = [
            card_label(
                card["cardCode"],
                evidence={"fields": sorted(filters)},
                method="deterministic_rule",
            )
            for card in matched
        ]
        add(
            query,
            "structured_filter",
            sorted(filters),
            labels,
            filters=filters,
        )

    # 2. Keyword queries dari field keyword.
    keyword_counts = Counter(
        keyword
        for card in cards
        for keyword in card.get("keywords", [])
        if keyword != "Missing Translation"
    )
    used_keywords = 0
    for keyword, count in keyword_counts.most_common():
        if used_keywords >= 6:
            break
        if not (5 <= count <= 45):
            continue
        matched = [
            card for card in cards if keyword in card.get("keywords", [])
        ]
        labels = [
            card_label(
                card["cardCode"],
                evidence={"fields": ["keywords"], "keyword": keyword},
                method="deterministic_rule",
            )
            for card in matched
        ]
        add(
            f"kartu dengan keyword {keyword}",
            "keyword",
            ["keyword_filter"],
            labels,
            filters={"keyword": keyword},
        )
        used_keywords += 1

    # 3. Semantic effect, silver label dari aturan teks.
    semantic_specs: list[tuple[str, str, Callable[[dict[str, Any]], bool], str]] = [
        (
            "kartu yang membekukan musuh",
            "sem_frostbite",
            lambda card: "frostbite" in (card.get("descriptionRaw") or "").lower(),
            "Frostbite",
        ),
        (
            "kartu yang membuat musuh stun",
            "sem_stun",
            lambda card: "stun an enemy" in (card.get("descriptionRaw") or "").lower(),
            "Stun",
        ),
        (
            "kartu yang menarik 2 kartu",
            "sem_draw",
            lambda card: "draw 2" in (card.get("descriptionRaw") or "").lower(),
            "Draw",
        ),
        (
            "kartu yang memberi Barrier",
            "sem_barrier",
            lambda card: "barrier" in (card.get("descriptionRaw") or "").lower(),
            "Barrier",
        ),
        (
            "kartu yang memanggil unit lain",
            "sem_summon",
            lambda card: "summon an" in (card.get("descriptionRaw") or "").lower(),
            "Summon",
        ),
    ]
    for query, _, predicate, evidence_term in semantic_specs:
        matched = [card for card in cards if predicate(card)]
        if not (3 <= len(matched) <= 120):
            continue
        labels = [
            card_label(
                card["cardCode"],
                evidence={"fields": ["descriptionRaw"], "term": evidence_term},
                method="text_rule",
                confidence="medium",
            )
            for card in matched
        ]
        add(query, "semantic_effect", ["semantic_effect"], labels)

    # 4. Cross-lingual: intent yang sama dalam bahasa Inggris.
    cross_specs = [
        ("cards that frostbite enemies", "frostbite", "Frostbite"),
        ("cards that stun an enemy", "stun an enemy", "Stun"),
        ("cards that draw 2 cards", "draw 2", "Draw"),
        ("cards that grant Barrier", "barrier", "Barrier"),
        ("cards that summon another unit", "summon an", "Summon"),
    ]
    for query, match_term, label_term in cross_specs:
        field = "descriptionRaw"
        matched = [
            card
            for card in cards
            if match_term in (card.get(field) or "").lower()
        ]
        if not (3 <= len(matched) <= 120):
            continue
        labels = [
            card_label(
                card["cardCode"],
                evidence={"fields": [field], "term": label_term},
                method="text_rule",
                confidence="medium",
            )
            for card in matched
        ]
        add(
            query,
            "cross_lingual",
            ["semantic_effect", "cross_lingual"],
            labels,
            language="en",
        )

    # 5. Associated relations: level-up dan champion spell.
    assoc_by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in edges:
        if edge["rel"] != "ASSOCIATED_WITH":
            continue
        role = edge["props"].get("role")
        if role:
            assoc_by_role[role].append(edge)

    for role, category, template in [
        ("LEVELS_INTO", "associated_relation", "level 2 dari {name}"),
        ("CHAMPION_SPELL", "associated_relation", "spell champion dari {name}"),
    ]:
        added = 0
        for edge in assoc_by_role.get(role, []):
            source = by_code.get(edge["srcKey"])
            target = by_code.get(edge["dstKey"])
            if not source or not target:
                continue
            if target["type"] not in {"Unit", "Spell"}:
                continue
            labels = [
                card_label(
                    target["cardCode"],
                    evidence={"edge": role, "source": source["cardCode"]},
                    method="associated_role",
                )
            ]
            add(
                template.format(name=source["name"]),
                category,
                ["associated_relation"],
                labels,
                filters={"text": source["name"]},
            )
            added += 1
            if added >= 4:
                break

    # 6. References dari markup, label adalah kartu yang menyebut target.
    refs_by_target: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        if edge["rel"] == "REFERENCES":
            refs_by_target[edge["dstKey"]].add(edge["srcKey"])
    added = 0
    for target_code, sources in sorted(
        refs_by_target.items(), key=lambda item: len(item[1]), reverse=True
    ):
        target = by_code.get(target_code)
        if not target or not (3 <= len(sources) <= 20):
            continue
        labels = [
            card_label(
                code,
                evidence={"fields": ["descriptionMarkup"], "target": target_code},
                method="markup_reference",
            )
            for code in sorted(sources)
        ]
        add(
            f"kartu yang menyebut {target['name']}",
            "references",
            ["graph_reference"],
            labels,
        )
        added += 1
        if added >= 4:
            break

    # 7. Out-of-scope: tidak ada label kartu, evaluasi refusal.
    out_of_scope = [
        "counter deck Lurk",
        "deck terbaik melawan Pyke dan Rek'Sai",
        "win rate Braum Zoe melawan Annie Gwen",
        "sinergi tersembunyi Ashe yang ditemukan pemain expert",
        "kartu yang sedang populer di meta patch ini",
    ]
    for query in out_of_scope:
        capabilities = ["meta_statistics"]
        if "expert" in query or "sinergi" in query:
            capabilities.append("expert_knowledge")
        add(
            query,
            "out_of_scope",
            capabilities,
            [],
            answerable=False,
        )

    # 8. Ekstensi v0.2: query graph-focused. Core 47 query di atas tidak diubah
    # agar tetap sebanding dengan baseline v0.1.
    if extended:
        # 8a. Associated relation tambahan (skip yang sudah dipakai core).
        for role, template, source_role in [
            ("LEVELS_INTO", "level 2 dari {name}", "seed"),
            ("CHAMPION_SPELL", "spell champion dari {name}", "seed"),
        ]:
            candidates = []
            seen_sources: set[str] = set()
            for edge in assoc_by_role.get(role, []):
                source = by_code.get(edge["srcKey"])
                target = by_code.get(edge["dstKey"])
                if not source or not target:
                    continue
                if target["type"] not in {"Unit", "Spell"}:
                    continue
                if source["cardCode"] in seen_sources:
                    continue
                seen_sources.add(source["cardCode"])
                candidates.append((source, target))
            for source, target in candidates[4:14]:
                labels = [
                    card_label(
                        target["cardCode"],
                        evidence={"edge": role, "source": source["cardCode"]},
                        method="associated_role",
                    )
                ]
                add(
                    template.format(name=source["name"]),
                    "associated_relation",
                    ["associated_relation"],
                    labels,
                    filters={"text": source["name"]},
                    required_evidence=[
                        {"card_code": source["cardCode"], "role": source_role},
                        {"card_code": target["cardCode"], "role": role.lower()},
                    ],
                )

        # 8b. References tambahan.
        ref_targets = [
            (target_code, sources)
            for target_code, sources in sorted(
                refs_by_target.items(), key=lambda item: len(item[1]), reverse=True
            )
            if by_code.get(target_code) and 3 <= len(sources) <= 20
        ]
        for target_code, sources in ref_targets[4:16]:
            target = by_code[target_code]
            labels = [
                card_label(
                    code,
                    evidence={"fields": ["descriptionMarkup"], "target": target_code},
                    method="markup_reference",
                )
                for code in sorted(sources)
            ]
            add(
                f"kartu yang menyebut {target['name']}",
                "references",
                ["graph_reference"],
                labels,
            )

        # 8c. Mixed: filter struktural + efek semantik.
        mixed_specs = [
            ("unit Freljord yang membekukan musuh", {"region": "Freljord", "type": "Unit"}, "frostbite"),
            ("spell Targon yang membuat musuh stun", {"region": "Targon", "type": "Spell"}, "stun an enemy"),
            ("spell Piltover & Zaun yang menarik 2 kartu", {"region": "Piltover & Zaun", "type": "Spell"}, "draw 2"),
            ("unit Demacia yang memberi Barrier", {"region": "Demacia", "type": "Unit"}, "barrier"),
            ("spell Bilgewater yang menarik 2 kartu", {"region": "Bilgewater", "type": "Spell"}, "draw 2"),
            ("unit Bandle City yang memanggil unit lain", {"region": "Bandle City", "type": "Unit"}, "summon an"),
            ("unit Ionia yang memberi Barrier", {"region": "Ionia", "type": "Unit"}, "barrier"),
            ("unit Shadow Isles yang memanggil unit lain", {"region": "Shadow Isles", "type": "Unit"}, "summon an"),
            ("spell Freljord yang membekukan musuh", {"region": "Freljord", "type": "Spell"}, "frostbite"),
            ("spell Noxus yang membuat musuh stun", {"region": "Noxus", "type": "Spell"}, "stun an enemy"),
        ]
        for query, filters, term in mixed_specs:
            matched = [
                card
                for card in cards
                if filters.get("region") in card.get("regions", [])
                and card.get("type") == filters.get("type")
                and term in (card.get("descriptionRaw") or "").lower()
            ]
            if not (3 <= len(matched) <= 60):
                continue
            labels = [
                card_label(
                    card["cardCode"],
                    evidence={
                        "fields": ["regions", "type", "descriptionRaw"],
                        "term": term,
                    },
                    method="structured_and_text_rule",
                    confidence="medium",
                )
                for card in matched
            ]
            add(
                query,
                "mixed",
                ["structured_filter", "semantic_effect"],
                labels,
                filters=filters,
            )

        # 8d. Out-of-scope tambahan.
        for query, capabilities in [
            ("deck S tier untuk ranked bulan ini", ["meta_statistics"]),
            ("kartu yang akan di-nerf patch depan", ["meta_schedule"]),
            ("combo terbaik Aatrox dan Kayn di turn 5", ["meta_statistics", "expert_knowledge"]),
            ("rekomendasi mulligan melawan Aggro", ["meta_statistics"]),
            ("tier list champion LoR saat ini", ["meta_statistics"]),
        ]:
            add(
                query,
                "out_of_scope",
                capabilities,
                [],
                answerable=False,
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(json.dumps(query, ensure_ascii=False) + "\n")

    categories = Counter(query["category"] for query in queries)
    print(f"wrote {len(queries)} queries to {output}")
    for category, count in sorted(categories.items()):
        print(f"  {category}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
