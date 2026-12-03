"""Bangun benchmark v0.3 sebagai superset v0.2.

Query v0.2 tidak diubah. Tambahan 46 query diberi ``subset`` dan ``cluster_id``
supaya parafrase tidak dihitung sebagai sampel independen. Semua query baru
masuk split evaluation karena tidak ada aturan yang disetel pada query ini.
"""

from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
PROCESSED = ROOT / "data" / "processed"

FAMILY = {
    "structured_filter": "attribute",
    "keyword": "attribute",
    "references": "mention",
    "associated_relation": "variant",
    "semantic_effect": "semantic",
    "cross_lingual": "semantic",
    "mixed": "semantic",
    "out_of_scope": "refusal",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def card_label(
    code: str,
    *,
    evidence: dict[str, Any],
    method: str,
    confidence: str = "high",
) -> dict[str, Any]:
    return {
        "card_code": code,
        "relevance": 1,
        "evidence": evidence,
        "annotation_method": method,
        "confidence": confidence,
        "judgment_status": "judged",
    }


def matches(card: dict[str, Any], filters: dict[str, Any]) -> bool:
    if "region" in filters and filters["region"] not in (card.get("regions") or []):
        return False
    if "type" in filters and card.get("type") != filters["type"]:
        return False
    if "keyword" in filters and filters["keyword"] not in (card.get("keywords") or []):
        return False
    if "max_cost" in filters:
        cost = card.get("cost")
        if cost is None or int(cost) > int(filters["max_cost"]):
            return False
    return True


def main() -> int:
    queries = read_jsonl(BENCH / "queries_v0.2.jsonl")
    cards = read_jsonl(PROCESSED / "cards.jsonl")
    edges = read_jsonl(PROCESSED / "edges.jsonl")
    by_code = {card["cardCode"]: card for card in cards}
    canonical = {query["query"]: query for query in queries}
    name_to_code: dict[str, str] = {}
    for card in cards:
        name = str(card.get("name") or "")
        code = str(card.get("cardCode") or "")
        if not name or not code:
            continue
        if card.get("supertype") == "Champion" and not code.split("T")[-1].isdigit():
            name_to_code.setdefault(name, code)
        else:
            name_to_code.setdefault(name, code)

    used_texts = {query["query"] for query in queries}
    used_pairs: set[tuple[str, str]] = set()
    used_mention_targets: set[str] = set()
    used_spec_texts: set[str] = set()

    for query in queries:
        query["family_id"] = FAMILY.get(query["category"], query["category"])
        query["subset"] = "v0.2"
        query["cluster_id"] = f"{query['family_id']}:{query['query_id']}"
        for item in query.get("required_evidence") or []:
            role = str(item.get("role") or "").upper()
            if role in {"LEVELS_INTO", "CHAMPION_SPELL"}:
                for edge in edges:
                    if (
                        edge.get("srcKey")
                        and edge.get("dstKey") == item.get("card_code")
                        and (edge.get("props") or {}).get("role") == role
                    ):
                        used_pairs.add((str(edge["srcKey"]), role))
        if query["family_id"] == "mention":
            for label in query.get("silver_labels") or []:
                target = (label.get("evidence") or {}).get("target")
                if target:
                    used_mention_targets.add(str(target))
        if query["family_id"] == "attribute":
            used_spec_texts.add(query["query"])

    # Cluster lama diselaraskan dengan cluster baru agar parafrase tidak
    # dihitung sebagai sampel independen.
    for query in queries:
        family = query["family_id"]
        if family == "semantic":
            terms = {
                str((label.get("evidence") or {}).get("term") or "").lower()
                for label in query.get("silver_labels") or []
            }
            terms.discard("")
            if len(terms) == 1:
                query["cluster_id"] = f"semantic:{next(iter(terms))}"
            elif query["category"] == "mixed":
                query["cluster_id"] = f"semantic:mixed:{query['query_id']}"
        elif family == "mention":
            targets = {
                str((label.get("evidence") or {}).get("target") or "")
                for label in query.get("silver_labels") or []
            }
            targets.discard("")
            if len(targets) == 1:
                query["cluster_id"] = f"mention:{next(iter(targets))}"
        elif family == "attribute":
            query["cluster_id"] = (
                "attribute:" + json.dumps(query.get("filters") or {}, sort_keys=True)
            )
        elif family == "variant":
            seed = None
            for item in query.get("required_evidence") or []:
                if str(item.get("role") or "").upper() == "SEED":
                    seed = str(item.get("card_code") or "")
                    break
            if not seed:
                seed = name_to_code.get(
                    str((query.get("filters") or {}).get("text") or "")
                )
            kind = (
                "level_up"
                if str(query.get("query") or "").lower().startswith("level 2")
                else "champion_spell"
            )
            if seed:
                query["cluster_id"] = f"variant:{seed}:{kind}"

    assoc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    refs: dict[str, set[str]] = defaultdict(set)
    for edge in edges:
        props = edge.get("props") or {}
        if edge.get("rel") == "ASSOCIATED_WITH":
            role = str(props.get("role") or "")
            if role in {"LEVELS_INTO", "CHAMPION_SPELL"}:
                assoc[role].append(edge)
        elif edge.get("rel") == "REFERENCES":
            refs[str(edge.get("dstKey"))].add(str(edge.get("srcKey")))

    added: list[dict[str, Any]] = []
    next_id = len(queries) + 1

    def add(
        text: str,
        category: str,
        capabilities: list[str],
        labels: list[dict[str, Any]],
        *,
        filters: dict[str, Any] | None = None,
        answerable: bool = True,
        language: str = "id",
        required_evidence: list[dict[str, Any]] | None = None,
        cluster_id: str | None = None,
    ) -> bool:
        nonlocal next_id
        if text in used_texts:
            return False
        query_id = f"Q{next_id:03d}"
        next_id += 1
        labels = list({label["card_code"]: label for label in labels}.values())
        evidence = required_evidence
        if evidence is None:
            evidence = [
                {"card_code": label["card_code"], "role": "answer"} for label in labels
            ]
        added.append(
            {
                "query_id": query_id,
                "query": text,
                "category": category,
                "family_id": FAMILY[category],
                "subset": "v0.3_added",
                "cluster_id": cluster_id or f"{FAMILY[category]}:{query_id}",
                "required_capabilities": capabilities,
                "answerable": answerable,
                "language": language,
                "corpus_version": "ddragon_7_11_0",
                "filters": filters or {},
                "silver_labels": labels,
                "required_evidence": evidence,
                "split": "evaluation",
            }
        )
        used_texts.add(text)
        return True

    # 1. Varian: 6 level-up dengan nama sama, 6 champion spell.
    for role, category, template, kind, quota in [
        ("LEVELS_INTO", "associated_relation", "level 2 dari {name}", "level_up", 6),
        ("CHAMPION_SPELL", "associated_relation", "spell champion dari {name}", "champion_spell", 6),
    ]:
        count = 0
        candidates = []
        for edge in assoc.get(role, []):
            source = by_code.get(edge.get("srcKey"))
            target = by_code.get(edge.get("dstKey"))
            if not source or not target or (source["cardCode"], role) in used_pairs:
                continue
            if target.get("type") not in {"Unit", "Spell"}:
                continue
            if role == "LEVELS_INTO" and target.get("name") != source.get("name"):
                continue
            # Satu sumber dengan beberapa target membuat "level 2 dari X"
            # ambigu. Query seperti itu tidak dimasukkan ke set baru.
            if sum(
                1
                for item in assoc.get(role, [])
                if item.get("srcKey") == source["cardCode"]
            ) != 1:
                continue
            candidates.append((source, target))
        for source, target in sorted(candidates, key=lambda item: item[0]["name"]):
            if count >= quota:
                break
            text = template.format(name=source["name"])
            if text in used_texts:
                continue
            added_ok = add(
                text,
                category,
                ["associated_relation"],
                [
                    card_label(
                        target["cardCode"],
                        evidence={"edge": role, "source": source["cardCode"]},
                        method="associated_role",
                    )
                ],
                filters={"text": source["name"]},
                required_evidence=[
                    {"card_code": source["cardCode"], "role": "seed"},
                    {"card_code": target["cardCode"], "role": role.lower()},
                ],
                cluster_id=f"variant:{source['cardCode']}:{kind}",
            )
            if added_ok:
                count += 1

    # 2. Penyebutan: 8 target dengan derajat rendah sampai sedang, bukan top-degree.
    mention_candidates = [
        (target, sources)
        for target, sources in refs.items()
        if target in by_code
        and target not in used_mention_targets
        and 3 <= len(sources) <= 8
    ]
    mention_candidates.sort(key=lambda item: str(by_code[item[0]].get("name") or ""))
    step = max(1, len(mention_candidates) // 8)
    picked = mention_candidates[::step][:8]
    for target, sources in picked:
        add(
            f"kartu yang menyebut {by_code[target]['name']}",
            "references",
            ["graph_reference"],
            [
                card_label(
                    code,
                    evidence={"fields": ["descriptionMarkup"], "target": target},
                    method="markup_reference",
                )
                for code in sorted(sources)
            ],
            cluster_id=f"mention:{target}",
        )

    # 3. Filter atribut majemuk: 8 kombinasi yang belum ada.
    attribute_specs = [
        ("unit Freljord dengan cost maksimal 3", {"region": "Freljord", "type": "Unit", "max_cost": 3}),
        ("spell Noxus dengan cost maksimal 2", {"region": "Noxus", "type": "Spell", "max_cost": 2}),
        ("unit Shadow Isles dengan keyword Ephemeral", {"region": "Shadow Isles", "type": "Unit", "keyword": "Ephemeral"}),
        ("kartu Demacia dengan keyword Challenger", {"region": "Demacia", "keyword": "Challenger"}),
        ("unit Targon dengan keyword Support", {"region": "Targon", "type": "Unit", "keyword": "Support"}),
        ("spell Ionia dengan cost maksimal 3", {"region": "Ionia", "type": "Spell", "max_cost": 3}),
        ("unit Piltover & Zaun dengan cost maksimal 2", {"region": "Piltover & Zaun", "type": "Unit", "max_cost": 2}),
        ("landmark Shurima dengan cost maksimal 4", {"region": "Shurima", "type": "Landmark", "max_cost": 4}),
    ]
    for text, filters in attribute_specs:
        if text in used_spec_texts:
            continue
        matched = [card for card in cards if matches(card, filters)]
        if not (3 <= len(matched) <= 80):
            print("skip attribute", text, len(matched))
            continue
        add(
            text,
            "structured_filter",
            sorted(filters),
            [
                card_label(
                    card["cardCode"],
                    evidence={"fields": sorted(filters)},
                    method="deterministic_rule",
                )
                for card in matched
            ],
            filters=filters,
            cluster_id=f"attribute:{json.dumps(filters, sort_keys=True)}",
        )

    # 4. Parafrase semantik: 6 Indonesia, 6 Inggris. Label disalin dari query
    # kanonik dengan efek yang sama, supaya skor mengukur retrieval dan bukan
    # perbedaan cakupan aturan teks.
    semantic_specs = [
        ("kartu yang membuat attack musuh menjadi nol", "frostbite", "id", "kartu yang membekukan musuh"),
        ("kartu yang membuat unit musuh tidak bisa menyerang", "stun an enemy", "id", "kartu yang membuat musuh stun"),
        ("kartu yang menambah dua kartu ke tangan", "draw 2", "id", "kartu yang menarik 2 kartu"),
        ("kartu yang memberi pelindung sementara", "barrier", "id", "kartu yang memberi Barrier"),
        ("kartu yang memunculkan unit tambahan", "summon an", "id", "kartu yang memanggil unit lain"),
        ("kartu yang membekukan unit musuh", "frostbite", "id", "kartu yang membekukan musuh"),
        ("cards that reduce an enemy's attack to zero", "frostbite", "en", "cards that frostbite enemies"),
        ("cards that prevent an enemy unit from attacking", "stun an enemy", "en", "cards that stun an enemy"),
        ("cards that add two cards to your hand", "draw 2", "en", "cards that draw 2 cards"),
        ("cards that grant a temporary protective shield", "barrier", "en", "cards that grant Barrier"),
        ("cards that create an extra unit", "summon an", "en", "cards that summon another unit"),
        ("cards that leave an enemy stunned", "stun an enemy", "en", "cards that stun an enemy"),
    ]
    for text, term, language, source_text in semantic_specs:
        source = canonical.get(source_text)
        if not source or not source.get("silver_labels"):
            print("skip semantic tanpa kanonik", text)
            continue
        labels = copy.deepcopy(source["silver_labels"])
        for label in labels:
            label["annotation_method"] = "text_rule_paraphrase"
            label["confidence"] = "medium"
            label["evidence"] = {
                **(label.get("evidence") or {}),
                "paraphrase_of": source["query_id"],
            }
        add(
            text,
            "cross_lingual" if language == "en" else "semantic_effect",
            ["semantic_effect"] + (["cross_lingual"] if language == "en" else []),
            labels,
            language=language,
            cluster_id=f"semantic:{term}",
        )

    # 5. Penolakan baru: 6 query di luar cakupan.
    refusals = [
        "deck dengan win rate tertinggi minggu ini",
        "kartu yang akan di-nerf pada patch berikutnya",
        "kombinasi terbaik untuk turn pertama di meta sekarang",
        "harga kartu Garen di pasar pemain",
        "kartu yang muncul di cinematic Arcane",
        "counter terbaik untuk deck Deep",
    ]
    for text in refusals:
        add(
            text,
            "out_of_scope",
            ["meta_statistics"],
            [],
            answerable=False,
            cluster_id=f"refusal:{text}",
        )

    result = queries + added
    out = BENCH / "queries_v0.3.jsonl"
    out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in result) + "\n",
        encoding="utf-8",
    )

    counts = Counter(row["family_id"] for row in result)
    new_counts = Counter(row["family_id"] for row in added)
    print("wrote", out, "total", len(result), "added", len(added))
    print("family total", dict(sorted(counts.items())))
    print("family added", dict(sorted(new_counts.items())))
    print("answerable added", sum(1 for row in added if row["answerable"]))
    print("refusal added", sum(1 for row in added if not row["answerable"]))
    print("ids", added[0]["query_id"], added[-1]["query_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
