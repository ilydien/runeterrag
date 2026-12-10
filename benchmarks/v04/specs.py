"""Spesifikasi query deterministik untuk benchmark v0.4.

Spesifikasi memuat jawaban aturan (label) untuk kategori objektif. Untuk
kategori semantik dan mixed, label baru dibuat oleh anotator LLM.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any

from benchmarks.v04.corpus import Corpus, matches_filters
from benchmarks.v04.schema import CATEGORIES, label

CATEGORY_PREFIX = {
    "entity_lookup": "EL",
    "structured_filter": "SF",
    "relational": "RL",
    "multi_hop": "MH",
    "semantic": "SEM",
    "mixed": "MIX",
}


@dataclass
class QuerySpec:
    spec_id: str
    category: str
    query: str
    relevance_criteria: str
    annotation_method: str
    labels: list[dict[str, Any]] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    relation: dict[str, Any] = field(default_factory=dict)
    semantic_criterion: str = ""
    hard_filters: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    must_include: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_draft(self) -> dict[str, Any]:
        return {
            "query_id": self.spec_id,
            "query": self.query,
            "category": self.category,
            "answerable": True,
            "language": "id",
            "corpus_version": "ddragon_7_11_0",
            "relevance_criteria": self.relevance_criteria,
            "annotation": {
                "method": self.annotation_method,
                "filters": self.filters,
                "hard_filters": self.hard_filters,
                "relation": self.relation,
                "semantic_criterion": self.semantic_criterion,
                "evidence": self.evidence,
                "must_include": self.must_include,
                **self.metadata,
            },
            "silver_labels": list(self.labels),
            "query_status": "generated" if not self.labels else "annotated",
            "verification": {"status": "unverified", "reviewer": None, "notes": []},
        }


def _rotate(items: list[str], n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    pool = list(items)
    rng.shuffle(pool)
    return pool[:n]


def _type_text(value: str) -> str:
    return {
        "Unit": "unit",
        "Spell": "spell",
        "Landmark": "landmark",
        "Equipment": "equipment",
    }.get(value, value.lower())


def _describe_filters(filters: dict[str, Any]) -> str:
    parts: list[str] = []
    if filters.get("type"):
        parts.append(_type_text(str(filters["type"])))
    else:
        parts.append("kartu")
    if filters.get("region"):
        parts.append(f"dari region {filters['region']}")
    if filters.get("keyword"):
        parts.append(f"dengan keyword {filters['keyword']}")
    if filters.get("subtype"):
        parts.append(f"dengan subtype {filters['subtype']}")
    if filters.get("rarity"):
        parts.append(f"dengan rarity {filters['rarity']}")
    if filters.get("format"):
        parts.append(f"yang tersedia di format {filters['format']}")
    if filters.get("spell_speed"):
        parts.append(f"dengan spell speed {filters['spell_speed']}")
    if filters.get("set"):
        parts.append(f"dari set {filters['set']}")
    if filters.get("min_cost") is not None:
        parts.append(f"dengan cost minimal {filters['min_cost']}")
    if filters.get("max_cost") is not None:
        parts.append(f"dengan cost maksimal {filters['max_cost']}")
    if filters.get("min_attack") is not None:
        parts.append(f"dengan attack minimal {filters['min_attack']}")
    if filters.get("max_attack") is not None:
        parts.append(f"dengan attack maksimal {filters['max_attack']}")
    if filters.get("min_health") is not None:
        parts.append(f"dengan health minimal {filters['min_health']}")
    if filters.get("max_health") is not None:
        parts.append(f"dengan health maksimal {filters['max_health']}")
    return " ".join(parts)


def _filter_text(filters: dict[str, Any]) -> str:
    return json.dumps(filters, ensure_ascii=False, sort_keys=True)


def _entity_specs(corpus: Corpus) -> list[QuerySpec]:
    candidates = [
        c
        for c in corpus.cards
        if c.get("collectible") and c.get("name") and c.get("type")
    ]
    # Nama unik agar label identitas tidak bercampur varian dengan nama sama.
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for card in sorted(candidates, key=lambda c: str(c["name"])):
        name = str(card["name"])
        if name in seen:
            continue
        seen.add(name)
        unique.append(card)
    chosen = _rotate(unique, 20, seed=41)
    specs: list[QuerySpec] = []
    for i, card in enumerate(chosen):
        name = str(card["name"])
        type_value = str(card.get("type") or "")
        region = (card.get("regions") or [""])[0]
        rarity = str(card.get("rarity") or "")
        set_name = str(card.get("setDisplayName") or card.get("set") or "")
        variant = i % 5
        extra: dict[str, Any] = {}
        if variant == 0:
            query = f"Kartu apa yang bernama {name}?"
            criteria = f"Relevan jika nama kartu persis {name}."
        elif variant == 1:
            query = f"Sebutkan kartu {_type_text(type_value)} dengan nama {name}."
            criteria = f"Relevan jika nama kartu persis {name} dan tipenya {type_value}."
            extra["type"] = type_value
        elif variant == 2:
            query = f"Kartu dari region {region} yang bernama {name}."
            criteria = f"Relevan jika nama kartu persis {name} dan regionnya {region}."
            extra["region"] = region
        elif variant == 3:
            query = f"Kartu dengan rarity {rarity} yang bernama {name}."
            criteria = f"Relevan jika nama kartu persis {name} dan rarity-nya {rarity}."
            extra["rarity"] = rarity
        else:
            query = f"Kartu dari set {set_name} yang bernama {name}."
            criteria = f"Relevan jika nama kartu persis {name} dan set-nya {set_name}."
            extra["set_display"] = set_name

        codes = []
        for code in corpus.name_codes(name):
            card_by_code = corpus.card(code)
            if not extra:
                codes.append(code)
                continue
            if extra.get("type") and card_by_code.get("type") != extra["type"]:
                continue
            if extra.get("region") and extra["region"] not in (card_by_code.get("regions") or []):
                continue
            if extra.get("rarity") and card_by_code.get("rarity") != extra["rarity"]:
                continue
            if extra.get("set_display") and card_by_code.get("setDisplayName") != extra["set_display"]:
                continue
            codes.append(code)
        if not codes:
            continue
        specs.append(
            QuerySpec(
                spec_id="",
                category="entity_lookup",
                query=query,
                relevance_criteria=criteria,
                annotation_method="deterministic_rule",
                labels=[
                    label(code, method="deterministic_rule", evidence={"field": "name", "value": name})
                    for code in sorted(set(codes))
                ],
                filters={"name": name, **{k: v for k, v in extra.items() if k != "set_display"}},
                evidence={"field": "name", "value": name, "constraints": extra},
                must_include=[name],
            )
        )
        if len(specs) == 20:
            break
    return specs


def _structured_filter_specs(corpus: Corpus) -> list[QuerySpec]:
    regions = corpus.globals.get("regions") or []
    keywords = corpus.globals.get("keywords") or []
    subtypes = corpus.globals.get("subtypes") or []
    rarities = corpus.globals.get("rarities") or []
    formats = corpus.globals.get("formats") or []
    spell_speeds = corpus.globals.get("spellSpeeds") or []
    types = ["Unit", "Spell", "Landmark", "Equipment"]
    sets = sorted({str(c.get("setDisplayName")) for c in corpus.cards if c.get("setDisplayName")})

    candidates: list[dict[str, Any]] = []
    for region in regions:
        for type_value in types:
            candidates.append({"region": region, "type": type_value})
    for region in regions:
        for keyword in keywords[:20]:
            candidates.append({"region": region, "keyword": keyword})
    for type_value in types:
        for keyword in keywords[:20]:
            candidates.append({"type": type_value, "keyword": keyword})
    for type_value in types:
        for cost in (1, 2, 3, 4, 5, 6):
            candidates.append({"type": type_value, "max_cost": cost})
    for type_value in types:
        for rarity in rarities:
            candidates.append({"type": type_value, "rarity": rarity})
    for region in regions:
        for subtype in subtypes[:20]:
            candidates.append({"region": region, "subtype": subtype})
    for type_value in types:
        for fmt in formats:
            candidates.append({"type": type_value, "format": fmt})
    for type_value in types:
        for speed in spell_speeds:
            candidates.append({"type": type_value, "spell_speed": speed})
    for keyword in keywords[:20]:
        for cost in (2, 3, 4):
            candidates.append({"keyword": keyword, "max_cost": cost})
    for type_value in types:
        for attack in (3, 5, 7):
            candidates.append({"type": type_value, "min_attack": attack, "min_health": attack})
    for set_name in sets:
        for type_value in types:
            candidates.append({"set": set_name, "type": type_value})

    seen: set[str] = set()
    selected: list[tuple[dict[str, Any], int]] = []
    for filters in candidates:
        key = _filter_text(filters)
        if key in seen:
            continue
        seen.add(key)
        matched = corpus.filter_cards(filters)
        if 3 <= len(matched) <= 60:
            selected.append((filters, len(matched)))
        if len(selected) >= 60:
            break

    rng = random.Random(53)
    rng.shuffle(selected)
    selected = selected[:20]
    specs: list[QuerySpec] = []
    templates = [
        "Cari {desc}.",
        "Sebutkan {desc}.",
        "Tampilkan daftar {desc}.",
        "Berikan daftar {desc}.",
    ]
    for i, (filters, _) in enumerate(selected):
        desc = _describe_filters(filters)
        query = templates[i % len(templates)].format(desc=desc)
        criteria = "Relevan jika kartu memenuhi semua kondisi: " + ", ".join(
            f"{key}={value}" for key, value in sorted(filters.items())
        ) + "."
        matched = corpus.filter_cards(filters)
        specs.append(
            QuerySpec(
                spec_id="",
                category="structured_filter",
                query=query,
                relevance_criteria=criteria,
                annotation_method="deterministic_rule",
                labels=[
                    label(
                        str(card["cardCode"]),
                        method="deterministic_rule",
                        evidence={"filters": filters},
                    )
                    for card in matched
                ],
                filters=filters,
                evidence={"filters": filters},
                must_include=[str(v) for v in filters.values() if isinstance(v, str)],
            )
        )
    return specs


def _relational_specs(corpus: Corpus) -> list[QuerySpec]:
    specs: list[QuerySpec] = []
    used: set[tuple[str, str]] = set()
    used_queries: set[str] = set()

    def add(
        code: str,
        role: str,
        query: str,
        criteria: str,
        targets: list[str],
        method: str,
    ) -> None:
        if not targets:
            return
        key = (code, role)
        if key in used:
            return
        card = corpus.card(code)
        query_text = query.format(name=card.get("name"))
        if query_text in used_queries:
            return
        used.add(key)
        used_queries.add(query_text)
        specs.append(
            QuerySpec(
                spec_id="",
                category="relational",
                query=query_text,
                relevance_criteria=criteria.format(name=card.get("name")),
                annotation_method=method,
                labels=[
                    label(target, method=method, evidence={"source": code, "role": role})
                    for target in sorted(set(targets))
                ],
                relation={"source": code, "role": role},
                evidence={"source": code, "role": role},
                must_include=[str(card.get("name"))],
            )
        )

    # Level-up: 5.
    for card in corpus.cards:
        targets = corpus.relation_targets(card["cardCode"], "LEVELS_INTO")
        add(
            card["cardCode"],
            "LEVELS_INTO",
            "level 2 dari {name}",
            "Relevan jika kartu adalah varian level 2 yang menjadi target edge LEVELS_INTO dari {name}.",
            targets,
            "associated_role",
        )
        if sum(1 for s in specs if s.relation.get("role") == "LEVELS_INTO") >= 5:
            break

    # Champion spell: 5.
    for card in corpus.cards:
        targets = corpus.relation_targets(card["cardCode"], "CHAMPION_SPELL")
        add(
            card["cardCode"],
            "CHAMPION_SPELL",
            "spell champion dari {name}",
            "Relevan jika kartu adalah spell champion yang menjadi target edge CHAMPION_SPELL dari {name}.",
            targets,
            "associated_role",
        )
        if sum(1 for s in specs if s.relation.get("role") == "CHAMPION_SPELL") >= 5:
            break

    # References: 5.
    for card in corpus.cards:
        sources = corpus.references_to(card["cardCode"])
        add(
            card["cardCode"],
            "REFERENCES_IN",
            "kartu yang menyebut {name}",
            "Relevan jika kartu adalah sumber edge REFERENCES yang menyebut {name}.",
            sources,
            "markup_reference",
        )
        if sum(1 for s in specs if s.relation.get("role") == "REFERENCES_IN") >= 5:
            break

    # Associated roles lain: 5.
    role_labels = {
        "SPELL": "spell",
        "TOKEN_OR_UNIT": "unit atau token",
        "SAME_FAMILY": "kartu satu keluarga",
        "SKILL": "skill",
        "TRAP": "trap",
        "LANDMARK": "landmark",
        "EQUIPMENT": "equipment",
    }
    for role, role_text in role_labels.items():
        for card in corpus.cards:
            targets = corpus.relation_targets(card["cardCode"], role)
            add(
                card["cardCode"],
                role,
                f"kartu {role_text} yang terkait dengan {{name}}",
                f"Relevan jika kartu adalah target edge ASSOCIATED_WITH role {role} dari {{name}}.",
                targets,
                "associated_role",
            )
            if sum(1 for s in specs if s.relation.get("role") not in {"LEVELS_INTO", "CHAMPION_SPELL", "REFERENCES_IN"}) >= 5:
                break
        if sum(1 for s in specs if s.relation.get("role") not in {"LEVELS_INTO", "CHAMPION_SPELL", "REFERENCES_IN"}) >= 5:
            break
    return specs[:20]


def _multi_hop_specs(corpus: Corpus) -> list[QuerySpec]:
    specs: list[QuerySpec] = []
    used: set[tuple[str, str]] = set()

    def add(code: str, path: str, query: str, criteria: str, targets: list[str], method: str) -> None:
        if not targets or (code, path) in used:
            return
        used.add((code, path))
        card = corpus.card(code)
        query_text = query.format(name=card.get("name"))
        specs.append(
            QuerySpec(
                spec_id="",
                category="multi_hop",
                query=query_text,
                relevance_criteria=criteria.format(name=card.get("name")),
                annotation_method=method,
                labels=[
                    label(target, method=method, evidence={"source": code, "path": path})
                    for target in sorted(set(targets))
                ],
                relation={"source": code, "path": path},
                evidence={"source": code, "path": path},
                must_include=[str(card.get("name"))],
            )
        )

    # 5: associated -> references.
    role_queries = [
        ("LEVELS_INTO", "level 2"),
        ("CHAMPION_SPELL", "spell champion"),
        ("SPELL", "spell"),
        ("TOKEN_OR_UNIT", "unit terkait"),
        ("SKILL", "skill"),
    ]
    for role, role_text in role_queries:
        for card in corpus.cards:
            sources: set[str] = set()
            for target in corpus.relation_targets(card["cardCode"], role):
                sources.update(corpus.references_to(target))
            add(
                card["cardCode"],
                f"assoc:{role}->ref",
                f"kartu yang menyebut {role_text} dari {{name}}",
                f"Relevan jika kartu menyebut target edge {role} dari {{name}}.",
                sorted(sources),
                "markup_reference",
            )
            if sum(1 for s in specs if s.evidence.get("path", "").startswith("assoc:")) >= 5:
                break
        if sum(1 for s in specs if s.evidence.get("path", "").startswith("assoc:")) >= 5:
            break

    # 5: references -> references.
    for card in corpus.cards:
        targets: set[str] = set()
        for mid in corpus.references_to(card["cardCode"]):
            targets.update(corpus.references_to(mid))
        add(
            card["cardCode"],
            "ref->ref",
            "kartu yang menyebut kartu yang menyebut {name}",
            "Relevan jika kartu menyebut kartu lain yang juga menyebut {name}.",
            sorted(targets),
            "markup_reference",
        )
        if sum(1 for s in specs if s.evidence.get("path") == "ref->ref") >= 5:
            break

    # 5: references -> associated.
    for card in corpus.cards:
        targets: set[str] = set()
        for mid in corpus.references_to(card["cardCode"]):
            for edge in corpus.out_edges.get(mid, []):
                if edge.get("rel") == "ASSOCIATED_WITH":
                    target = str(edge.get("dstKey") or "")
                    if target:
                        targets.add(target)
        add(
            card["cardCode"],
            "ref->assoc",
            "kartu yang terkait dengan kartu yang menyebut {name}",
            "Relevan jika kartu terkait melalui ASSOCIATED_WITH dengan kartu yang menyebut {name}.",
            sorted(targets),
            "associated_role",
        )
        if sum(1 for s in specs if s.evidence.get("path") == "ref->assoc") >= 5:
            break

    # 5: associated -> associated.
    for card in corpus.cards:
        targets: set[str] = set()
        for mid in corpus.relation_targets(card["cardCode"], "LEVELS_INTO") + corpus.relation_targets(card["cardCode"], "CHAMPION_SPELL"):
            for edge in corpus.out_edges.get(mid, []):
                if edge.get("rel") == "ASSOCIATED_WITH":
                    target = str(edge.get("dstKey") or "")
                    if target:
                        targets.add(target)
        add(
            card["cardCode"],
            "assoc->assoc",
            "kartu yang terkait dengan level 2 atau spell champion dari {name}",
            "Relevan jika kartu terkait melalui ASSOCIATED_WITH dengan varian level 2 atau spell champion dari {name}.",
            sorted(targets),
            "associated_role",
        )
        if sum(1 for s in specs if s.evidence.get("path") == "assoc->assoc") >= 5:
            break

    return specs[:20]


SEMANTIC_EFFECTS: list[dict[str, Any]] = [
    {"criterion": "kartu yang membekukan musuh", "hint": ["frostbite"]},
    {"criterion": "kartu yang membuat musuh stun", "hint": ["stun"]},
    {"criterion": "kartu yang menarik kartu", "hint": ["draw"]},
    {"criterion": "kartu yang memberi Barrier", "hint": ["barrier"]},
    {"criterion": "kartu yang memanggil unit lain", "hint": ["summon"]},
    {"criterion": "kartu yang menyembuhkan Nexus", "hint": ["heal", "healing"]},
    {"criterion": "kartu yang memberi Elusive", "hint": ["elusive"]},
    {"criterion": "kartu yang menghapus unit", "hint": ["obliterate", "kill"]},
    {"criterion": "kartu yang mengembalikan unit ke hand", "hint": ["recall", "return"]},
    {"criterion": "kartu yang memberi SpellShield", "hint": ["spellshield"]},
    {"criterion": "kartu yang mengurangi cost", "hint": ["reduce", "cost"]},
    {"criterion": "kartu yang memberi Lifesteal", "hint": ["lifesteal"]},
    {"criterion": "kartu yang memberi Overwhelm", "hint": ["overwhelm"]},
    {"criterion": "kartu yang memberi Challenger", "hint": ["challenger"]},
    {"criterion": "kartu yang memberi Tough", "hint": ["tough"]},
    {"criterion": "kartu yang memberi Fearsome", "hint": ["fearsome"]},
    {"criterion": "kartu yang memberi Quick Attack", "hint": ["quick attack"]},
    {"criterion": "kartu yang memberi Regeneration", "hint": ["regeneration"]},
    {"criterion": "kartu yang memberi Scout", "hint": ["scout"]},
    {"criterion": "kartu yang memberi Augment", "hint": ["augment"]},
]


def _has_hint(corpus: Corpus, hints: list[str]) -> bool:
    for card in corpus.cards:
        text = (card.get("descriptionRaw") or "").lower()
        if any(hint.lower() in text for hint in hints):
            return True
    return False


def _semantic_specs(corpus: Corpus) -> list[QuerySpec]:
    specs: list[QuerySpec] = []
    for effect in SEMANTIC_EFFECTS:
        if not _has_hint(corpus, effect["hint"]):
            continue
        criterion = effect["criterion"]
        specs.append(
            QuerySpec(
                spec_id="",
                category="semantic",
                query=criterion,
                relevance_criteria=(
                    f"Relevan jika kartu itu sendiri menghasilkan efek: {criterion}. "
                    "Kartu yang hanya menyebut kata terkait tanpa melakukan efek tersebut tidak relevan."
                ),
                annotation_method="llm_annotation",
                semantic_criterion=criterion,
                evidence={"hint_terms": effect["hint"], "annotation": "exhaustive"},
                metadata={"expected_annotation": "exhaustive"},
            )
        )
    return specs[:20]


def _mixed_specs(corpus: Corpus) -> list[QuerySpec]:
    """Mixed query harus punya minimal satu kandidat yang Cocok dengan hard filter
    dan punya petunjuk efek. Ini mencegah query seperti equipment Shadow Isles
    yang membekukan musuh, yang tidak punya kandidat sama sekali.
    """
    specs: list[QuerySpec] = []
    used_filters: set[str] = set()
    used_queries: set[str] = set()

    for effect in SEMANTIC_EFFECTS:
        if not _has_hint(corpus, effect["hint"]):
            continue
        effect_cards = [
            card
            for card in corpus.cards
            if any(
                hint.lower()
                in (
                    (card.get("descriptionRaw") or "")
                    + " "
                    + (card.get("levelupDescriptionRaw") or "")
                ).lower()
                for hint in effect["hint"]
            )
        ]
        effect_codes = {str(card["cardCode"]) for card in effect_cards}
        candidates: list[tuple[int, int, dict[str, Any]]] = []
        hint_keys = {hint.lower() for hint in effect["hint"]}
        for card in effect_cards:
            regions = [r for r in (card.get("regions") or []) if r and r != "None"]
            type_value = card.get("type")
            keywords = [
                k
                for k in (card.get("keywords") or [])
                if k and k != "Missing Translation" and k.lower() not in hint_keys
            ]
            rarity = card.get("rarity")
            options: list[dict[str, Any]] = []
            if regions and type_value and type_value != "None":
                options.append({"region": regions[0], "type": type_value})
            for keyword in keywords[:2]:
                if regions:
                    options.append({"region": regions[0], "keyword": keyword})
                if type_value and type_value != "None":
                    options.append({"type": type_value, "keyword": keyword})
            if regions:
                options.append({"region": regions[0]})
            if type_value and type_value != "None":
                options.append({"type": type_value})
            if regions and rarity and rarity != "None":
                options.append({"region": regions[0], "rarity": rarity})
            for filters in options:
                matched = corpus.filter_cards(filters)
                if not (3 <= len(matched) <= 60):
                    continue
                hit = len({str(c["cardCode"]) for c in matched} & effect_codes)
                if hit:
                    candidates.append((hit, len(matched), filters))
        if not candidates:
            continue
        candidates.sort(key=lambda item: (-item[0], item[1], _filter_text(item[2])))
        chosen = None
        for _hit, _size, filters in candidates:
            key = _filter_text(filters)
            if key in used_filters:
                continue
            chosen = filters
            used_filters.add(key)
            break
        if chosen is None:
            continue
        desc = _describe_filters(chosen)
        effect_text = effect["criterion"].removeprefix("kartu yang ")
        query = f"{desc} yang {effect_text}"
        if query in used_queries:
            continue
        used_queries.add(query)
        specs.append(
            QuerySpec(
                spec_id="",
                category="mixed",
                query=query,
                relevance_criteria=(
                    f"Relevan jika kartu memenuhi filter "
                    f"{', '.join(f'{k}={v}' for k, v in sorted(chosen.items()))} "
                    f"dan juga menghasilkan efek: {effect['criterion']}."
                ),
                annotation_method="structured_and_llm",
                hard_filters=chosen,
                semantic_criterion=effect["criterion"],
                filters=chosen,
                evidence={
                    "hard_filters": chosen,
                    "hint_terms": effect["hint"],
                    "hint_matches": len(effect_codes),
                },
                metadata={"expected_annotation": "filtered_llm"},
            )
        )
        if len(specs) >= 20:
            break
    return specs[:20]


def build_specs(corpus: Corpus) -> list[QuerySpec]:
    builders = {
        "entity_lookup": _entity_specs,
        "structured_filter": _structured_filter_specs,
        "relational": _relational_specs,
        "multi_hop": _multi_hop_specs,
        "semantic": _semantic_specs,
        "mixed": _mixed_specs,
    }
    result: list[QuerySpec] = []
    for category in CATEGORIES:
        rows = builders[category](corpus)
        for index, spec in enumerate(rows[:20], start=1):
            spec.spec_id = f"{CATEGORY_PREFIX[category]}{index:02d}"
            result.append(spec)
    return result
