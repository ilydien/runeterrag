"""Pipeline jawaban RAG: rencana, bukti, sintesis, verifikasi ringan.

Alur ini menggantikan percabangan ad hoc di endpoint. Setiap pertanyaan
menghasilkan ``QueryPlan``, lalu ``EvidenceBundle``, lalu ``AnswerResult``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.api import llm
from src.generation.cards import card_detail_payload
from src.generation.definitions import definition_answer
from src.retrieval.intent import classify_intent
from src.retrieval.modes import MODES, retrieve

_ROUTE_LABELS = {
    "graph_references": "relasi REFERENCES",
    "graph_level_up": "relasi LEVELS_INTO",
    "graph_champion_spell": "relasi CHAMPION_SPELL",
    "graph_attributes": "filter atribut",
    "vector_fallback": "pencarian vector",
    "semantic": "pencarian semantic",
}

_ATTR_LABELS = {
    "region": "region",
    "type": "tipe",
    "keyword": "keyword",
    "cost": "cost",
}

_SAME_ATTRIBUTE_RE = re.compile(
    r"(?:kartu\s+)?(?:yang\s+)?(?:sama|sama-sama)\s+"
    r"(region|regionnya|tipe|type|keyword|kata\s+kunci|cost|biaya)(?:nya)?\s+"
    r"(?:dengan|dari)\s+(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryPlan:
    query: str
    operation: str
    answer_type: str
    filters: dict[str, Any] = field(default_factory=dict)
    entity_name: str | None = None
    entity_code: str | None = None
    attribute: str | None = None
    attribute_value: Any = None


@dataclass
class EvidenceBundle:
    cards: list[dict[str, Any]]
    route: str
    filters: dict[str, Any]


@dataclass
class AnswerResult:
    answer: str
    cards: list[dict[str, Any]]
    answer_type: str
    llm_used: bool
    route: str
    filters: dict[str, Any]
    blocks: list[dict[str, Any]] = field(default_factory=list)
    retrieval_mode: str = "hybrid"


def _same_attribute_plan(query: str, filters: dict[str, Any]) -> QueryPlan | None:
    match = _SAME_ATTRIBUTE_RE.search(query)
    if not match:
        return None
    attribute = match.group(1).lower()
    attribute = {
        "regionnya": "region",
        "type": "type",
        "kata kunci": "keyword",
        "biaya": "cost",
    }.get(attribute, attribute)
    target = match.group(2).strip().strip(" ?!.,;:")
    detail = card_detail_payload(target)
    if not detail:
        return None
    card = detail["cards"][0]
    value: Any = None
    target_filters: dict[str, Any] = {}
    if attribute == "region":
        regions = card.get("regions") or []
        if not regions:
            return None
        value = regions[0]
        target_filters = {"region": value}
    elif attribute == "type":
        value = card.get("type")
        if not value:
            return None
        target_filters = {"type": value}
    elif attribute == "keyword":
        keywords = card.get("keywords") or []
        if not keywords:
            return None
        value = keywords[0]
        target_filters = {"keyword": value}
    elif attribute == "cost":
        value = card.get("cost")
        if value is None:
            return None
        target_filters = {"min_cost": value, "max_cost": value}
    else:
        return None
    return QueryPlan(
        query=query,
        operation="filter",
        answer_type="list",
        filters={**filters, **target_filters},
        entity_name=str(card.get("name") or target),
        entity_code=str(card.get("cardCode") or ""),
        attribute=attribute,
        attribute_value=value,
    )


def plan_query(query: str, filters: dict[str, Any] | None = None) -> QueryPlan:
    filters = dict(filters or {})
    if definition_answer(query):
        return QueryPlan(query, "definition", "definition", filters=filters)

    same = _same_attribute_plan(query, filters)
    if same:
        return same

    detail = card_detail_payload(query)
    if detail:
        card = detail["cards"][0]
        return QueryPlan(
            query,
            "card",
            "card",
            entity_name=str(card.get("name") or ""),
            entity_code=str(card.get("cardCode") or ""),
        )

    decision = classify_intent(query, filters)
    intent = str(decision.get("intent") or "semantic")
    target_name = decision.get("target_name")
    target_code = decision.get("target_code")
    if intent in {"references", "level_up", "champion_spell"}:
        return QueryPlan(
            query,
            "relation",
            "relation",
            filters=filters,
            entity_name=target_name,
            entity_code=target_code,
        )
    if intent == "out_of_scope":
        return QueryPlan(query, "refusal", "refusal", filters=filters)
    if intent == "structured":
        return QueryPlan(query, "filter", "list", filters=filters)
    return QueryPlan(query, "semantic", "semantic", filters=filters)


def resolve(
    plan: QueryPlan,
    *,
    driver: Any,
    top_k: int,
    retrieval_mode: str = "hybrid",
    graph_provider: Any | None = None,
) -> EvidenceBundle:
    if retrieval_mode not in MODES:
        raise ValueError(f"mode retrieval tidak dikenal: {retrieval_mode}")
    if plan.operation == "card":
        detail = card_detail_payload(plan.query)
        return EvidenceBundle(detail["cards"] if detail else [], "card", plan.filters)
    if plan.operation == "refusal":
        return EvidenceBundle([], "refusal", plan.filters)
    cards = retrieve(
        plan.query,
        retrieval_mode,
        filters=plan.filters,
        driver=driver,
        top_k=top_k,
        graph_provider=graph_provider,
    )
    return EvidenceBundle(cards, retrieval_mode, plan.filters)


def _join_cards(cards: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"{card.get('name')} ({card.get('cardCode') or card.get('card_code')})"
        for card in cards
        if card.get("name")
    )


def _card_blocks(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for card in cards[:2]:
        code = card.get("cardCode") or card.get("card_code") or "?"
        name = card.get("name") or "Kartu"
        card_type = card.get("type") or "kartu"
        regions = ", ".join(card.get("regions") or []) or "Netral"
        blocks.append({"type": "heading", "text": f"{name} ({code})"})
        items = [
            {"label": "Tipe", "value": card_type},
            {"label": "Region", "value": regions},
            {"label": "Cost", "value": card.get("cost", "—")},
        ]
        if card_type == "Unit":
            items.append(
                {
                    "label": "ATK / HP",
                    "value": f"{card.get('attack', 0)} / {card.get('health', 0)}",
                }
            )
        keywords = [str(item) for item in card.get("keywords") or [] if item]
        if keywords:
            items.append({"label": "Keyword", "value": ", ".join(keywords)})
        blocks.append({"type": "kv", "items": items})
        text = str(card.get("descriptionRaw") or "").strip()
        if text:
            blocks.append({"type": "text", "title": "Teks", "text": text})
        levelup = str(card.get("levelupDescriptionRaw") or "").strip()
        if levelup:
            blocks.append({"type": "text", "title": "Level up", "text": levelup})
    return blocks


def _paragraph_blocks(answer: str) -> list[dict[str, Any]]:
    parts = [part.strip() for part in re.split(r"\n\s*\n", answer) if part.strip()]
    return [{"type": "paragraph", "text": part} for part in (parts or [answer])]


def _filter_answer(plan: QueryPlan, cards: list[dict[str, Any]]) -> str:
    if plan.attribute:
        label = _ATTR_LABELS.get(plan.attribute, plan.attribute)
        entity = plan.entity_name or "kartu sumber"
        return (
            f"Kartu dengan {label} yang sama dengan {entity} "
            f"({plan.attribute_value}): {_join_cards(cards)}."
        )
    return f"Kartu yang cocok dengan filter: {_join_cards(cards)}."


def _relation_answer(plan: QueryPlan, cards: list[dict[str, Any]]) -> str:
    if not cards:
        return "Bukti tidak cukup."
    if plan.entity_name and plan.operation == "relation":
        if plan.answer_type == "relation":
            return (
                f"Kartu yang berhubungan dengan {plan.entity_name}: "
                f"{_join_cards(cards)}."
            )
    return f"Kartu yang relevan: {_join_cards(cards)}."


def _semantic_answer(plan: QueryPlan, cards: list[dict[str, Any]]) -> tuple[str, bool]:
    if not cards:
        return "Bukti tidak cukup.", False
    generated = llm.generate_answer(plan.query, cards, operation="semantic")
    if generated:
        return generated, True
    return f"Kartu yang relevan: {_join_cards(cards)}.", False


def _llm_or_fallback(
    plan: QueryPlan,
    cards: list[dict[str, Any]],
    fallback: str,
    *,
    operation: str,
    context_text: str | None = None,
) -> tuple[str, bool]:
    """Coba LLM, verifikasi sitasi, lalu fallback deterministik."""
    generated = llm.generate_answer(
        plan.query,
        cards,
        operation=operation,
        context_text=context_text,
    )
    if generated:
        invalid = verify_citations(generated, cards)
        if invalid:
            generated = llm.generate_answer(
                plan.query,
                cards,
                operation=operation,
                context_text=context_text,
                strict=True,
            )
            invalid = verify_citations(generated or "", cards) if generated else []
        if generated and not invalid:
            return generated, True
    return fallback, False


def verify_citations(answer: str, cards: list[dict[str, Any]]) -> list[str]:
    """Kembalikan kode yang disebut jawaban tetapi tidak ada di evidence."""
    allowed = {
        str(card.get("cardCode") or card.get("card_code"))
        for card in cards
        if card.get("cardCode") or card.get("card_code")
    }
    cited = set(re.findall(r"\b\d{2}[A-Z]{2}\d{3}(?:T\d+)?\b", answer))
    return sorted(cited - allowed)


def answer_query(
    query: str,
    filters: dict[str, Any] | None,
    *,
    driver: Any,
    top_k: int = 10,
    retrieval_mode: str = "hybrid",
    graph_provider: Any | None = None,
) -> AnswerResult:
    plan = plan_query(query, filters)
    evidence = resolve(
        plan,
        driver=driver,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        graph_provider=graph_provider,
    )
    cards = evidence.cards
    llm_used = False
    blocks: list[dict[str, Any]] = []

    if plan.operation == "definition":
        definition = definition_answer(query)
        fallback = definition or "Bukti tidak cukup."
        answer, llm_used = _llm_or_fallback(
            plan,
            cards,
            fallback,
            operation="definition",
            context_text=definition,
        )
        blocks = _paragraph_blocks(answer)
    elif plan.operation == "card":
        detail = card_detail_payload(query)
        fallback = detail["answer"] if detail else "Bukti tidak cukup."
        answer, llm_used = _llm_or_fallback(
            plan,
            cards,
            fallback,
            operation="card",
        )
        blocks = (
            _paragraph_blocks(answer)
            if llm_used
            else (_card_blocks(cards) if detail else _paragraph_blocks(answer))
        )
    elif plan.operation == "relation":
        if not cards:
            answer = "Bukti tidak cukup."
            plan = QueryPlan(
                query,
                "refusal",
                "refusal",
                filters=plan.filters,
                entity_name=plan.entity_name,
                entity_code=plan.entity_code,
            )
        else:
            fallback = _relation_answer(plan, cards)
            answer, llm_used = _llm_or_fallback(
                plan,
                cards,
                fallback,
                operation="relation",
            )
        blocks = _paragraph_blocks(answer)
    elif plan.operation == "filter":
        if not cards:
            answer = "Bukti tidak cukup."
            plan = QueryPlan(query, "refusal", "refusal", filters=plan.filters)
        else:
            fallback = _filter_answer(plan, cards)
            answer, llm_used = _llm_or_fallback(
                plan,
                cards,
                fallback,
                operation="filter",
            )
        blocks = _paragraph_blocks(answer)
    elif plan.operation == "refusal":
        answer = "Bukti tidak cukup."
        blocks = [{"type": "paragraph", "text": answer}]
    else:
        if not cards:
            answer = "Bukti tidak cukup."
            plan = QueryPlan(
                query,
                "refusal",
                "refusal",
                filters=plan.filters,
                entity_name=plan.entity_name,
                entity_code=plan.entity_code,
            )
        else:
            fallback = f"Kartu yang relevan: {_join_cards(cards)}."
            answer, llm_used = _llm_or_fallback(
                plan,
                cards,
                fallback,
                operation="semantic",
            )
        blocks = _paragraph_blocks(answer)

    return AnswerResult(
        answer=answer,
        cards=cards,
        answer_type=plan.answer_type,
        llm_used=llm_used,
        route=evidence.route,
        filters=evidence.filters,
        blocks=blocks,
        retrieval_mode=retrieval_mode,
    )
