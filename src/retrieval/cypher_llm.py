"""Text-to-Cypher untuk retrieval Graph/Hybrid.

Alur:
1. Bangun prompt role-based: system (schema + aturan), few-shot user/assistant,
   lalu user query.
2. Minta LLM mengembalikan JSON berisi Cypher read-only + params.
3. Validasi query, eksekusi lewat ``session.execute_read``.
4. Jika Cypher salah syntax, kirim error ke LLM dan coba lagi.

Modul ini tidak meng-embed kartu dan tidak menulis ke Neo4j.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
from neo4j.exceptions import CypherSyntaxError

from src.common import config
from src.retrieval.cypher_validate import (
    MAX_LIMIT,
    normalize_cypher,
    strip_code_fence,
    validate_cypher,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "cypher-v1"


class CypherLLMError(RuntimeError):
    """Kegagalan LLM/Cypher yang tidak bisa diperbaiki dengan retry format."""


class CypherValidationError(CypherLLMError):
    """Cypher/JSON tidak memenuhi kontrak; aman untuk dikirim balik ke LLM."""


@dataclass
class CypherQuery:
    action: str = "query"
    intent: str = "semantic"
    cypher: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    filters: dict[str, Any] = field(default_factory=dict)
    preserve_order: bool = False
    reason: str = ""
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CypherQuery":
        return cls(
            action=str(payload.get("action") or "query").lower(),
            intent=str(payload.get("intent") or "semantic"),
            cypher=normalize_cypher(str(payload.get("cypher") or "")),
            params=dict(payload.get("params") or {}),
            filters=dict(payload.get("filters") or {}),
            preserve_order=bool(payload.get("preserve_order", False)),
            reason=str(payload.get("reason") or ""),
            raw=str(payload.get("raw") or ""),
        )


@dataclass
class CypherSearchResult:
    cards: list[dict[str, Any]]
    generated: CypherQuery
    attempts: int
    latency_ms: float
    error: str | None = None

    def meta(self) -> dict[str, Any]:
        return {
            "cypher": self.generated.cypher,
            "cypher_params": self.generated.params,
            "cypher_filters": self.generated.filters,
            "cypher_action": self.generated.action,
            "cypher_intent": self.generated.intent,
            "cypher_preserve_order": self.generated.preserve_order,
            "cypher_attempts": self.attempts,
            "cypher_latency_ms": round(self.latency_ms, 3),
            "cypher_error": self.error,
        }


def enabled() -> bool:
    return bool(config.CYPHER_LLM_API_KEY and config.CYPHER_LLM_MODEL)


def _globals_values() -> dict[str, list[str]]:
    """Nilai valid dari globals untuk membantu model memilih nama exact."""
    result: dict[str, list[str]] = {
        "regions": [],
        "keywords": [],
        "subtypes": [],
        "formats": [],
        "rarities": [],
        "spell_speeds": [],
    }
    try:
        with config.GLOBALS_FILE.open(encoding="utf-8") as handle:
            data = json.load(handle)
        for key, source in (
            ("regions", "regions"),
            ("keywords", "keywords"),
            ("subtypes", "subtypes"),
            ("formats", "formats"),
            ("rarities", "rarities"),
            ("spell_speeds", "spellSpeeds"),
        ):
            values = []
            for item in data.get(source) or []:
                if isinstance(item, dict) and item.get("name"):
                    name = str(item["name"])
                    if name != "Missing Translation":
                        values.append(name)
            result[key] = sorted(set(values))
    except Exception:  # noqa: BLE001 - prompt tetap valid tanpa globals
        pass
    return result


def schema_context() -> str:
    values = _globals_values()
    values_json = json.dumps(values, ensure_ascii=False)
    return f"""
Neo4j schema RuneTerraG:

Node utama: (c:Card)
Properti Card yang boleh dipakai:
cardCode, name, type, supertype, cost, attack, health,
regions, keywords, subtypes, formats, setRef, rarity, spellSpeed,
collectible, hasNativeText, textStatus, descriptionRaw,
levelupDescriptionRaw, flavorText, cardFamily, isChampion, isBaseChampion, patch.

PENTING: field `set` di payload disimpan sebagai `setRef` di Neo4j.
`regions`, `keywords`, `subtypes`, dan `formats` adalah list properti.

Relasi:
(:Card)-[:IN_REGION]->(:Region)
(:Card)-[:HAS_KEYWORD]->(:Keyword)
(:Card)-[:HAS_SUBTYPE]->(:Subtype)
(:Card)-[:IN_SET]->(:CardSet)
(:Card)-[:HAS_RARITY]->(:Rarity)
(:Card)-[:AVAILABLE_IN]->(:Format)
(:Card)-[:HAS_SPELL_SPEED]->(:SpellSpeed)
(:Card)-[:ASSOCIATED_WITH {{role: "LEVELS_INTO"|"CHAMPION_SPELL"|"BACKREF_BASE"|"SAME_FAMILY"|"SKILL"|"TOKEN_OR_UNIT"|"SPELL"|"LANDMARK"|"TRAP"|"EQUIPMENT"|"OTHER"}}]->(:Card)
(:Card)-[:REFERENCES]->(:Card)
(:Card)-[:MENTIONS_KEYWORD]->(:Keyword)
(:Card)-[:MENTIONS_TERM]->(:VocabTerm)

Nilai valid dari globals (gunakan nama exact bila relevan):
{values_json}
""".strip()


SYSTEM_PROMPT = f"""Anda adalah ahli Neo4j Cypher untuk RuneTerraG, sebuah GraphRAG
kartu Legends of Runeterra.

Tugas Anda: menerjemahkan pertanyaan user menjadi SATU query Cypher read-only
yang mengembalikan node Card.

Aturan wajib:
- Hanya boleh MATCH, OPTIONAL MATCH, WITH, WHERE, RETURN, ORDER BY, LIMIT.
- Dilarang CREATE, MERGE, DELETE, SET, REMOVE, DROP, CALL, LOAD CSV, FOREACH,
  GRANT, REVOKE, ALTER, atau operasi tulis lainnya.
- Selalu kembalikan node Card sebagai variabel `c`, misalnya `RETURN DISTINCT c`.
- Selalu pakai `LIMIT $limit` dan sertakan `"limit"` di params.
- Jangan pernah menulis nilai user langsung di string Cypher; gunakan parameter
  `$nama` dan masukkan nilainya ke `params`.
- Jangan mengarang label, relationship, atau properti di luar schema.
- Jika pertanyaan membutuhkan relasi, gunakan edge yang tepat:
  - "menyebut", "references", "mentions" -> REFERENCES
  - "level 2", "level up", "naik level" -> ASSOCIATED_WITH role LEVELS_INTO
  - "spell champion", "champion spell" -> ASSOCIATED_WITH role CHAMPION_SPELL
- Jika pertanyaan murni semantic dan tidak punya batasan struktural yang aman,
  kembalikan action "fallback". Jangan memaksa query teks yang mengarang.
- Jika pertanyaan di luar cakupan data (win rate, deck, matchup, meta),
  kembalikan action "refuse".

{schema_context()}

Balas HANYA JSON valid dengan bentuk:
{{
  "action": "query" | "fallback" | "refuse",
  "intent": "structured" | "keyword" | "references" | "level_up" | "champion_spell" | "mixed" | "semantic" | "out_of_scope",
  "cypher": "MATCH ... RETURN DISTINCT c LIMIT $limit",
  "params": {{"limit": 50}},
  "filters": {{}},
  "preserve_order": false,
  "reason": "alasan singkat"
}}
""".strip()


_FEW_SHOT: list[dict[str, Any]] = [
    {
        "role": "user",
        "content": "unit Ionia dengan cost maksimal 2",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "structured",
                "cypher": (
                    "MATCH (c:Card) WHERE c.type = $type "
                    "AND $region IN c.regions AND c.cost <= $max_cost "
                    "RETURN DISTINCT c LIMIT $limit"
                ),
                "params": {
                    "type": "Unit",
                    "region": "Ionia",
                    "max_cost": 2,
                    "limit": 50,
                },
                "filters": {"type": "Unit", "region": "Ionia", "max_cost": 2},
                "preserve_order": False,
                "reason": "filter region, tipe, dan batas cost",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "spell Freljord dengan keyword Frostbite",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "keyword",
                "cypher": (
                    "MATCH (c:Card) WHERE c.type = $type "
                    "AND $region IN c.regions AND $keyword IN c.keywords "
                    "RETURN DISTINCT c LIMIT $limit"
                ),
                "params": {
                    "type": "Spell",
                    "region": "Freljord",
                    "keyword": "Frostbite",
                    "limit": 50,
                },
                "filters": {
                    "type": "Spell",
                    "region": "Freljord",
                    "keyword": "Frostbite",
                },
                "preserve_order": False,
                "reason": "filter tipe, region, dan keyword",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "kartu yang menyebut Living Shadow",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "references",
                "cypher": (
                    "MATCH (src:Card)-[:REFERENCES]->(target:Card "
                    "{cardCode: $target_code}) "
                    "RETURN DISTINCT src AS c LIMIT $limit"
                ),
                "params": {"target_code": "01IO009T1", "limit": 50},
                "filters": {},
                "preserve_order": True,
                "reason": "edge REFERENCES ke kartu target",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "level 2 dari Yasuo",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "level_up",
                "cypher": (
                    "MATCH (seed:Card {cardCode: $target_code})"
                    "-[:ASSOCIATED_WITH {role: 'LEVELS_INTO'}]->(c:Card) "
                    "RETURN DISTINCT c LIMIT $limit"
                ),
                "params": {"target_code": "01IO015", "limit": 50},
                "filters": {},
                "preserve_order": True,
                "reason": "edge ASSOCIATED_WITH role LEVELS_INTO",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "spell champion dari Yasuo",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "champion_spell",
                "cypher": (
                    "MATCH (seed:Card {cardCode: $target_code})"
                    "-[:ASSOCIATED_WITH {role: 'CHAMPION_SPELL'}]->(c:Card) "
                    "RETURN DISTINCT c LIMIT $limit"
                ),
                "params": {"target_code": "01IO015", "limit": 50},
                "filters": {},
                "preserve_order": True,
                "reason": "edge ASSOCIATED_WITH role CHAMPION_SPELL",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "unit Freljord yang membekukan musuh",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "query",
                "intent": "mixed",
                "cypher": (
                    "MATCH (c:Card) WHERE c.type = $type "
                    "AND $region IN c.regions "
                    "AND (toLower(coalesce(c.descriptionRaw, '')) CONTAINS "
                    "toLower($text) OR toLower(coalesce(c.levelupDescriptionRaw, '')) "
                    "CONTAINS toLower($text)) "
                    "RETURN DISTINCT c LIMIT $limit"
                ),
                "params": {
                    "type": "Unit",
                    "region": "Freljord",
                    "text": "membekukan musuh",
                    "limit": 50,
                },
                "filters": {"type": "Unit", "region": "Freljord"},
                "preserve_order": False,
                "reason": "filter struktural + pencarian teks",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "kartu yang membekukan musuh",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "fallback",
                "intent": "semantic",
                "reason": "tidak ada batasan struktural yang aman; serahkan ke vector",
            },
            ensure_ascii=False,
        ),
    },
    {
        "role": "user",
        "content": "win rate Yasuo di meta sekarang",
    },
    {
        "role": "assistant",
        "content": json.dumps(
            {
                "action": "refuse",
                "intent": "out_of_scope",
                "reason": "data deck/match/meta tidak tersedia",
            },
            ensure_ascii=False,
        ),
    },
]


def build_messages(
    query: str,
    filters: dict[str, Any] | None = None,
    *,
    top_k: int = 50,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_FEW_SHOT)
    context = {
        "query": query,
        "explicit_filters": filters or {},
        "top_k": top_k,
    }
    messages.append(
        {
            "role": "user",
            "content": (
                "Terjemahkan pertanyaan berikut menjadi Cypher. "
                "Gunakan explicit_filters hanya sebagai petunjuk; verifikasi "
                "terhadap query. Kembalikan JSON saja.\n"
                + json.dumps(context, ensure_ascii=False)
            ),
        }
    )
    return messages


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


def _chat(messages: list[dict[str, str]], *, max_tokens: int | None = None) -> str:
    if not enabled():
        raise CypherLLMError(
            "CYPHER_LLM_API_KEY/CYPHER_LLM_MODEL belum diisi"
        )
    base = config.CYPHER_LLM_BASE_URL.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {
        "model": config.CYPHER_LLM_MODEL,
        "temperature": config.CYPHER_LLM_TEMPERATURE,
        "max_tokens": max_tokens or config.CYPHER_LLM_MAX_TOKENS,
        "messages": messages,
        "stream": False,
    }
    try:
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {config.CYPHER_LLM_API_KEY}",
                "Content-Type": "application/json",
                "User-Agent": "RuneTerraG/0.1 (text-to-cypher)",
                "x-opencode-session": config.CYPHER_LLM_SESSION_ID,
            },
            json=payload,
            timeout=config.CYPHER_LLM_TIMEOUT,
        )
    except httpx.HTTPError as exc:
        raise CypherLLMError(f"request LLM gagal: {exc}") from exc

    if response.status_code >= 400:
        body = response.text[:500]
        raise CypherLLMError(f"LLM HTTP {response.status_code}: {body}")

    try:
        data = response.json()
        message = data["choices"][0]["message"]
        content = message.get("content")
        if not content:
            # Sebagian model reasoning mengosongkan content dan menaruh
            # jawaban di reasoning_content. parse_response tetap memilih JSON.
            content = message.get("reasoning_content") or message.get("reasoning")
    except Exception as exc:  # noqa: BLE001
        raise CypherLLMError(f"respons LLM tidak dikenali: {exc}") from exc
    text = _content_text(content).strip()
    if not text:
        raise CypherLLMError("respons LLM kosong")
    return text


def parse_response(content: str) -> CypherQuery:
    text = strip_code_fence(content)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise CypherValidationError("respons bukan JSON object")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise CypherValidationError(f"JSON tidak valid: {exc}") from exc
    if not isinstance(payload, dict):
        raise CypherValidationError("respons JSON harus object")
    if payload.get("params") is not None and not isinstance(payload["params"], dict):
        raise CypherValidationError("params harus object")
    if payload.get("filters") is not None and not isinstance(payload["filters"], dict):
        raise CypherValidationError("filters harus object")
    generated = CypherQuery.from_dict(payload)
    generated.raw = content
    if generated.action not in {"query", "fallback", "refuse"}:
        raise CypherValidationError(f"action tidak dikenal: {generated.action}")
    if generated.action == "query":
        generated.cypher = normalize_cypher(generated.cypher)
        if not generated.cypher:
            raise CypherValidationError("action=query tetapi cypher kosong")
        if not isinstance(generated.params, dict):
            raise CypherValidationError("params harus object")
        if not isinstance(generated.filters, dict):
            raise CypherValidationError("filters harus object")
    return generated


def generate_cypher(
    query: str,
    filters: dict[str, Any] | None = None,
    *,
    top_k: int = 50,
) -> CypherQuery:
    content = _chat(build_messages(query, filters, top_k=top_k))
    return parse_response(content)


def _dedupe_cards(cards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for card in cards:
        code = str(card.get("cardCode") or card.get("card_code") or "")
        if not code or code in seen:
            continue
        seen.add(code)
        payload = dict(card)
        payload["cardCode"] = code
        payload["card_code"] = code
        result.append(payload)
    return result


def execute_cypher(
    driver: Any,
    generated: CypherQuery,
    *,
    top_k: int = 50,
    max_limit: int = MAX_LIMIT,
) -> list[dict[str, Any]]:
    if generated.action != "query":
        return []
    params = dict(generated.params or {})
    limit = min(max(1, int(top_k)), max_limit)
    params["limit"] = limit
    generated.params = params
    errors = validate_cypher(generated.cypher, params, max_limit=max_limit)
    if errors:
        raise CypherValidationError("; ".join(errors))

    def work(tx: Any) -> list[Any]:
        return list(tx.run(generated.cypher, **params))

    with driver.session(database=config.NEO4J_DATABASE) as session:
        records = session.execute_read(work)

    cards: list[dict[str, Any]] = []
    for record in records:
        try:
            node = record["c"]
        except Exception as exc:  # noqa: BLE001
            raise CypherValidationError(
                "hasil Cypher tidak memiliki variabel `c`"
            ) from exc
        if node is not None:
            cards.append(dict(node))
    return _dedupe_cards(cards)


def _repair_message(attempt: int, error: str) -> str:
    return (
        f"Percobaan {attempt} gagal: {error}\n"
        "Perbaiki dan kembalikan HANYA JSON valid. "
        "Cypher harus read-only, memakai RETURN DISTINCT c, dan LIMIT $limit."
    )


def run_text_to_cypher(
    driver: Any,
    query: str,
    filters: dict[str, Any] | None = None,
    *,
    top_k: int = 50,
    max_retries: int | None = None,
) -> CypherSearchResult:
    attempts_allowed = (
        config.CYPHER_LLM_MAX_RETRIES if max_retries is None else max(0, int(max_retries))
    )
    messages = build_messages(query, filters, top_k=top_k)
    started = time.perf_counter()
    last_error = "unknown"
    last_content = ""

    for attempt in range(1, attempts_allowed + 2):
        content = _chat(messages)
        last_content = content
        try:
            generated = parse_response(content)
            if generated.action in {"fallback", "refuse"}:
                return CypherSearchResult(
                    cards=[],
                    generated=generated,
                    attempts=attempt,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            cards = execute_cypher(driver, generated, top_k=top_k)
            return CypherSearchResult(
                cards=cards,
                generated=generated,
                attempts=attempt,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        except CypherValidationError as exc:
            last_error = str(exc)
        except CypherSyntaxError as exc:
            last_error = str(exc)

        if attempt <= attempts_allowed:
            messages.append({"role": "assistant", "content": last_content})
            messages.append({"role": "user", "content": _repair_message(attempt, last_error)})

    raise CypherLLMError(
        f"Cypher gagal setelah {attempts_allowed + 1} percobaan: {last_error}"
    )


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    parser = argparse.ArgumentParser(description="Text-to-Cypher RuneTerraG.")
    parser.add_argument("--check", action="store_true", help="cek konfigurasi/API LLM")
    parser.add_argument("--query", help="query natural language")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args(argv)

    if args.check:
        print("provider:", config.CYPHER_PROVIDER)
        print("enabled:", enabled())
        print("model:", config.CYPHER_LLM_MODEL)
        print("base_url:", config.CYPHER_LLM_BASE_URL)
        if not enabled():
            print("API key/model belum diisi.")
            return 1
        content = _chat(
            [
                {
                    "role": "user",
                    "content": (
                        "Balas hanya JSON berikut, tanpa teks lain: "
                        '{"ok": true}'
                    ),
                }
            ],
            max_tokens=128,
        )
        print("response:", content[:500])
        return 0

    if not args.query:
        parser.error("butuh --query atau --check")
    from neo4j import GraphDatabase

    driver = GraphDatabase.driver(
        config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)
    )
    try:
        result = run_text_to_cypher(
            driver,
            args.query,
            top_k=args.top_k,
        )
        print(json.dumps(result.meta(), ensure_ascii=False, indent=2))
        print(
            json.dumps(
                [
                    {
                        "cardCode": card.get("cardCode"),
                        "name": card.get("name"),
                    }
                    for card in result.cards[: args.top_k]
                ],
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
