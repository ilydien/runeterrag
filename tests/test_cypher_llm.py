from __future__ import annotations

import json

import pytest
from neo4j.exceptions import CypherSyntaxError

from src.retrieval import cypher_llm
from src.retrieval.cypher_cache import CypherCache
from src.retrieval.cypher_validate import validate_cypher
from src.retrieval.graph_provider import LLMGraphProvider, RegexGraphProvider


def test_validate_rejects_write_and_missing_limit():
    errors = validate_cypher(
        "MATCH (c:Card) SET c.name = 'x' RETURN c",
        {},
    )
    assert any("SET" in error for error in errors)
    assert any("LIMIT" in error for error in errors)


def test_validate_accepts_read_only_query():
    errors = validate_cypher(
        "MATCH (c:Card) WHERE c.type = $type RETURN DISTINCT c LIMIT $limit",
        {"type": "Unit", "limit": 10},
    )
    assert errors == []


def test_parse_response_accepts_markdown_fence():
    generated = cypher_llm.parse_response(
        """```json
        {
          "action": "query",
          "intent": "structured",
          "cypher": "MATCH (c:Card) RETURN DISTINCT c LIMIT $limit",
          "params": {"limit": 10},
          "filters": {}
        }
        ```"""
    )
    assert generated.action == "query"
    assert generated.cypher.endswith("LIMIT $limit")


def test_build_messages_contains_schema_and_query():
    messages = cypher_llm.build_messages("level 2 dari Yasuo", top_k=10)
    assert messages[0]["role"] == "system"
    assert "Neo4j schema" in messages[0]["content"]
    assert "LEVELS_INTO" in messages[0]["content"]
    assert "level 2 dari Yasuo" in messages[-1]["content"]


def test_run_text_to_cypher_retries_on_syntax_error(monkeypatch):
    responses = [
        json.dumps(
            {
                "action": "query",
                "intent": "structured",
                "cypher": "MATCH (c:Card RETURN DISTINCT c LIMIT $limit",
                "params": {"limit": 10},
                "filters": {},
            }
        ),
        json.dumps(
            {
                "action": "query",
                "intent": "structured",
                "cypher": "MATCH (c:Card) RETURN DISTINCT c LIMIT $limit",
                "params": {"limit": 10},
                "filters": {},
            }
        ),
    ]
    calls = {"n": 0}

    def fake_chat(messages, **kwargs):
        value = responses[min(calls["n"], len(responses) - 1)]
        calls["n"] += 1
        return value

    def fake_execute(driver, generated, **kwargs):
        if calls["n"] == 1:
            raise CypherSyntaxError("syntax error")
        return [{"cardCode": "01IO015", "name": "Yasuo"}]

    monkeypatch.setattr(cypher_llm, "_chat", fake_chat)
    monkeypatch.setattr(cypher_llm, "execute_cypher", fake_execute)

    result = cypher_llm.run_text_to_cypher(
        object(),
        "level 2 dari Yasuo",
        top_k=10,
        max_retries=2,
    )
    assert result.attempts == 2
    assert result.cards[0]["cardCode"] == "01IO015"
    assert calls["n"] == 2


def test_cache_roundtrip(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = CypherCache(path)
    generated = cypher_llm.parse_response(
        json.dumps(
            {
                "action": "query",
                "intent": "structured",
                "cypher": "MATCH (c:Card) RETURN DISTINCT c LIMIT $limit",
                "params": {"limit": 10},
                "filters": {"type": "Unit"},
            }
        )
    )
    cache.put("unit", generated, {"type": "Unit"})
    loaded = CypherCache(path).get("unit", {"type": "Unit"})
    assert loaded is not None
    assert loaded.filters == {"type": "Unit"}


def test_chat_uses_openai_compatible_endpoint(monkeypatch):
    calls = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    def fake_post(url, headers, json, timeout):
        calls["url"] = url
        calls["headers"] = headers
        calls["payload"] = json
        return FakeResponse()

    monkeypatch.setattr(cypher_llm.httpx, "post", fake_post)
    monkeypatch.setattr(cypher_llm.config, "CYPHER_LLM_API_KEY", "test-key")
    monkeypatch.setattr(cypher_llm.config, "CYPHER_LLM_MODEL", "test-model")
    monkeypatch.setattr(
        cypher_llm.config,
        "CYPHER_LLM_BASE_URL",
        "https://example.test/v1",
    )
    monkeypatch.setattr(
        cypher_llm.config,
        "CYPHER_LLM_SESSION_ID",
        "test-session",
    )

    content = cypher_llm._chat([{"role": "user", "content": "hi"}])
    assert content == '{"ok": true}'
    assert calls["url"] == "https://example.test/v1/chat/completions"
    assert calls["headers"]["Authorization"] == "Bearer test-key"
    assert calls["headers"]["x-opencode-session"] == "test-session"
    assert calls["headers"]["User-Agent"].startswith("RuneTerraG/")
    assert calls["payload"]["model"] == "test-model"


def test_llm_provider_caches_generated_query(monkeypatch):
    from src.retrieval import graph_provider as gp
    from src.retrieval.cypher_llm import CypherQuery, CypherSearchResult

    generated = CypherQuery(
        action="query",
        intent="structured",
        cypher="MATCH (c:Card) RETURN DISTINCT c LIMIT $limit",
        params={"limit": 10},
        filters={"type": "Unit"},
    )
    calls = {"generate": 0, "execute": 0}

    def fake_run(driver, query, filters=None, **kwargs):
        calls["generate"] += 1
        return CypherSearchResult(
            cards=[{"cardCode": "A"}],
            generated=generated,
            attempts=1,
            latency_ms=1.0,
        )

    def fake_execute(driver, item, **kwargs):
        calls["execute"] += 1
        return [{"cardCode": "A"}]

    monkeypatch.setattr(gp, "llm_enabled", lambda: True)
    monkeypatch.setattr(gp, "run_text_to_cypher", fake_run)
    monkeypatch.setattr(gp, "execute_cypher", fake_execute)

    provider = gp.LLMGraphProvider()
    provider.search(object(), "unit", limit=10)
    provider.search(object(), "unit", limit=10)
    assert calls["generate"] == 1
    assert calls["execute"] == 1


def test_llm_provider_falls_back_when_disabled(monkeypatch):
    provider = LLMGraphProvider()
    calls = {"n": 0}

    def fake_search(self, driver, query, filters=None, *, limit=30):
        calls["n"] += 1
        from src.retrieval.graph_provider import GraphResult

        return GraphResult(
            cards=[{"cardCode": "A"}],
            provider="regex",
            filters={"type": "Unit"},
        )

    monkeypatch.setattr("src.retrieval.graph_provider.llm_enabled", lambda: False)
    monkeypatch.setattr(RegexGraphProvider, "search", fake_search)

    result = provider.search(object(), "unit", limit=10)
    assert result.used_fallback is True
    assert result.cards[0]["cardCode"] == "A"
    assert calls["n"] == 1
