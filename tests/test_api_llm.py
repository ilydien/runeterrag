from __future__ import annotations

from src.api import llm
from src.generation.prompt import build_answer_messages


def card() -> dict:
    return {
        "cardCode": "01IO015",
        "name": "Yasuo",
        "type": "Unit",
        "regions": ["Ionia"],
        "cost": 4,
        "descriptionRaw": "When you Stun or Recall an enemy, I strike it.",
    }


def test_answer_prompt_contains_operation_and_context():
    messages = build_answer_messages(
        "unit Ionia",
        [card()],
        operation="filter",
    )
    assert messages[0]["role"] == "system"
    assert "Jenis jawaban: filter" in messages[-1]["content"]
    assert "01IO015" in messages[-1]["content"]


def test_generate_answer_uses_universal_headers(monkeypatch):
    calls = {}

    class FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "Jawaban (01IO015)."}}]}

    def fake_post(url, headers, json, timeout):
        calls["url"] = url
        calls["headers"] = headers
        calls["payload"] = json
        return FakeResponse()

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.config, "API_LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm.config, "API_LLM_MODEL", "test-model")
    monkeypatch.setattr(llm.config, "API_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setattr(llm.config, "API_LLM_SESSION_ID", "test-session")

    answer = llm.generate_answer("unit Ionia", [card()], operation="filter")
    assert answer == "Jawaban (01IO015)."
    assert calls["url"] == "https://example.test/v1/chat/completions"
    assert calls["headers"]["x-opencode-session"] == "test-session"
    assert calls["headers"]["User-Agent"].startswith("RuneTerraG/")
    assert calls["payload"]["model"] == "test-model"


def test_generate_answer_does_not_use_reasoning_content(monkeypatch):
    class FakeResponse:
        status_code = 200
        text = ""

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning_content": "proses berpikir",
                        }
                    }
                ]
            }

    monkeypatch.setattr(llm.httpx, "post", lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(llm.config, "API_LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm.config, "API_LLM_MODEL", "test-model")

    assert llm.generate_answer("q", [card()]) is None


def test_generate_answer_disabled_without_key(monkeypatch):
    monkeypatch.setattr(llm.config, "API_LLM_API_KEY", "")
    assert llm.generate_answer("q", [card()]) is None
