from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.api import main


class FakeRequest:
    app = SimpleNamespace(state=SimpleNamespace(driver=object()))


def test_query_request_accepts_only_evaluated_modes():
    for mode in ("vector", "graph", "hybrid"):
        assert main.QueryRequest(query="q", retrieval_mode=mode).retrieval_mode == mode
    with pytest.raises(ValidationError):
        main.QueryRequest(query="q", retrieval_mode="hybrid_expand")


def test_query_endpoint_returns_evaluated_metadata(monkeypatch):
    result = SimpleNamespace(
        answer="Answer.",
        blocks=[{"type": "paragraph", "text": "Answer."}],
        citations=["01IO001"],
        cards=[{"cardCode": "01IO001", "name": "Card"}],
        filters={},
        llm_used=True,
        answer_type="list",
        retrieval_mode="vector",
        response_status="normal",
        context_count=1,
        context_hash="abc",
        retrieval_meta={"retrieval_mode": "vector"},
        generation_model="test-model",
    )
    monkeypatch.setattr(main, "answer_query_evaluated", lambda *args, **kwargs: result)
    monkeypatch.setattr(main, "get_default_provider", lambda: object())
    response = main.hybrid_query(
        main.QueryRequest(query="q", retrieval_mode="vector"), FakeRequest()
    )
    assert response["retrieval_mode"] == "vector"
    assert response["response_status"] == "normal"
    assert response["context_hash"] == "abc"
    assert response["citations"] == ["01IO001"]
