from __future__ import annotations

from src.retrieval.evaluated import EvaluatedRetriever


class FakeProvider:
    def search(self, driver, query, filters=None, *, limit=30):
        class Result:
            cards = [{"cardCode": "b"}, {"cardCode": "a"}]
            used_fallback = False

            def meta(self):
                return {"cypher_action": "query", "elapsed_ms": 1.0}

        return Result()


def test_evaluated_retriever_modes(monkeypatch):
    monkeypatch.setattr(
        "src.vector.search.vector_search",
        lambda *args, **kwargs: [{"cardCode": "a"}, {"cardCode": "c"}],
    )
    retriever = EvaluatedRetriever(
        driver=object(),
        qdrant=object(),
        provider=FakeProvider(),
        top_k=2,
    )
    ranked, latency, meta = retriever.run("q")
    assert ranked["vector"] == ["a", "c"]
    assert ranked["graph"] == ["b", "a"]
    assert ranked["hybrid"][0] == "a"
    assert set(meta) >= {"cypher_action", "elapsed_ms"}


def test_evaluated_retriever_hydrates_cards(monkeypatch):
    monkeypatch.setattr(
        "src.vector.search.vector_search",
        lambda *args, **kwargs: [{"cardCode": "a"}],
    )
    monkeypatch.setattr(
        "src.generation.cards.cards_by_code",
        lambda: {"a": {"cardCode": "a", "name": "A"}},
    )
    retriever = EvaluatedRetriever(
        driver=object(),
        qdrant=object(),
        provider=FakeProvider(),
        top_k=1,
    )
    result = retriever.retrieve("q", "vector")
    assert result.mode == "vector"
    assert result.codes == ["a"]
    assert result.cards == [{"cardCode": "a", "name": "A"}]


def test_hybrid_graph_and_vector_run_in_parallel(monkeypatch):
    import time

    class SlowProvider(FakeProvider):
        def search(self, driver, query, filters=None, *, limit=30):
            time.sleep(0.20)
            return super().search(driver, query, filters, limit=limit)

    def slow_vector(*args, **kwargs):
        time.sleep(0.20)
        return [{"cardCode": "a"}]

    monkeypatch.setattr("src.vector.search.vector_search", slow_vector)
    retriever = EvaluatedRetriever(
        driver=object(), qdrant=object(), provider=SlowProvider(), top_k=2
    )
    started = time.monotonic()
    ranked, latency, _ = retriever.run("q")
    elapsed = time.monotonic() - started
    assert ranked["hybrid"]
    assert elapsed < 0.38
    assert latency["hybrid"] < 350
