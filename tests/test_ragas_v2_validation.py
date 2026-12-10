from __future__ import annotations

import asyncio
import json
import math

import pytest

from ragas.metrics._answer_relevance import ResponseRelevancePrompt

from benchmarks.v04.ragas_metrics import (
    TracedAnswerRelevancy,
    TracedFaithfulness,
)
from benchmarks.v04.ragas_prompts import HardenedResponseRelevancePrompt
from benchmarks.v04.ragas_trace import TraceCache
from benchmarks.v04.ragas_validation import (
    validate_nli_output,
    validate_relevance_outputs,
)


class Obj:
    def __init__(self, **values):
        self.__dict__.update(values)

    def model_dump(self):
        return {
            key: (
                value.model_dump()
                if isinstance(value, Obj)
                else value
            )
            for key, value in self.__dict__.items()
        }


class FakePrompt:
    def __init__(self, outputs: list[Obj]):
        self.outputs = outputs
        self.calls = 0

    def to_string(self, data):
        return "prompt"

    async def generate(self, **kwargs):
        output = self.outputs[min(self.calls, len(self.outputs) - 1)]
        self.calls += 1
        return output

    async def generate_multiple(self, **kwargs):
        self.calls += 1
        return self.outputs


class FakeEmbeddings:
    def embed_query(self, text):
        return [1.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]


def _judgments(statements: list[str], verdict: int = 1) -> Obj:
    return Obj(
        statements=[
            Obj(i=index, statement=value, verdict=verdict, reason="grounded")
            for index, value in enumerate(statements)
        ]
    )


def test_sf19_eight_supported_statements_score_one():
    statements = [f"Card {i} is a Shadow Isles Burst spell." for i in range(8)]
    metric = TracedFaithfulness(
        llm=object(),
        statement_generator_prompt=FakePrompt([Obj(statements=statements)]),
        nli_statements_prompt=FakePrompt([_judgments(statements)]),
    )
    score = asyncio.run(
        metric._ascore(
            {
                "user_input": "Shadow Isles Burst?",
                "response": "list",
                "retrieved_contexts": ["ctx"],
            },
            [],
        )
    )
    assert score == 1.0
    assert metric.statement_generator_prompt.calls == 1
    assert metric.nli_statements_prompt.calls == 1


def test_empty_statement_extraction_is_missing():
    metric = TracedFaithfulness(
        llm=object(),
        statement_generator_prompt=FakePrompt([Obj(statements=[])]),
        nli_statements_prompt=FakePrompt([_judgments([])]),
        max_validation_retries=2,
    )
    score = asyncio.run(
        metric._ascore(
            {"user_input": "q", "response": "a", "retrieved_contexts": ["ctx"]},
            [],
        )
    )
    assert math.isnan(score)
    assert metric.statement_generator_prompt.calls == 3


def test_retry_exhaustion_is_missing_not_zero():
    statements = ["A"]
    bad = Obj(
        statements=[Obj(i=0, statement="wrong", verdict=1, reason="grounded")]
    )
    metric = TracedFaithfulness(
        llm=object(),
        statement_generator_prompt=FakePrompt([Obj(statements=statements)]),
        nli_statements_prompt=FakePrompt([bad]),
        max_validation_retries=2,
    )
    score = asyncio.run(
        metric._ascore(
            {"user_input": "q", "response": "a", "retrieved_contexts": ["ctx"]},
            [],
        )
    )
    assert math.isnan(score)
    assert metric.nli_statements_prompt.calls == 3


def test_nli_validation_rejects_incomplete_duplicate_out_of_range_and_bad_verdict():
    statements = ["A", "B"]
    incomplete = Obj(statements=[Obj(i=0, statement="A", verdict=1, reason="ok")])
    duplicate = Obj(
        statements=[
            Obj(i=0, statement="A", verdict=1, reason="ok"),
            Obj(i=0, statement="B", verdict=1, reason="ok"),
        ]
    )
    out_of_range = Obj(
        statements=[
            Obj(i=0, statement="A", verdict=1, reason="ok"),
            Obj(i=2, statement="B", verdict=1, reason="ok"),
        ]
    )
    bad_verdict = Obj(
        statements=[
            Obj(i=0, statement="A", verdict=2, reason="ok"),
            Obj(i=1, statement="B", verdict=1, reason="ok"),
        ]
    )
    no_reason = Obj(
        statements=[
            Obj(i=0, statement="A", verdict=1, reason=""),
            Obj(i=1, statement="B", verdict=1, reason="ok"),
        ]
    )
    assert validate_nli_output(incomplete, statements)
    assert validate_nli_output(duplicate, statements)
    assert validate_nli_output(out_of_range, statements)
    assert validate_nli_output(bad_verdict, statements)
    assert validate_nli_output(no_reason, statements)


def test_relevance_requires_three_nonempty_binary_questions():
    good = [
        Obj(question="q0", noncommittal=0),
        Obj(question="q1", noncommittal=0),
        Obj(question="q2", noncommittal=1),
    ]
    assert validate_relevance_outputs(good, 3) == []
    assert validate_relevance_outputs(good[:2], 3)
    assert validate_relevance_outputs(
        [Obj(question="", noncommittal=0)] + good[1:], 3
    )
    assert validate_relevance_outputs(
        [Obj(question="q0", noncommittal=2)] + good[1:], 3
    )


def test_answer_relevancy_uses_three_questions_and_noncommittal_penalty():
    outputs = [
        Obj(question="q0", noncommittal=0),
        Obj(question="q1", noncommittal=0),
        Obj(question="q2", noncommittal=0),
    ]
    metric = TracedAnswerRelevancy(
        llm=object(),
        embeddings=FakeEmbeddings(),
        question_generation=FakePrompt(outputs),
        strictness=3,
    )
    score = asyncio.run(metric._ascore({"user_input": "q", "response": "a"}, []))
    assert score == 1.0

    noncommittal = [
        Obj(question="q0", noncommittal=1),
        Obj(question="q1", noncommittal=1),
        Obj(question="q2", noncommittal=1),
    ]
    metric = TracedAnswerRelevancy(
        llm=object(),
        embeddings=FakeEmbeddings(),
        question_generation=FakePrompt(noncommittal),
        strictness=3,
    )
    assert asyncio.run(metric._ascore({"user_input": "q", "response": "a"}, [])) == 0.0


def test_trace_cache_records_hit_and_miss(tmp_path):
    cache = TraceCache(str(tmp_path / "cache"))
    cache.set("known", 1)
    trace = {}
    with cache.bind(trace):
        assert cache.has_key("known") is True
        assert cache.has_key("missing") is False
    assert trace["cache"] == ["hit", "miss"]


def test_trace_writer_writes_valid_jsonl(tmp_path):
    from benchmarks.v04.ragas_trace import TraceWriter

    path = tmp_path / "traces.jsonl"
    writer = TraceWriter(path)
    writer.write({"query_id": "Q1", "score": None})
    assert json.loads(path.read_text()) == {"query_id": "Q1", "score": None}


def test_hardened_relevance_prompt_generates_strictness_times(monkeypatch):
    calls = []

    async def fake_generate_multiple(self, **kwargs):
        calls.append(kwargs.get("n"))
        return [Obj(question="q", noncommittal=0)]

    monkeypatch.setattr(ResponseRelevancePrompt, "generate_multiple", fake_generate_multiple)
    prompt = HardenedResponseRelevancePrompt()
    outputs = asyncio.run(
        prompt.generate_multiple(
            llm=object(),
            data=Obj(response="a"),
            n=3,
        )
    )
    assert len(outputs) == 3
    assert calls == [1, 1, 1]


def test_trace_is_written_from_actual_metric_calls_without_extra_calls(tmp_path):
    from benchmarks.v04.ragas_trace import TraceWriter

    statements = ["A", "B"]
    statement_prompt = FakePrompt([Obj(statements=statements)])
    nli_prompt = FakePrompt([_judgments(statements)])
    writer = TraceWriter(tmp_path / "traces.jsonl")
    metric = TracedFaithfulness(
        llm=object(),
        statement_generator_prompt=statement_prompt,
        nli_statements_prompt=nli_prompt,
        trace_writer=writer,
        metadata_by_question={
            "q": {"query_id": "Q1", "category": "entity_lookup", "split": "evaluation"}
        },
        shared_metadata={"judge_model": "gpt-6-luna"},
    )
    asyncio.run(
        metric._ascore(
            {"user_input": "q", "response": "a", "retrieved_contexts": ["ctx"]},
            [],
        )
    )
    trace = json.loads((tmp_path / "traces.jsonl").read_text())
    assert trace["query_id"] == "Q1"
    assert trace["n_statements"] == 2
    assert trace["n_supported"] == 2
    assert trace["validation_status"] == "valid"
    assert statement_prompt.calls == 1
    assert nli_prompt.calls == 1


def test_answer_relevancy_trace_contains_cosines(tmp_path):
    from benchmarks.v04.ragas_trace import TraceWriter

    outputs = [
        Obj(question="q0", noncommittal=0),
        Obj(question="q1", noncommittal=0),
        Obj(question="q2", noncommittal=0),
    ]
    writer = TraceWriter(tmp_path / "traces.jsonl")
    metric = TracedAnswerRelevancy(
        llm=object(),
        embeddings=FakeEmbeddings(),
        question_generation=FakePrompt(outputs),
        strictness=3,
        trace_writer=writer,
        metadata_by_question={"q": {"query_id": "Q1"}},
    )
    asyncio.run(metric._ascore({"user_input": "q", "response": "a"}, []))
    trace = json.loads((tmp_path / "traces.jsonl").read_text())
    assert trace["validation_status"] == "valid"
    assert len(trace["generated_questions"]) == 3
    assert trace["cosine_similarities"] == [1.0, 1.0, 1.0]


def test_hardened_prompt_instructions_preserve_atomicity_and_metadata():
    from benchmarks.v04.ragas_prompts import (
        HardenedNLIStatementPrompt,
        HardenedStatementGeneratorPrompt,
    )

    statement_instruction = HardenedStatementGeneratorPrompt.instruction
    assert "Preserve entity names and identifiers exactly" in statement_instruction
    assert "extract a separate" in statement_instruction
    nli_instruction = HardenedNLIStatementPrompt.instruction
    assert "regions=Shadow Isles" in nli_instruction
    assert "no duplicates" in nli_instruction
