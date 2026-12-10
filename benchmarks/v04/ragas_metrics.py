"""Metric RAGAS v2 dengan trace dan validasi output.

Tidak ada pemanggilan LLM tambahan: trace diambil dari pemanggilan prompt yang
benar-benar menghasilkan skor. Validation retry hanya memanggil ulang ketika
output melanggar kontrak.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any

import numpy as np
from ragas.metrics import AnswerRelevancy, Faithfulness
from ragas.metrics._answer_relevance import ResponseRelevanceInput
from ragas.metrics._faithfulness import StatementGeneratorInput

from benchmarks.v04.ragas_prompts import (
    ANSWER_RELEVANCY_PROMPT_VERSION,
    NLI_PROMPT_VERSION,
    STATEMENT_PROMPT_VERSION,
    HardenedNLIStatementInput,
    IndexedStatement,
)
from benchmarks.v04.ragas_trace import TraceCache, TraceWriter
from benchmarks.v04.ragas_validation import (
    validate_nli_output,
    validate_relevance_outputs,
)


class _TraceMixin:
    trace_writer: TraceWriter | None
    trace_cache: TraceCache | None
    metadata_by_question: dict[str, dict[str, Any]]
    shared_metadata: dict[str, Any]
    max_validation_retries: int

    def _base_trace(self, row: dict[str, Any], metric: str) -> dict[str, Any]:
        meta = self.metadata_by_question.get(str(row.get("user_input") or ""), {})
        return {
            "query_id": meta.get("query_id"),
            "category": meta.get("category"),
            "split": meta.get("split"),
            "metric": metric,
            "original_question": row.get("user_input"),
            "context_hash": meta.get("context_hash"),
            **self.shared_metadata,
        }

    def _write_trace(self, trace: dict[str, Any]) -> None:
        if self.trace_writer is not None:
            self.trace_writer.write(trace)


class TracedFaithfulness(_TraceMixin, Faithfulness):
    def __init__(
        self,
        *,
        trace_writer: TraceWriter | None = None,
        trace_cache: TraceCache | None = None,
        metadata_by_question: dict[str, dict[str, Any]] | None = None,
        shared_metadata: dict[str, Any] | None = None,
        max_validation_retries: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trace_writer = trace_writer
        self.trace_cache = trace_cache
        self.metadata_by_question = metadata_by_question or {}
        self.shared_metadata = shared_metadata or {}
        self.max_validation_retries = max(0, int(max_validation_retries))

    async def _ascore(self, row: dict[str, Any], callbacks: Any) -> float:
        assert self.llm is not None
        trace = self._base_trace(row, "faithfulness")
        trace.update(
            {
                "statement_prompt_version": STATEMENT_PROMPT_VERSION,
                "entailment_prompt_version": NLI_PROMPT_VERSION,
            }
        )
        context = "\n".join(row["retrieved_contexts"])
        statement_input = StatementGeneratorInput(
            question=row["user_input"], answer=row["response"]
        )
        trace["statement_prompt"] = self.statement_generator_prompt.to_string(
            statement_input
        )
        statements: list[str] = []
        statement_raw: Any = None
        statement_errors: list[str] = []
        statement_retries = 0
        with (
            self.trace_cache.bind(trace)
            if self.trace_cache is not None
            else nullcontext()
        ):
            for attempt in range(self.max_validation_retries + 1):
                statement_retries = attempt
                try:
                    output = await self.statement_generator_prompt.generate(
                        llm=self.llm,
                        data=statement_input,
                        callbacks=callbacks,
                        retries_left=0,
                    )
                    statement_raw = output.model_dump()
                    statements = [
                        str(value).strip() for value in output.statements if str(value).strip()
                    ]
                    if statements:
                        statement_errors = []
                        break
                    statement_errors = ["statement extraction kosong"]
                except Exception as exc:  # noqa: BLE001 - trace lalu missing
                    statement_errors = [f"{type(exc).__name__}: {exc}"]
            trace.update(
                {
                    "extracted_statements": statements,
                    "statement_raw_output": statement_raw,
                    "statement_validation_errors": statement_errors,
                    "statement_retries": statement_retries,
                }
            )
            if not statements:
                trace.update(
                    {
                        "score": None,
                        "validation_status": "missing",
                        "n_statements": 0,
                        "n_judgments": 0,
                        "n_supported": 0,
                        "n_unsupported": 0,
                    }
                )
                self._write_trace(trace)
                return np.nan

            nli_input = HardenedNLIStatementInput(
                context=context,
                statements=[
                    IndexedStatement(i=index, statement=statement)
                    for index, statement in enumerate(statements)
                ],
            )
            trace["judgment_prompt"] = self.nli_statements_prompt.to_string(nli_input)
            judgments_raw: Any = None
            validation_errors: list[str] = []
            retries = 0
            verdicts = None
            for attempt in range(self.max_validation_retries + 1):
                retries = attempt
                try:
                    verdicts = await self.nli_statements_prompt.generate(
                        llm=self.llm,
                        data=nli_input,
                        callbacks=callbacks,
                        retries_left=0,
                    )
                    judgments_raw = verdicts.model_dump()
                    validation_errors = validate_nli_output(verdicts, statements)
                    if not validation_errors:
                        break
                except Exception as exc:  # noqa: BLE001 - trace lalu missing
                    validation_errors = [f"{type(exc).__name__}: {exc}"]
            trace["judgment_raw_output"] = judgments_raw
            if verdicts is None or validation_errors:
                trace.update(
                    {
                        "score": None,
                        "validation_status": "invalid",
                        "validation_errors": validation_errors,
                        "retries": retries,
                        "n_statements": len(statements),
                        "n_judgments": 0,
                        "n_supported": 0,
                        "n_unsupported": 0,
                    }
                )
                self._write_trace(trace)
                return np.nan

            score = self._compute_score(verdicts)
            judgments = [item.model_dump() for item in verdicts.statements]
            supported = sum(1 for item in verdicts.statements if int(item.verdict) == 1)
            trace.update(
                {
                    "score": float(score),
                    "validation_status": "valid",
                    "validation_errors": [],
                    "retries": retries,
                    "n_statements": len(statements),
                    "n_judgments": len(verdicts.statements),
                    "n_supported": supported,
                    "n_unsupported": len(statements) - supported,
                    "judgments": judgments,
                }
            )
            self._write_trace(trace)
            return float(score)


class TracedAnswerRelevancy(_TraceMixin, AnswerRelevancy):
    def __init__(
        self,
        *,
        trace_writer: TraceWriter | None = None,
        trace_cache: TraceCache | None = None,
        metadata_by_question: dict[str, dict[str, Any]] | None = None,
        shared_metadata: dict[str, Any] | None = None,
        max_validation_retries: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.trace_writer = trace_writer
        self.trace_cache = trace_cache
        self.metadata_by_question = metadata_by_question or {}
        self.shared_metadata = shared_metadata or {}
        self.max_validation_retries = max(0, int(max_validation_retries))
        self._last_similarity: list[float] = []

    def calculate_similarity(self, question: str, generated_questions: list[str]):
        values = super().calculate_similarity(question, generated_questions)
        self._last_similarity = [float(value) for value in np.asarray(values).reshape(-1)]
        return values

    async def _ascore(self, row: dict[str, Any], callbacks: Any) -> float:
        assert self.llm is not None
        trace = self._base_trace(row, "answer_relevancy")
        trace.update(
            {
                "answer_relevancy_prompt_version": ANSWER_RELEVANCY_PROMPT_VERSION,
                "strictness": self.strictness,
            }
        )
        prompt_input = ResponseRelevanceInput(response=row["response"])
        trace["question_generation_prompt"] = self.question_generation.to_string(
            prompt_input
        )
        outputs = None
        raw: Any = None
        errors: list[str] = []
        retries = 0
        with (
            self.trace_cache.bind(trace)
            if self.trace_cache is not None
            else nullcontext()
        ):
            for attempt in range(self.max_validation_retries + 1):
                retries = attempt
                try:
                    outputs = await self.question_generation.generate_multiple(
                        data=prompt_input,
                        llm=self.llm,
                        callbacks=callbacks,
                        n=self.strictness,
                    )
                    raw = [output.model_dump() for output in outputs]
                    errors = validate_relevance_outputs(outputs, self.strictness)
                    if not errors:
                        break
                except Exception as exc:  # noqa: BLE001 - trace lalu missing
                    errors = [f"{type(exc).__name__}: {exc}"]
            trace["raw_output"] = raw
            trace["retries"] = retries
            if outputs is None or errors:
                trace.update(
                    {
                        "score": None,
                        "validation_status": "invalid",
                        "validation_errors": errors,
                        "generated_questions": [],
                        "cosine_similarities": [],
                        "mean_cosine": None,
                    }
                )
                self._write_trace(trace)
                return np.nan

            score = self._calculate_score(outputs, row)
            all_noncommittal = bool(
                np.all([int(output.noncommittal) for output in outputs])
            )
            trace.update(
                {
                    "score": float(score),
                    "validation_status": "valid",
                    "validation_errors": [],
                    "generated_questions": [
                        {
                            "i": index,
                            "question": output.question,
                            "noncommittal": int(output.noncommittal),
                            "cosine": self._last_similarity[index]
                            if index < len(self._last_similarity)
                            else None,
                        }
                        for index, output in enumerate(outputs)
                    ],
                    "cosine_similarities": self._last_similarity,
                    "mean_cosine": float(np.mean(self._last_similarity))
                    if self._last_similarity
                    else None,
                    "all_noncommittal": all_noncommittal,
                    "n_generated_questions": len(outputs),
                }
            )
            self._write_trace(trace)
            return float(score)
