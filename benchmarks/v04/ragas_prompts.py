"""Prompt hardened untuk RAGAS v2.

Prompt bawaan RAGAS dipertahankan; instruksi tambahan hanya mengatur atomicity
statement, validasi metadata, dan satu pertanyaan per pemanggilan answer
relevancy. Output schema faithfulness memakai indeks eksplisit.
"""

from __future__ import annotations

import asyncio
import typing as t

from pydantic import BaseModel, Field, StrictInt
from ragas.metrics._answer_relevance import (
    ResponseRelevanceInput,
    ResponseRelevanceOutput,
    ResponseRelevancePrompt,
)
from ragas.metrics._faithfulness import (
    NLIStatementInput,
    NLIStatementOutput,
    NLIStatementPrompt,
    StatementFaithfulnessAnswer,
    StatementGeneratorOutput,
    StatementGeneratorPrompt,
)
from ragas.prompt import PydanticPrompt

STATEMENT_PROMPT_VERSION = "ragas-statement-v2"
NLI_PROMPT_VERSION = "ragas-nli-v2"
ANSWER_RELEVANCY_PROMPT_VERSION = "ragas-answer-relevancy-v2"

STATEMENT_HARDENING = """
Preserve the factual meaning and scope of the response.

When a response enumerates multiple entities, extract a separate
self-contained statement for each entity and its factual properties.

Preserve entity names and identifiers exactly.

Do not introduce claims, quantities, exclusivity, completeness,
or exhaustiveness that are not explicitly asserted in the response.

Preserve explicit completeness or exclusivity claims when they
are present in the original response.

Do not convert an omitted entity into an unsupported factual claim.
"""

NLI_HARDENING = """
Judge every statement independently. Return exactly one judgment for every
input index, with no duplicates and no out-of-range indices. The statement
must be the original statement, not a paraphrase. A verdict must be integer
0 or 1. A reason must be present for every verdict.

Structured metadata such as regions=Shadow Isles, keywords=Burst, rarity=RARE,
set_name=Foundations, and stats=0/0 is explicit context and may support a
verdict. Do not reject such metadata merely because it is formatted as
key=value. Do not infer a relationship only from similar names or card-code
patterns.
"""


class HardenedStatementGeneratorPrompt(StatementGeneratorPrompt):
    instruction = StatementGeneratorPrompt.instruction + "\n" + STATEMENT_HARDENING
    version = STATEMENT_PROMPT_VERSION


class IndexedStatement(BaseModel):
    i: StrictInt
    statement: str


class HardenedNLIStatementInput(BaseModel):
    context: str
    statements: list[IndexedStatement]


class HardenedNLIStatementAnswer(BaseModel):
    i: StrictInt
    statement: str
    verdict: int = Field(strict=True, ge=0, le=1)
    reason: str = Field(min_length=1)


class HardenedNLIStatementOutput(BaseModel):
    statements: list[HardenedNLIStatementAnswer]


def _default_nli_examples() -> list[
    tuple[HardenedNLIStatementInput, HardenedNLIStatementOutput]
]:
    result = []
    for input_data, output_data in NLIStatementPrompt.examples:
        indexed_input = [IndexedStatement(i=i, statement=value) for i, value in enumerate(input_data.statements)]
        indexed_output = [
            HardenedNLIStatementAnswer(
                i=i,
                statement=value.statement,
                verdict=int(value.verdict),
                reason=value.reason,
            )
            for i, value in enumerate(output_data.statements)
        ]
        result.append(
            (
                HardenedNLIStatementInput(
                    context=input_data.context,
                    statements=indexed_input,
                ),
                HardenedNLIStatementOutput(statements=indexed_output),
            )
        )
    return result


class HardenedNLIStatementPrompt(
    PydanticPrompt[HardenedNLIStatementInput, HardenedNLIStatementOutput]
):
    instruction = NLIStatementPrompt.instruction + "\n" + NLI_HARDENING
    input_model = HardenedNLIStatementInput
    output_model = HardenedNLIStatementOutput
    examples = _default_nli_examples()
    version = NLI_PROMPT_VERSION


class HardenedResponseRelevancePrompt(ResponseRelevancePrompt):
    """RAGAS 0.4.4 Instructor LLM ignores ``n``; generate n times explicitly."""

    instruction = (
        ResponseRelevancePrompt.instruction
        + "\nReturn one question and one binary noncommittal judgment per call. "
        "The question must be non-empty."
    )
    version = ANSWER_RELEVANCY_PROMPT_VERSION

    async def generate_multiple(
        self,
        llm: t.Any,
        data: ResponseRelevanceInput,
        n: int = 1,
        temperature: float | None = None,
        stop: list[str] | None = None,
        callbacks: t.Any = None,
        retries_left: int = 3,
    ) -> list[ResponseRelevanceOutput]:
        if n <= 1:
            return await super().generate_multiple(
                llm=llm,
                data=data,
                n=1,
                temperature=temperature,
                stop=stop,
                callbacks=callbacks,
                retries_left=retries_left,
            )

        parent = super()

        async def one() -> ResponseRelevanceOutput:
            values = await parent.generate_multiple(
                llm=llm,
                data=data,
                n=1,
                temperature=temperature,
                stop=stop,
                callbacks=callbacks,
                retries_left=retries_left,
            )
            return values[0]

        return list(await asyncio.gather(*(one() for _ in range(max(1, int(n))))))
