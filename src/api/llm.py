"""Adapter LLM untuk menjawab berdasarkan konteks retrieval.

Semua operasi answerable di ``/query`` memakai API yang sama dengan
text-to-Cypher: ``API_LLM_*``. Jika API gagal, pemanggil memakai fallback
deterministik.

``generate_answer_result`` menyimpan pesan aktual dan attempt trace untuk
benchmark. Header authorization tidak pernah masuk ke trace.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.common import config
from src.generation.prompt import build_answer_messages

logger = logging.getLogger(__name__)


@dataclass
class GenerationAttempt:
    attempt: int
    messages: list[dict[str, str]]
    status: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "messages": self.messages,
            "status": self.status,
            "error": self.error,
        }


@dataclass
class GenerationResult:
    answer: str | None
    attempts: list[GenerationAttempt] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
            "error": self.error,
        }


def enabled() -> bool:
    return bool(config.API_LLM_API_KEY and config.API_LLM_MODEL)


def _extract_content(data: dict[str, Any]) -> str | None:
    message = data["choices"][0]["message"]
    # Jangan memakai reasoning_content sebagai jawaban: isinya proses
    # berpikir, bukan jawaban final. Jika content kosong, fallback.
    content = message.get("content")
    if not content:
        return None
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        )
    return str(content).strip() or None


def generate_answer_result(
    query: str,
    cards: list[dict[str, Any]],
    *,
    operation: str = "semantic",
    context_text: str | None = None,
    strict: bool = False,
    limit: int | None = None,
    relation_evidence: list[dict[str, Any]] | None = None,
) -> GenerationResult:
    if not enabled():
        return GenerationResult(answer=None, error="LLM belum dikonfigurasi")
    if not cards and not context_text:
        return GenerationResult(answer=None, error="Tidak ada context")

    messages = build_answer_messages(
        query,
        cards,
        operation=operation,
        context_text=context_text,
        strict=strict,
        limit=limit,
        relation_evidence=relation_evidence,
    )
    payload = {
        "model": config.API_LLM_MODEL,
        "temperature": config.API_LLM_TEMPERATURE,
        "max_tokens": config.API_LLM_MAX_TOKENS,
        "messages": messages,
        "stream": False,
    }
    base = config.API_LLM_BASE_URL.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    attempts: list[GenerationAttempt] = []
    last_error: str | None = None

    for attempt_index in range(max(0, config.API_LLM_MAX_RETRIES) + 1):
        try:
            response = httpx.post(
                url,
                headers={
                    "Authorization": f"Bearer {config.API_LLM_API_KEY}",
                    "Content-Type": "application/json",
                    "User-Agent": "RuneTerraG/0.1 (answer-generation)",
                    "x-opencode-session": config.API_LLM_SESSION_ID,
                },
                json=payload,
                timeout=config.API_LLM_TIMEOUT,
            )
            response.raise_for_status()
            answer = _extract_content(response.json())
            if answer:
                attempts.append(
                    GenerationAttempt(
                        attempt=attempt_index + 1,
                        messages=messages,
                        status="success",
                    )
                )
                return GenerationResult(answer=answer, attempts=attempts)
            last_error = "LLM mengembalikan content kosong"
            attempts.append(
                GenerationAttempt(
                    attempt=attempt_index + 1,
                    messages=messages,
                    status="empty",
                    error=last_error,
                )
            )
        except Exception as exc:  # noqa: BLE001 - fallback ke jawaban deterministik
            last_error = f"{type(exc).__name__}: {exc}"
            attempts.append(
                GenerationAttempt(
                    attempt=attempt_index + 1,
                    messages=messages,
                    status="error",
                    error=last_error,
                )
            )
            logger.warning("LLM attempt %d gagal: %s", attempt_index + 1, exc)

    return GenerationResult(answer=None, attempts=attempts, error=last_error)


def generate_answer(
    query: str,
    cards: list[dict[str, Any]],
    *,
    operation: str = "semantic",
    context_text: str | None = None,
    strict: bool = False,
    limit: int | None = None,
    relation_evidence: list[dict[str, Any]] | None = None,
) -> str | None:
    """Wrapper kompatibel untuk pemanggil yang hanya membutuhkan string."""
    return generate_answer_result(
        query,
        cards,
        operation=operation,
        context_text=context_text,
        strict=strict,
        limit=limit,
        relation_evidence=relation_evidence,
    ).answer
