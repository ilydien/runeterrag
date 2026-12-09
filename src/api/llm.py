"""Adapter LLM untuk menjawab berdasarkan konteks retrieval.

Semua operasi answerable di ``/query`` memakai API yang sama dengan
text-to-Cypher: ``API_LLM_*``. Jika API gagal, pemanggil memakai fallback
deterministik.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from src.common import config
from src.generation.prompt import build_answer_messages

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(config.API_LLM_API_KEY and config.API_LLM_MODEL)


def generate_answer(
    query: str,
    cards: list[dict[str, Any]],
    *,
    operation: str = "semantic",
    context_text: str | None = None,
    strict: bool = False,
) -> str | None:
    if not enabled():
        return None
    if not cards and not context_text:
        return None

    messages = build_answer_messages(
        query,
        cards,
        operation=operation,
        context_text=context_text,
        strict=strict,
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
        data = response.json()
        message = data["choices"][0]["message"]
        # Jangan memakai reasoning_content sebagai jawaban: isinya proses
        # berpikir, bukan jawaban final. Jika content kosong, fallback.
        content = message.get("content")
        if not content:
            logger.warning("LLM mengembalikan content kosong; memakai fallback")
            return None
        if isinstance(content, list):
            content = "".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
        return str(content).strip() or None
    except Exception as exc:  # noqa: BLE001 - fallback ke jawaban deterministik
        logger.warning("LLM gagal, memakai fallback deterministik: %s", exc)
        return None
