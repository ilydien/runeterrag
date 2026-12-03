"""Adapter LLM opsional untuk menjawab berdasarkan konteks retrieval.

API tetap bisa dipakai tanpa LLM. Jika ``LLM_API_KEY`` dan ``LLM_MODEL``
tersedia, adapter ini memanggil endpoint chat completions yang kompatibel
dengan OpenAI. Jika tidak, API memakai jawaban deterministik.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from src.common import config
from src.generation.prompt import build_answer_messages

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(config.LLM_API_KEY and config.LLM_MODEL)


def generate_answer(
    query: str,
    cards: list[dict[str, Any]],
) -> str | None:
    if not enabled() or not cards:
        return None

    messages = build_answer_messages(query, cards)
    if not messages[-1]["content"].strip():
        return None

    payload = {
        "model": config.LLM_MODEL,
        "temperature": 0.2,
        "max_tokens": 700,
        "messages": messages,
    }
    url = f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions"
    try:
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {config.LLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=config.LLM_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return str(content).strip() or None
    except Exception as exc:  # noqa: BLE001 - fallback ke jawaban deterministik
        logger.warning("LLM gagal, memakai fallback deterministik: %s", exc)
        return None
