"""Klien LLM minimal (OpenAI-compatible) untuk query understanding."""

from __future__ import annotations

import json
from typing import Any

import httpx

from src.common import config


class LLMError(RuntimeError):
    """Gagal memanggil atau mem-parsing output LLM."""


class LLMNotConfigured(LLMError):
    """LLM_API_KEY / LLM_MODEL belum diisi."""


def _parse_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise LLMError(f"Output LLM bukan JSON: {content[:200]}")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError(f"JSON LLM tidak valid: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("Output LLM harus objek JSON")
    return data


def chat_json(
    system: str,
    user: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Kirim chat completion dan kembalikan objek JSON dari jawabannya."""
    if not config.LLM_API_KEY or not config.LLM_MODEL:
        raise LLMNotConfigured(
            "LLM_API_KEY dan LLM_MODEL harus diisi untuk query understanding."
        )

    payload = {
        "model": config.LLM_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    url = f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.LLM_API_KEY}",
        "x-opencode-session": config.LLM_SESSION_ID,
    }

    try:
        if client is not None:
            response = client.post(url, headers=headers, json=payload)
        else:
            with httpx.Client(timeout=config.LLM_TIMEOUT) as own:
                response = own.post(url, headers=headers, json=payload)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, KeyError, IndexError) as exc:
        raise LLMError(f"Panggilan LLM gagal: {exc}") from exc

    return _parse_json(content)
