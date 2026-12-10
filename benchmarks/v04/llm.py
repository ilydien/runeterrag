"""Klien LLM dan checkpoint untuk benchmark v0.4.

Memakai konfigurasi yang sudah ada di ``src/common/config.py``:
``CYPHER_LLM_API_KEY``, ``CYPHER_LLM_BASE_URL``, ``CYPHER_LLM_MODEL``,
timeout, retry, temperature, dan session ID.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from src.common import config

PROMPT_VERSION = "v04-benchmark-v2"
CHECKPOINT_ROOT = Path(__file__).resolve().parents[1] / "runs" / "v04" / "checkpoints"


class LLMError(RuntimeError):
    pass


class LLMValidationError(LLMError):
    pass


class LLMRetryableError(LLMError):
    """Transient network/rate-limit/server error safe to retry."""



def enabled() -> bool:
    return bool(config.CYPHER_LLM_API_KEY and config.CYPHER_LLM_MODEL)


@dataclass
class LLMClient:
    api_key: str = config.CYPHER_LLM_API_KEY
    base_url: str = config.CYPHER_LLM_BASE_URL
    model: str = config.CYPHER_LLM_MODEL
    timeout: int = config.CYPHER_LLM_TIMEOUT
    max_retries: int = config.CYPHER_LLM_MAX_RETRIES
    temperature: float = config.CYPHER_LLM_TEMPERATURE
    max_tokens: int = config.CYPHER_LLM_MAX_TOKENS
    session_id: str = config.CYPHER_LLM_SESSION_ID

    @property
    def ready(self) -> bool:
        return bool(self.api_key and self.model)

    def _url(self) -> str:
        base = self.base_url.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> str:
        if not self.ready:
            raise LLMError("CYPHER_LLM_API_KEY/CYPHER_LLM_MODEL belum diisi")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": messages,
            "stream": False,
        }
        try:
            response = httpx.post(
                self._url(),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "RuneTerraG/0.1 (benchmark-v04)",
                    "x-opencode-session": self.session_id,
                },
                json=payload,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise LLMRetryableError(f"request LLM gagal: {exc}") from exc
        if response.status_code in {408, 425, 429} or response.status_code >= 500:
            raise LLMRetryableError(
                f"LLM HTTP {response.status_code}: {response.text[:300]}"
            )
        if response.status_code >= 400:
            raise LLMError(f"LLM HTTP {response.status_code}: {response.text[:500]}")
        try:
            data = response.json()
            message = data["choices"][0]["message"]
            content = message.get("content") or message.get("reasoning_content")
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"respons LLM tidak dikenali: {exc}") from exc
        text = _content_text(content).strip()
        if not text:
            raise LLMError("respons LLM kosong")
        return text

    def chat_json(
        self,
        messages: list[dict[str, str]],
        validate: Callable[[Any], Any],
        *,
        stage: str,
        max_attempts: int | None = None,
        max_tokens: int | None = None,
    ) -> Any:
        attempts = (self.max_retries + 1) if max_attempts is None else max(1, max_attempts)
        last_error = "unknown"
        last_content = ""
        current = list(messages)
        for attempt in range(1, attempts + 1):
            try:
                content = self.chat(current, max_tokens=max_tokens)
            except LLMRetryableError as exc:
                last_error = str(exc)
                if attempt >= attempts:
                    break
                # Exponential backoff smooths short provider rate-limit spikes.
                time.sleep(min(2 ** (attempt - 1), 8))
                continue
            last_content = content
            try:
                parsed = extract_json(content)
                return validate(parsed)
            except (ValueError, LLMValidationError) as exc:
                last_error = str(exc)
                if attempt >= attempts:
                    break
                current.append({"role": "assistant", "content": last_content})
                current.append(
                    {
                        "role": "user",
                        "content": (
                            f"Respons sebelumnya gagal validasi untuk stage {stage}: {last_error}. "
                            "Perbaiki dan kembalikan HANYA JSON valid sesuai kontrak."
                        ),
                    }
                )
        raise LLMValidationError(f"{stage} gagal setelah {attempts} percobaan: {last_error}")


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content or "")


def extract_json(text: str) -> Any:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
    if not starts:
        raise ValueError("respons bukan JSON")
    start = min(starts)
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))
    if end <= start:
        raise ValueError("JSON tidak lengkap")
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON tidak valid: {exc}") from exc


class Checkpoint:
    def __init__(self, root: Path | str = CHECKPOINT_ROOT) -> None:
        self.root = Path(root)

    def path(self, stage: str, key: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
        return self.root / stage / f"{safe}.json"

    def load(self, stage: str, key: str) -> Any | None:
        path = self.path(stage, key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - checkpoint rusak diperlakukan belum ada
            return None

    def save(self, stage: str, key: str, data: Any) -> Path:
        path = self.path(stage, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
        return path


def model_metadata(client: LLMClient) -> dict[str, Any]:
    return {
        "model": client.model,
        "prompt_version": PROMPT_VERSION,
        "temperature": client.temperature,
    }
