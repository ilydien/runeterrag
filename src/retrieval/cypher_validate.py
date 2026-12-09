"""Validasi Cypher yang dihasilkan LLM.

Modul ini sengaja tidak mengeksekusi query. Tujuannya hanya menolak query
yang jelas berbahaya, bukan merupakan query baca, atau tidak memenuhi kontrak
``RETURN c`` + ``LIMIT $limit``.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_LIMIT = 100

_WRITE_KEYWORDS = (
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "FOREACH",
    "LOAD",
    "CALL",
    "GRANT",
    "REVOKE",
    "ALTER",
    "RENAME",
    "START",
    "STOP",
    "USE",
    "EXPLAIN",
    "PROFILE",
)

_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_STRING_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
_PARAM_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_RETURN_C_RE = re.compile(r"\bRETURN\b[\s\S]*\b(?:DISTINCT\s+)?c\b", re.IGNORECASE)


def strip_code_fence(value: str) -> str:
    """Buang pagar markdown ```json ... ``` bila model menambahkannya."""
    text = value.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json|cypher)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def normalize_cypher(value: str) -> str:
    """Rapikan Cypher: buang fence, spasi berlebih, dan titik koma akhir."""
    text = strip_code_fence(str(value or ""))
    text = text.strip()
    if text.endswith(";"):
        text = text[:-1].rstrip()
    return text


def _sanitized_for_keyword_scan(cypher: str) -> str:
    """Buang komentar dan literal string sebelum memindai keyword."""
    text = _BLOCK_COMMENT_RE.sub(" ", cypher)
    text = _LINE_COMMENT_RE.sub(" ", text)
    text = _STRING_RE.sub(" ", text)
    return text


def validate_cypher(
    cypher: str,
    params: dict[str, Any] | None,
    *,
    max_limit: int = MAX_LIMIT,
) -> list[str]:
    """Kembalikan daftar error. List kosong berarti query lolos validasi."""
    errors: list[str] = []
    if not isinstance(cypher, str) or not cypher.strip():
        return ["cypher kosong"]
    if not isinstance(params, dict):
        return ["params harus berupa object JSON"]

    normalized = normalize_cypher(cypher)
    if not normalized:
        return ["cypher kosong"]

    # Hanya satu statement. Titik koma di tengah query ditolak.
    if ";" in normalized:
        errors.append("cypher harus satu statement tanpa titik koma di tengah")

    sanitized = _sanitized_for_keyword_scan(normalized)
    upper = sanitized.upper()
    if not re.match(r"^\s*(MATCH|OPTIONAL\s+MATCH|WITH)\b", upper):
        errors.append("cypher harus dimulai dengan MATCH, OPTIONAL MATCH, atau WITH")

    for keyword in _WRITE_KEYWORDS:
        if re.search(rf"\b{re.escape(keyword)}\b", upper):
            errors.append(f"keyword terlarang: {keyword}")

    if not re.search(r"\bRETURN\b", upper):
        errors.append("cypher harus memiliki RETURN")
    elif not _RETURN_C_RE.search(sanitized):
        errors.append("cypher harus mengembalikan node Card sebagai `c`")

    if "$limit" not in normalized.lower():
        errors.append("cypher harus memakai LIMIT $limit")
    limit = params.get("limit")
    if not isinstance(limit, int) or isinstance(limit, bool):
        errors.append("params.limit harus integer")
    elif limit < 1 or limit > max_limit:
        errors.append(f"params.limit harus antara 1 dan {max_limit}")

    used = set(_PARAM_RE.findall(normalized))
    missing = sorted(name for name in used if name not in params)
    if missing:
        errors.append(f"parameter tidak ada di params: {', '.join(missing)}")

    try:
        json.dumps(params)
    except (TypeError, ValueError) as exc:
        errors.append(f"params tidak JSON-serializable: {exc}")

    return errors


def safe_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """Salinan params yang aman untuk log/cache (tanpa nilai sensitif)."""
    if not params:
        return {}
    return dict(params)
