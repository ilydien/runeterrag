"""Jawaban natural dari bukti retrieval (LLM)."""

from __future__ import annotations

from typing import Any, Callable

from src.common.llm import chat_json

_SYSTEM = """Anda asisten Legends of Runeterra. Jawab pertanyaan user dalam bahasa
yang sama dengan pertanyaannya, ringkas dan jelas.

Aturan:
- Gunakan HANYA bukti yang diberikan. Jangan menambah kartu/aturan dari ingatan.
- Jika bukti tidak cukup, katakan apa yang tidak tersedia.
- Sebut card_code saat merujuk kartu, contoh: "Dancing Droplet (04IO015)".
- Jangan mengarang angka; pakai angka dari bukti.

Balas HANYA JSON:
{"answer": "jawaban dalam teks", "used_sources": ["card_code yang dipakai"]}"""


def _card_line(card: dict[str, Any]) -> str:
    stats = ""
    if card.get("type") == "Unit":
        stats = f"{card.get('attack')}/{card.get('health')}"
    parts = [
        f"{card.get('card_code')} {card.get('name')}",
        str(card.get("type") or ""),
        ", ".join(card.get("regions") or []),
        f"cost {card.get('cost')}" if card.get("cost") is not None else "",
        stats,
        ", ".join(card.get("keywords") or []),
    ]
    return " — ".join(part for part in parts if part)


def build_prompt(
    query: str,
    results: list[dict[str, Any]],
    definition: dict[str, Any] | None = None,
    assumptions: list[str] | None = None,
    limit: int = 20,
) -> str:
    lines: list[str] = []
    if definition:
        lines.append(
            f"[Definisi] {definition.get('name')}: {definition.get('description')}"
        )
    for card in results[:limit]:
        lines.append(f"[Kartu] {_card_line(card)}")
    if not lines:
        lines.append("[Bukti] tidak ada hasil retrieval.")

    assumption_text = (
        "\nAsumsi filter: " + "; ".join(assumptions) if assumptions else ""
    )
    return (
        f"Pertanyaan: {query}{assumption_text}\n\n"
        "Bukti:\n" + "\n".join(lines) + "\n\n"
        "Jawab berdasarkan bukti di atas."
    )


def generate_answer(
    query: str,
    results: list[dict[str, Any]],
    *,
    definition: dict[str, Any] | None = None,
    assumptions: list[str] | None = None,
    chat: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Hasilkan jawaban + sumber tervalidasi; raise LLMError kalau gagal."""
    raw = (chat or chat_json)(_SYSTEM, build_prompt(query, results, definition, assumptions))
    valid = {card.get("card_code") for card in results}
    used = [
        code
        for code in (raw.get("used_sources") or [])
        if isinstance(code, str) and code in valid
    ]
    return {"answer": str(raw.get("answer") or "").strip(), "used_sources": used}
