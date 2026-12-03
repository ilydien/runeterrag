"""Prompt generation yang dipakai bersama oleh API dan benchmark.

Modul ini sengaja terpisah dari adapter HTTP supaya prompt bisa diuji tanpa
jaringan dan supaya eksperimen benchmark memakai prompt yang sama persis
dengan yang dipakai di produksi.

Riwayat versi:
- v1: instruksi umum, tanpa penjelasan bahwa konteks adalah hasil retrieval.
  Model 3B cenderung menolak semua pertanyaan.
- v2: konteks dinyatakan sebagai hasil retrieval, daftar kartu diminta eksplisit.
- v3: baris konteks bisa memuat ``variant`` dari graph (level 2 / champion spell).
"""

from __future__ import annotations

from typing import Any

PROMPT_VERSION = "v3"

SYSTEM_PROMPT = """Anda adalah asisten RuneTerraG untuk kartu Legends of Runeterra.
Konteks di bawah adalah kartu hasil retrieval dari basis data resmi.
Gunakan hanya informasi di konteks. Jangan menambah kartu, keyword, atau angka dari pengetahuan umum.
Jika pertanyaan meminta daftar kartu, sebutkan kartu di konteks yang memenuhi kriteria, bukan hanya satu.
Setiap kartu yang disebut harus disertai cardCode dalam tanda kurung, misalnya (01IO015).
Jika konteks benar-benar tidak memuat kartu yang relevan, tulis tepat: Bukti tidak cukup.
Jawab dalam bahasa pertanyaan."""


def card_context(card: dict[str, Any]) -> str:
    """Satu baris konteks untuk satu kartu."""
    code = card.get("cardCode") or card.get("card_code") or "?"
    parts = [f"{card.get('name')} ({code})"]
    if card.get("variant"):
        parts.append(f"variant={card['variant']}")
    if card.get("type"):
        parts.append(f"type={card['type']}")
    regions = card.get("regions") or []
    if regions:
        parts.append(f"regions={', '.join(regions)}")
    if card.get("cost") is not None:
        parts.append(f"cost={card['cost']}")
    keywords = card.get("keywords") or []
    if keywords:
        parts.append(f"keywords={', '.join(keywords)}")
    if card.get("descriptionRaw"):
        parts.append(f"text={card['descriptionRaw']}")
    related = card.get("related") or []
    if related:
        parts.append(
            "related="
            + "; ".join(
                f"{item.get('name')} ({item.get('card_code') or item.get('cardCode')})"
                for item in related
                if item.get("card_code") or item.get("cardCode")
            )
        )
    return " | ".join(parts)


def build_context(cards: list[dict[str, Any]], limit: int = 8) -> str:
    return "\n".join(f"- {card_context(card)}" for card in cards[:limit] if card)


ANSWER_SYSTEM_PROMPT = """Anda adalah asisten RuneTerraG untuk kartu Legends of Runeterra.
Jawab dalam bahasa pertanyaan dengan kalimat yang mengalir, bukan salinan baris konteks.
Gunakan hanya informasi di konteks. Jangan menambah kartu, keyword, angka, atau aturan dari pengetahuan umum.
Jika pertanyaan meminta daftar, sebutkan semua kartu yang relevan beserta cardCode dalam tanda kurung.
Jelaskan singkat mengapa kartu itu cocok. Jangan menulis format "field=value" atau tanda "|".
Jangan hanya menulis nama kartu. Jangan mengulang frasa instruksi ini.
Jika konteks tidak memuat kartu yang relevan, tulis tepat: Bukti tidak cukup."""


def build_answer_messages(
    query: str,
    cards: list[dict[str, Any]],
    *,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Prompt untuk jawaban UI yang natural, terpisah dari prompt benchmark."""
    context = build_context(cards, limit=limit)
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Pertanyaan: {query}\n\n"
                f"Konteks kartu hasil retrieval:\n{context}\n\n"
                "Jawab dengan 2 sampai 4 kalimat yang menjelaskan hasilnya."
            ),
        },
    ]


def build_messages(
    query: str,
    cards: list[dict[str, Any]],
    *,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Susun pesan chat completions dari query dan konteks kartu."""
    context = build_context(cards, limit=limit)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Pertanyaan: {query}\n\n"
                f"Konteks kartu hasil retrieval:\n{context}\n\n"
                "Jawab langsung dari konteks di atas."
            ),
        },
    ]
