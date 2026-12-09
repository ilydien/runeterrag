"""Query generation untuk benchmark v0.4.

Spesifikasi deterministik dibuat lebih dulu, lalu LLM menulis ulang query dan
relevance criteria. Jika LLM tidak aktif, template dipakai agar workflow tetap
bisa diuji offline.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.v04.corpus import Corpus
from benchmarks.v04.llm import (
    PROMPT_VERSION,
    Checkpoint,
    LLMClient,
    LLMError,
    LLMValidationError,
    model_metadata,
)
from benchmarks.v04.schema import CATEGORIES, normalize_query

try:
    from tqdm import tqdm
except ImportError:  # noqa: BLE001 - CLI/test can still run without notebook extras
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else range(kwargs.get("total", 0))
from benchmarks.v04.specs import QuerySpec

DRAFT_PATH = Path(__file__).resolve().parents[1] / "runs" / "v04" / "queries_draft.jsonl"
GENERATION_BATCH_SIZE = 4
GENERATION_MAX_TOKENS = 2400

CATEGORY_DEFINITION = {
    "entity_lookup": "Identifikasi kartu berdasarkan identitasnya, terutama nama.",
    "structured_filter": "Pencarian kartu berdasarkan atribut eksplisit seperti region, type, cost, keyword, rarity, atau subtype.",
    "relational": "Pencarian yang membutuhkan satu relasi antarkartu, misalnya level-up, champion spell, atau references.",
    "multi_hop": "Pencarian yang membutuhkan minimal dua relasi antarkartu.",
    "semantic": "Pencarian berdasarkan makna dan efek kartu, bukan nama atau field eksplisit.",
    "mixed": "Kombinasi hard constraint struktural dan kebutuhan semantik.",
}


def _corpus_context(corpus: Corpus) -> str:
    cards = [corpus.compact_card(card) for card in corpus.sample_cards(14, seed=101)]
    edges = [corpus.compact_edge(edge) for edge in corpus.sample_edges(10, seed=103)]
    return json.dumps(
        {
            "globals": corpus.globals,
            "sample_cards": cards,
            "sample_edges": edges,
        },
        ensure_ascii=False,
        indent=2,
    )


def _messages(category: str, specs: list[QuerySpec], corpus: Corpus) -> list[dict[str, str]]:
    items = [
        {
            "spec_id": spec.spec_id,
            "template_query": spec.query,
            "relevance_criteria": spec.relevance_criteria,
            "must_include": spec.must_include,
        }
        for spec in specs
    ]
    system = f"""Anda penulis benchmark retrieval untuk RuneTerraG, korpus kartu Legends of Runeterra Data Dragon 7.11.0.

Tugas: tulis ulang setiap spesifikasi query menjadi satu query bahasa Indonesia yang natural dan satu relevance criteria yang eksplisit.

Aturan:
- Pertahankan semua nama kartu, region, keyword, tipe, dan batasan angka.
- Jangan menambah batasan baru.
- Jangan mengubah makna relevance criteria.
- Jangan memakai hasil retriever apa pun.
- Variasikan bentuk kalimat. Jangan menyalin template persis untuk semua item.
- Setiap query harus answerable berdasarkan korpus.
- Kembalikan HANYA JSON array dengan bentuk:
  [{{"spec_id": "...", "query": "...", "relevance_criteria": "..."}}]

Kategori: {category}
Definisi kategori: {CATEGORY_DEFINITION[category]}

Konteks korpus:
{_corpus_context(corpus)}
"""
    user = "Spesifikasi yang harus ditulis ulang:\n" + json.dumps(items, ensure_ascii=False, indent=2)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _validate_rewrites(payload: Any, specs: list[QuerySpec]) -> list[dict[str, str]]:
    if not isinstance(payload, list):
        raise ValueError("respons harus JSON array")
    expected = {spec.spec_id for spec in specs}
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("setiap item harus object")
        spec_id = str(item.get("spec_id") or "")
        if spec_id not in expected:
            raise ValueError(f"spec_id tidak dikenal: {spec_id}")
        if spec_id in seen:
            raise ValueError(f"spec_id duplikat: {spec_id}")
        seen.add(spec_id)
        query = str(item.get("query") or "").strip()
        criteria = str(item.get("relevance_criteria") or "").strip()
        if not query or not criteria:
            raise ValueError(f"query/criteria kosong untuk {spec_id}")
        rows.append({"spec_id": spec_id, "query": query, "relevance_criteria": criteria})
    missing = expected - seen
    if missing:
        raise ValueError(f"spec_id hilang: {', '.join(sorted(missing))}")
    return rows


def _contains_all(query: str, terms: list[str]) -> bool:
    normalized = normalize_query(query)
    return all(normalize_query(term) in normalized for term in terms if term)


def paraphrase_specs(
    specs: list[QuerySpec],
    corpus: Corpus,
    client: LLMClient,
    *,
    checkpoint: Checkpoint | None = None,
    enabled_generation: bool = True,
    batch_size: int = GENERATION_BATCH_SIZE,
) -> list[QuerySpec]:
    if not enabled_generation:
        raise LLMError("query generation memerlukan LLM")
    if not client.ready:
        raise LLMError("LLM belum siap: isi CYPHER_LLM_API_KEY dan CYPHER_LLM_MODEL")
    checkpoint = checkpoint or Checkpoint()
    grouped: dict[str, list[QuerySpec]] = defaultdict(list)
    for spec in specs:
        grouped[spec.category].append(spec)

    result: list[QuerySpec] = []
    total_batches = sum(
        (len(rows) + batch_size - 1) // batch_size
        for rows in grouped.values()
    )
    progress = tqdm(total=total_batches, desc="Generate query", unit="batch")
    try:
        for category in CATEGORIES:
            rows = grouped.get(category, [])
            if not rows:
                continue
            rewrites_by_id: dict[str, dict[str, str]] = {}
            chunks = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
            for batch_index, chunk in enumerate(chunks):
                cache_key = f"{category}/batch-{batch_index:03d}"
                cached = checkpoint.load("generate", cache_key)
                rewrites: list[dict[str, str]] | None = None
                if cached is not None:
                    try:
                        rewrites = _validate_rewrites(cached.get("rewrites"), chunk)
                    except ValueError:
                        rewrites = None
                if rewrites is None:
                    try:
                        payload = client.chat_json(
                            _messages(category, chunk, corpus),
                            lambda value: _validate_rewrites(value, chunk),
                            stage=f"generate:{category}:batch-{batch_index}",
                            max_tokens=GENERATION_MAX_TOKENS,
                        )
                        rewrites = _validate_rewrites(payload, chunk)
                        checkpoint.save(
                            "generate",
                            cache_key,
                            {"rewrites": rewrites, "generation_method": "llm"},
                        )
                    except (LLMError, ValueError) as exc:
                        raise LLMError(
                            f"query generation gagal untuk {category} batch {batch_index + 1}/{len(chunks)}: {exc}"
                        ) from exc
                rewrites_by_id.update({row["spec_id"]: row for row in rewrites})
                progress.update(1)

            for spec in rows:
                row = rewrites_by_id.get(spec.spec_id)
                if row is None:
                    raise LLMValidationError(f"rewrite hilang untuk {spec.spec_id}")
                if spec.must_include and not _contains_all(row["query"], spec.must_include):
                    raise LLMValidationError(
                        f"rewrite {spec.spec_id} menghilangkan entitas wajib: "
                        + ", ".join(spec.must_include)
                    )
                spec.query = row["query"]
                spec.relevance_criteria = row["relevance_criteria"]
                spec.metadata["generation"] = "llm"
                spec.metadata["generation_batch_size"] = batch_size
                spec.metadata["generation_prompt_version"] = PROMPT_VERSION
                result.append(spec)
    finally:
        progress.close()
    return result


def draft_records(specs: list[QuerySpec], client: LLMClient) -> list[dict[str, Any]]:
    meta = model_metadata(client)
    records = []
    for spec in specs:
        record = spec.to_draft()
        record["annotation"].update(meta)
        record["annotation"]["generation_method"] = spec.metadata.get("generation", "template")
        records.append(record)
    return records


def write_draft(records: list[dict[str, Any]], path: Path = DRAFT_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load_draft(path: Path = DRAFT_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
