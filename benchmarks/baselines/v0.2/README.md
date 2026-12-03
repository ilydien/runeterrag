> Arsip historis. Angka dan mode `intent_aware` di bawah dipakai untuk mereproduksi artefak beku, bukan klaim atau perilaku demo saat ini.

# Baseline v0.2: intent-aware routing

Snapshot setelah graph routing `REFERENCES` dan `ASSOCIATED_WITH` ditambahkan.

## Perbedaan dari v0.1

| Aspek | v0.1 | v0.2 |
|---|---|---|
| Query | 47 core | 47 core + 47 ekstensi = 94 |
| Mode | 6 mode statis | 7 mode, termasuk `intent_aware` |
| Metrik precision | `hits / item_kembali` | `hits / k` (standar) + `precision_returned` |
| Evidence | tidak ada | `evidence_recall`, `evidence_precision`, `evidence_completeness`, `context_size` |
| Split | tidak ada | `development` 62, `evaluation` 32 |
| Routing | tidak ada | keyword, references, level-up, champion spell, structured, mixed, semantic |

Query core 47 **tidak diubah**. `queries_core.jsonl` identik byte-per-byte
dengan `benchmarks/queries.jsonl` dan `baselines/v0.1/queries.jsonl`.

## Hasil core 47 query

Top-10, silver labels.

| Mode | R@10 | P@10 | MRR | nDCG@10 | EvR | Ctx | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.507 | 0.671 | 0.822 | 0.821 | 0.507 | 9.8 | 75 ms |
| graph | 0.410 | 0.476 | 0.579 | 0.600 | 0.410 | 6.0 | 9 ms |
| hybrid | 0.465 | 0.579 | 0.709 | 0.710 | 0.465 | 8.9 | 88 ms |
| hybrid_expand | 0.465 | 0.579 | 0.709 | 0.710 | 0.493 | 13.6 | 97 ms |
| hybrid_weighted | 0.507 | 0.671 | 0.817 | 0.816 | 0.507 | 9.8 | 87 ms |
| semantic_first | 0.456 | 0.560 | 0.814 | 0.721 | 0.456 | 9.9 | 84 ms |
| **intent_aware** | **0.523** | **0.690** | **0.943** | **0.893** | **0.523** | 8.5 | **9 ms** |

## Hasil extended 94 query

| Mode | R@10 | P@10 | MRR | nDCG@10 | EvR | EvC | Ctx | p50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vector | 0.634 | 0.476 | 0.717 | 0.718 | 0.634 | 0.369 | 9.9 | 80 ms |
| graph | 0.473 | 0.286 | 0.468 | 0.494 | 0.473 | 0.357 | 6.1 | 11 ms |
| hybrid | 0.572 | 0.399 | 0.612 | 0.617 | 0.572 | 0.369 | 9.1 | 97 ms |
| hybrid_expand | 0.572 | 0.399 | 0.612 | 0.617 | 0.589 | 0.369 | 14.5 | 103 ms |
| hybrid_weighted | 0.632 | 0.474 | 0.706 | 0.706 | 0.632 | 0.381 | 9.9 | 95 ms |
| semantic_first | 0.589 | 0.404 | 0.704 | 0.648 | 0.589 | 0.345 | 10.0 | 90 ms |
| **intent_aware** | **0.700** | **0.532** | **0.934** | **0.886** | **0.701** | **0.500** | 7.7 | **5 ms** |

## nDCG@10 per kategori (extended)

| Kategori | vector | graph | hybrid | weighted | intent_aware |
|---|---:|---:|---:|---:|---:|
| structured_filter | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| keyword | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| associated_relation | 0.741 | 0.683 | 0.700 | 0.718 | **0.987** |
| references | 0.560 | 0.000 | 0.515 | 0.560 | **1.000** |
| mixed | 0.528 | 0.236 | 0.173 | 0.490 | **0.528** |
| semantic_effect | 0.482 | 0.000 | 0.267 | 0.482 | **0.503** |
| cross_lingual | 0.591 | 0.000 | 0.173 | 0.591 | **0.597** |

## Split

| Split | n | R@10 | P@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| development | 57 | 0.759 | 0.493 | 0.974 | 0.923 |
| evaluation | 27 | 0.575 | 0.615 | 0.849 | 0.807 |

## Catatan metodologis

- **Recall@10 terbatas secara struktural** oleh ukuran label: `R@10 <= 10 / |relevan|`.
  Query dengan 40 label maksimal 0.25. Untuk query berlabel tunggal
  (`associated_relation`) Recall langsung 1.0 baik sistem benar atau salah
  urutan. Karena itu MRR dan nDCG lebih informatif.
- **Precision@10 memakai pembagi k.** Sistem yang hanya mengembalikan satu
  kartu tidak lagi otomatis mendapat P = 1.0. Kolom `precision_returned`
  disimpan di JSON untuk pembanding.
- **`references` = penyebutan tekstual**, bukan sinergi. Label berasal dari
  relasi markup `REFERENCES`.
- **`mixed` di route ke vector ber-filter + graph expansion**, bukan RRF
  setara. Uji awal menunjukkan RRF setara menurunkan nDCG mixed dari 0.528
  ke 0.173 karena kandidat graph lolos filter struktural tetapi tidak
  relevan secara semantik.
- **Bukti (evidence) bukan ranking.** `hybrid_expand` menaikkan
  `evidence_recall` (0.572 -> 0.589) dan `context_size` (9.1 -> 14.5) tanpa
  mengubah MRR. Itu memang perilaku expansion.
- **Kategori extended ditambahkan untuk menguji graph.** Karena itu kenaikan
  overall sebagian berasal dari komposisi benchmark, bukan dari perbaikan
  universal. Bandingkan per kategori, bukan hanya overall.
