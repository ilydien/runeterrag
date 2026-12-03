# Benchmark RuneTerraG

## Manifest artefak

Artefak beku dan run baru diverifikasi lewat manifest. Jalankan
`make manifest-verify` dan `make validate`. Detail: `benchmarks/manifests/README.md`.

Benchmark ini memakai **silver-standard relevance labels**. Label disusun dari
aturan deterministik, field Data Dragon, markup, dan aturan teks. Label bukan
ground truth yang divalidasi ahli.

## Isi

```text
benchmarks/
├─ build_queries.py              # generator query + silver labels
├─ queries.jsonl                 # core 47 query (dibekukan, identik v0.1)
├─ queries_v0.2.jsonl            # core 47 + 47 ekstensi
├─ metrics.py                    # Recall, Precision, MRR, nDCG, evidence
├─ run.py                        # runner A1/A2/A4 + intent_aware
├─ baselines/v0.1/               # snapshot sebelum graph routing
├─ baselines/v0.2/               # snapshot setelah graph routing
└─ results/                      # output, tidak di-commit
```

## Membangun query

```bash
python -m benchmarks.build_queries              # core 47 -> queries.jsonl
python -m benchmarks.build_queries --extended   # 94 query -> queries_v0.2.jsonl
```

Mode default **tidak mengubah** `queries.jsonl`. Output-nya identik
byte-per-byte dengan `baselines/v0.1/queries.jsonl`, sehingga hasil lama tetap
sebanding.

Label yang dipakai:

- `deterministic_rule`: field kartu seperti region, type, cost, keyword.
- `markup_reference`: relasi `REFERENCES` dari markup.
- `associated_role`: `LEVELS_INTO` dan `CHAMPION_SPELL`.
- `text_rule`: efek semantik dari aturan teks, confidence medium.
- `structured_and_text_rule`: irisan filter struktural dan aturan teks (`mixed`).
- `out_of_scope`: tidak ada label kartu, dipakai untuk evaluasi refusal.

Setiap query ekstensi membawa `required_evidence` dan `split`
(`development` / `evaluation`, deterministik dari hash `query_id`).

## Menjalankan benchmark

Prasyarat:

```bash
make up
make load-graph
make restore-vector SNAPSHOT=...
```

Semua mode, query core:

```bash
python -m benchmarks.run --mode all --top-k 10
```

Query ekstensi, dibatasi split tertentu:

```bash
python -m benchmarks.run --queries benchmarks/queries_v0.2.jsonl --mode all --top-k 10
python -m benchmarks.run --queries benchmarks/queries_v0.2.jsonl --split evaluation --mode intent_aware
```

Di Docker, benchmark bisa dijalankan dari image API sambil me-mount repo:

```bash
docker compose run --rm \
  -v "$PWD:/app" -w /app \
  api python -m benchmarks.run --mode all --top-k 10
```

## Mode

| Mode | Arti |
|---|---|
| `vector` | vector-only |
| `graph` | graph-only dengan ranking relevansi |
| `hybrid` | graph + vector + RRF, tanpa expansion |
| `hybrid_expand` | hybrid + post-fusion 1-hop expansion |
| `hybrid_weighted` | weighted RRF, graph weight 0.5 |
| `semantic_first` | vector seeds -> graph related 1-hop |
| `intent_aware` | routing graph/vector berdasarkan intent |

## Routing intent_aware

| Intent | Contoh | Jalur |
|---|---|---|
| `structured` | `unit Ionia cost <= 2` | graph attributes |
| `keyword` | `kartu dengan keyword Elusive` | graph attributes |
| `references` | `kartu yang menyebut Living Shadow` | graph `mentions_of()` |
| `level_up` | `level 2 dari Yasuo` | graph `LEVELS_INTO` |
| `champion_spell` | `spell champion dari Yasuo` | graph `CHAMPION_SPELL` |
| `semantic` | `kartu yang membekukan musuh` | vector |
| `mixed` | `unit Freljord yang membekukan musuh` | vector ber-filter + graph expansion |
| `out_of_scope` | `counter deck Lurk` | abstain |

## Metrik

Retrieval:

- Recall@K
- Precision@K (pembagi `k`, bukan jumlah item kembali)
- `precision_returned` (pembagi jumlah item kembali, disimpan di JSON)
- MRR
- nDCG@K
- latency p50/p95

Evidence:

- `evidence_recall`: proporsi bukti wajib yang ada di konteks
- `evidence_precision`: proporsi konteks yang termasuk bukti wajib
- `evidence_completeness`: 1.0 bila seluruh bukti wajib ada
- `context_size`: jumlah kartu di konteks (jawaban + `related`)

## Hasil v0.2

Top-10, silver labels. Detail dan tabel per kategori:
`benchmarks/baselines/v0.2/README.md`.

Core 47 query:

| Mode | R@10 | P@10 | MRR | nDCG@10 | p50 |
|---|---:|---:|---:|---:|---:|
| vector | 0.507 | 0.671 | 0.822 | 0.821 | 75 ms |
| graph | 0.410 | 0.476 | 0.579 | 0.600 | 9 ms |
| hybrid | 0.465 | 0.579 | 0.709 | 0.710 | 88 ms |
| hybrid_expand | 0.465 | 0.579 | 0.709 | 0.710 | 97 ms |
| hybrid_weighted | 0.507 | 0.671 | 0.817 | 0.816 | 87 ms |
| semantic_first | 0.456 | 0.560 | 0.814 | 0.721 | 84 ms |
| **intent_aware** | **0.523** | **0.690** | **0.943** | **0.893** | **9 ms** |

Extended 94 query:

| Mode | R@10 | P@10 | MRR | nDCG@10 | EvC | p50 |
|---|---:|---:|---:|---:|---:|---:|
| vector | 0.634 | 0.476 | 0.717 | 0.718 | 0.369 | 80 ms |
| graph | 0.473 | 0.286 | 0.468 | 0.494 | 0.357 | 11 ms |
| hybrid | 0.572 | 0.399 | 0.612 | 0.617 | 0.369 | 97 ms |
| hybrid_expand | 0.572 | 0.399 | 0.612 | 0.617 | 0.369 | 103 ms |
| hybrid_weighted | 0.632 | 0.474 | 0.706 | 0.706 | 0.381 | 95 ms |
| semantic_first | 0.589 | 0.404 | 0.704 | 0.648 | 0.345 | 90 ms |
| **intent_aware** | **0.700** | **0.532** | **0.934** | **0.886** | **0.500** | **5 ms** |

Interpretasi:

- Vector-only kuat pada semantic dan cross-lingual karena labelnya memang
  dibentuk dari aturan teks.
- Graph-only setara pada filter dan keyword, sangat cepat (p50 9-11 ms),
  tetapi nol pada references dan semantic tanpa routing.
- RRF dengan bobot sama menurunkan vector pada query semantic. Weighted RRF
  mengembalikannya ke level vector.
- Routing mengangkat kategori yang memang butuh relasi: references
  nDCG 0.560 -> 1.000, variant 0.741 -> 0.987.
- Pada kategori semantic dan cross-lingual, `intent_aware` hampir setara
  dengan vector pada v0.2 (0.503 berbanding 0.482; 0.597 berbanding 0.591).
  Itu bukan kemenangan graph. Pada v0.3, semantic justru 0.118 berbanding
  0.148.
- Expansion tidak mengubah ranking (`MRR` sama), tetapi menaikkan
  `evidence_recall` 0.572 -> 0.589 dan `context_size` 9.1 -> 14.5.

## Generasi jawaban (B1/B2/B3)

Retrieval dan generasi dipisah. Retrieval tetap di mesin ini, generasi bisa
dijalankan di endpoint OpenAI-compatible mana pun (Ollama, llama.cpp, vLLM,
API hosted).

```bash
make rag-export     # hasil retrieval -> benchmarks/rag/requests_v0.2.jsonl
make rag-generate   # -> benchmarks/rag/answers.jsonl
make rag-evaluate   # metrik sitasi, grounding, refusal, uji berpasangan
```

Detail: `benchmarks/rag/README.md`.

### Membaca B2-B4

Angka `labelP` resmi memberi nol pada jawaban tanpa sitasi. Karena itu delta
resmi mencampur citation coverage dengan precision. Untuk B2, coverage naik
dari 50/84 ke 83/84; 34 query mulai menyitir. Pada 49 penyitir bersama,
precision naik +0,115. Untuk B3, 18 query mulai menyitir; pada 50 penyitir
bersama, precision naik +0,103. G4-G2 memiliki 83 penyitir yang sama dengan
delta +0,106. Interaksi B4 sekitar -0,142 dan hanya deskriptif.

## Benchmark v0.3 (superset)

v0.3 tidak menimpa v0.2. Isinya 94 query v0.2 yang tidak diubah, ditambah 46
query baru: 8 `attribute`, 8 `mention`, 12 `variant`, 12 `semantic`, dan 6
`refusal`. Semua query baru masuk split evaluation dan diberi `subset`,
`family_id`, serta `cluster_id`.

```bash
make benchmark-build-v03
make benchmark-v03
```

Berkas: `queries_v0.3.jsonl` dan `baselines/v0.3/results.json` (salinan kanonis dari `results/v0.3.json`).

Hasil top-10, 124 query yang bisa dijawab:

| Mode | nDCG@10 |
|---|---:|
| vector | 0,687 |
| graph | 0,463 |
| hybrid | 0,560 |
| hybrid_weighted | 0,681 |
| semantic_first | 0,622 |
| intent_aware | 0,837 |

Pada subset v0.2, intent_aware tetap 0,886. Pada 40 query tambahan, 0,735.
Keluarga `semantic` turun ke 0,118 berbanding vector 0,148 pada 12 query yang
hanya membentuk lima cluster. Sebagian parafrase masih memuat petunjuk
leksikal, jadi ini bukan uji "tanpa kata kunci" yang murni. Tujuh cluster juga
muncul di kedua split.

Nama keluarga menggantikan istilah "relasional". Yang dulu disebut 28 query
relasional adalah 14 level-up dan 14 champion spell, yaitu keluarga `variant`.

Label parafrase semantic disalin dari query kanonik dengan efek yang sama,
bukan anotasi independen. Statusnya tetap silver dan perlu review manusia.

## Batasan

- Query out-of-scope tidak dihitung dalam metrik retrieval.
- Label semantic effect masih silver, confidence medium.
- Reference queries memakai relasi markup, bukan sinergi gameplay.
- `Recall@10` terbatas oleh ukuran label (`R@10 <= 10/|relevan|`). Jangan
  memakai Recall saja untuk membandingkan sistem.
- Kategori ekstensi ditambahkan untuk menguji graph, sehingga kenaikan overall
  sebagian berasal dari komposisi benchmark. Bandingkan per kategori.
- Benchmark ini mengukur retrieval, bukan kualitas jawaban LLM.
- RAGAS dan fine-tuning LoRA/QLoRA belum termasuk di runner ini.

## Pengembangan berikutnya

- Audit label terstratifikasi minimal 20 query.
- Evaluasi abstention untuk query out-of-scope.
- RAGAS pada subset terstratifikasi.
- Prompt engineering baseline B2.
- QLoRA B3 dengan data training terpisah dari query benchmark.
