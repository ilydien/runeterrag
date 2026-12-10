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
├─ run.py                        # runner semua mode retrieval statis
├─ v04/                          # workflow benchmark 120 query
├─ baselines/v0.1/               # snapshot core 47
├─ baselines/v0.2/               # snapshot extended 94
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
python -m benchmarks.run --queries benchmarks/queries_v0.2.jsonl --split evaluation --mode vector
```

Di Docker, benchmark bisa dijalankan dari image API sambil me-mount repo:

```bash
docker compose run --rm \
  -v "$PWD:/app" -w /app \
  api python -m benchmarks.run --mode all --top-k 10
```

### Sumber kandidat graph

`--graph-provider` memilih dari mana filter/Cypher graph berasal:

| Provider | Arti |
|---|---|
| `gold` | `query.filters` dari file benchmark (baseline lama, default) |
| `regex` | `parse_query_filters()` tanpa oracle filter |
| `llm` | text-to-Cypher dari query mentah |

Contoh:

```bash
python -m benchmarks.run \
  --queries benchmarks/queries_v0.2.jsonl \
  --mode all --top-k 10 \
  --graph-provider llm \
  --cypher-cache benchmarks/results/cypher_cache.jsonl \
  --output benchmarks/results/v0.2_llm.json
```

`llm` memakai `API_LLM_*` dari `.env`. Jika API gagal, provider mencatat
`cypher_used_fallback=true` dan memakai regex. Hasil baru tidak menimpa
`benchmarks/baselines/`.

## Mode

| Mode | Arti |
|---|---|
| `vector` | vector-only |
| `graph` | graph-only dengan ranking relevansi |
| `hybrid` | graph + vector + RRF, tanpa expansion |
| `hybrid_expand` | hybrid + post-fusion 1-hop expansion |
| `hybrid_weighted` | weighted RRF, graph weight 0.5 |
| `semantic_first` | vector seeds -> graph related 1-hop |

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

Extended 94 query:

| Mode | R@10 | P@10 | MRR | nDCG@10 | EvC | p50 |
|---|---:|---:|---:|---:|---:|---:|
| vector | 0.634 | 0.476 | 0.717 | 0.718 | 0.369 | 80 ms |
| graph | 0.473 | 0.286 | 0.468 | 0.494 | 0.357 | 11 ms |
| hybrid | 0.572 | 0.399 | 0.612 | 0.617 | 0.369 | 97 ms |
| hybrid_expand | 0.572 | 0.399 | 0.612 | 0.617 | 0.369 | 103 ms |
| hybrid_weighted | 0.632 | 0.474 | 0.706 | 0.706 | 0.381 | 95 ms |
| semantic_first | 0.589 | 0.404 | 0.704 | 0.648 | 0.345 | 90 ms |

Interpretasi:

- Vector-only kuat pada semantic dan cross-lingual karena labelnya memang
  dibentuk dari aturan teks.
- Graph-only setara pada filter dan keyword, sangat cepat (p50 9-11 ms), tetapi
  nol pada references dan semantic karena mode graph generik tidak diarahkan ke
  edge atau fungsi yang tepat.
- RRF dengan bobot sama menurunkan vector pada query semantic. Weighted RRF
  mengembalikannya ke level vector, bukan di atasnya.
- Graph-only tidak lebih baik pada keluarga query tambahan v0.3: `mention`
  0.000 berbanding vector 0.728, `variant` 0.663 berbanding 0.771, dan
  `semantic` 0.000 berbanding 0.148.
- Expansion tidak mengubah ranking (`MRR` sama), tetapi menaikkan
  `evidence_recall` 0.572 -> 0.589 dan `context_size` 9.1 -> 14.5.

## Generation

Eksperimen generation G1–G4 sudah dihapus. Generation runtime sekarang memakai
`POST /query` dan satu API LLM (`API_LLM_*`). Refusal tetap deterministik.
Tidak ada lagi benchmark generation atau adapter QLoRA sebagai gate.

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

Pada subset v0.2 vector 0,718 dan hybrid_weighted 0,706; pada 40 query
tambahan vector 0,621 dan hybrid_weighted 0,628, sehingga selisihnya kecil dan
berbalik arah. Keluarga `semantic` turun ke 0,118 berbanding vector 0,148 pada 12 query yang
hanya membentuk lima cluster. Sebagian parafrase masih memuat petunjuk
leksikal, jadi ini bukan uji "tanpa kata kunci" yang murni. Tujuh cluster juga
muncul di kedua split.

Nama keluarga menggantikan istilah "relasional". Yang dulu disebut 28 query
relasional adalah 14 level-up dan 14 champion spell, yaitu keluarga `variant`.

Label parafrase semantic disalin dari query kanonik dengan efek yang sama,
bukan anotasi independen. Statusnya tetap silver dan perlu review manusia.

## Benchmark v0.4 (qrels baru)

v0.4 adalah benchmark baru, bukan superset v0.2 atau v0.3. Isinya 120 query independen, 20 per kategori:

| Kategori | Definisi |
|---|---|
| `entity_lookup` | identifikasi kartu berdasarkan identitas |
| `structured_filter` | filter atribut eksplisit |
| `relational` | satu relasi antarkartu |
| `multi_hop` | minimal dua relasi antarkartu |
| `semantic` | makna dan efek kartu |
| `mixed` | hard constraint + semantik |

Workflow ada di `notebooks/01_build_qrels.ipynb`. Notebook adalah satu-satunya entrypoint. Tidak ada CLI, mode offline, atau konfigurasi pilot terpisah. Isi `.env` lebih dulu, lalu set `RUN_FULL_BUILD = True`.

Urutan sel: setup dan cek LLM, build specs, generate 120 query, inspeksi query, preview rule labels, LLM annotation, review queue, koreksi manual, export, analisis. Generation memakai 30 batch, 4 query per request, dengan progress bar dan checkpoint per batch. Semantic annotation memeriksa semua kartu secara batch (70 kartu/request) dengan concurrency terbatas 16 (`LLM_MAX_WORKERS`). Progress ditampilkan per batch. Jika proses terputus, jalankan ulang notebook dengan konfigurasi sama; checkpoint melanjutkan bagian yang belum selesai.

Output penuh: `benchmarks/queries_v0.4.jsonl`. Qrels tidak memakai hasil vector, graph, atau hybrid retrieval. Field `filters`, `reference_filters`, dan `required_evidence` tidak ditulis di level atas agar tidak menjadi input retriever. Label tetap silver-standard sampai verifikasi manusia memadai.

Evaluasi retrieval v0.4 ada di `notebooks/02_retrieval.ipynb` dan memakai modul `benchmarks/v04/retrieval.py`. Hanya tiga mode yang diuji: `vector` tanpa filter, `graph` dengan text-to-Cypher, dan `hybrid` RRF paralel. Provider `gold` dan `regex` tidak dipakai karena benchmark tidak membawa filter referensi. Fallback regex dihitung gagal, bukan hasil graph, supaya klaim text-to-Cypher tetap sah. Metriknya nDCG@10, MRR, Precision@10, dan Recall@10, dilaporkan agregat, per kategori, dan per split. Checkpoint per query dan cache Cypher ada di `benchmarks/runs/v04/`.

### Generation v0.5

`benchmarks/v04/generate_answers.py` menjalankan hybrid retrieval lalu
menghasilkan jawaban melalui `API_LLM_*`. Output v2 menyimpan `question`,
`answer`, exact `generation_contexts`, `generation_messages`, `context_hash`,
`retrieved_card_codes`, `generation_card_codes`, `response_status`, dan
metadata retrieval/generation yang siap dipakai RAGAS v2.

```bash
make generate-v05
# atau
python -m benchmarks.v04.generate_answers --limit 5
```

Output default: `benchmarks/runs/v05/ragas_v2/generation_hybrid.jsonl`.
Untuk isolasi satu query, gunakan output terpisah:

```bash
.venv/bin/python -m benchmarks.v04.generate_answers \
  --query-id SF19 \
  --output benchmarks/runs/v05/ragas_v2_sf19/generation_hybrid.jsonl
```

Install dependency RAGAS terlebih dahulu:

```bash
.venv/bin/pip install -r requirements-ragas.txt
# GPU: pasang torch CUDA bila belum.
.venv/bin/pip install --force-reinstall "torch==2.14.1+cu130" \
  --index-url https://download.pytorch.org/whl/cu130
```

Evaluasi RAGAS v2 memakai judge `gpt-6-luna` lewat API dan embedding lokal
`intfloat/multilingual-e5-large` di GPU, sama dengan embedding Qdrant. Evaluator
ini memakai hardened prompts dan output validation; bukan konfigurasi vanilla:

```bash
make ragas-v05
# isolasi satu query (gunakan root terpisah)
.venv/bin/python -m benchmarks.v04.ragas_eval_v2 \
  --query-id SF19 \
  --input benchmarks/runs/v05/ragas_v2_sf19/generation_hybrid.jsonl \
  --root benchmarks/runs/v05/ragas_v2_sf19
```

Output v2:

```text
benchmarks/runs/v05/ragas_v2/
    generation_hybrid.jsonl
    ragas_results.json
    ragas_per_query.jsonl
    ragas_traces.jsonl
    ragas_low_scores.html
    ragas_cache/
    manifest.json
```

Report HTML untuk skor rendah (faithfulness/answer relevancy) dapat dibuat dengan:

```bash
make ragas-report-v05
```

Output: `benchmarks/runs/v05/ragas_v2/ragas_low_scores.html`.
Report legacy tetap tersedia lewat `make ragas-report`.

## Batasan

- Query out-of-scope tidak dihitung dalam metrik retrieval.
- Label semantic effect masih silver, confidence medium.
- Reference queries memakai relasi markup, bukan sinergi gameplay.
- `Recall@10` terbatas oleh ukuran label (`R@10 <= 10/|relevan|`). Jangan
  memakai Recall saja untuk membandingkan sistem.
- Kategori ekstensi ditambahkan untuk menguji graph, sehingga kenaikan overall
  sebagian berasal dari komposisi benchmark. Bandingkan per kategori.
- Benchmark ini mengukur retrieval, bukan kualitas jawaban LLM.
- RAGAS mengukur faithfulness dan answer relevancy; citations tidak dinilai
  langsung oleh metrik tersebut.
- Generation runtime memakai API eksternal; embedding RAGAS memakai GPU lokal.

## Pengembangan berikutnya

- Audit label terstratifikasi minimal 20 query.
- Evaluasi abstention untuk query out-of-scope.
- Audit klaim/citation untuk jawaban yang skor faithfulness-nya rendah.
- Perbaikan entity resolution pada text-to-Cypher.
