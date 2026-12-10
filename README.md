# RuneTerraG

Hybrid Graph RAG untuk dataset **Legends of Runeterra (LoR) Data Dragon**.
Proyek ini menggabungkan **Neo4j** (graph), **Qdrant** (vector), dan **FastAPI**
sebagai kerangka integrasi.

> Status: graph, vector, hybrid retrieval, API, dan web UI sudah terintegrasi.
> LLM bersifat opsional; tanpa API key, sistem memakai jawaban deterministik
> berbasis bukti retrieval.

## Cakupan data

- **latest-only**: `data/latest/*.json` + `data/globals-en_us.json`
- 2.512 kartu, 11 set, patch final `7_11_0`
- `data/versioned/` **tidak di-ingest** (hanya arsip/backfill)

## Quick start (Docker)

```bash
cp .env.example .env
make up              # Neo4j + Qdrant
make load-graph      # ekstrak + load graph
make load-vector     # embedding + upsert Qdrant
make vector-verify   # validasi collection Qdrant
make verify          # validasi graph
make web             # API + web UI
```

Neo4j Browser: http://localhost:7474 (user `neo4j`, password dari `.env`).
API: http://localhost:8000/docs.
Web: http://localhost:3000.

## Web UI (preview)

UI ada di `web/` (Astro):

- `/` — landing, architecture, ringkasan atlas, method
- `/archive` — graph knowledge di kiri + chat oracle di kanan
- `/atlas` — gallery 2.512 kartu dengan filter region/set/type/rarity/format/mana, search, dan sort
- `/docs` — penjelasan arsitektur, status, dan pembuat proyek

Halaman `/archive` memakai API hybrid (`POST /query`) untuk jawaban dan bukti
graph. Jika API tidak tersedia, UI jatuh ke katalog lokal sebagai fallback.
Halaman `/atlas` tetap memakai katalog statis agar filter 2.512 kartu tetap
cepat. Nginx mem-proxy `/api` ke service `api:8000`, sehingga tidak ada
perbedaan port antara web dan API.

Asset turunan **tidak di-commit** ke Git. Jika `data/image` tidak tersedia,
`prepare-assets.py` membuat thumbnail placeholder agar clean clone tetap bisa
build dan menampilkan kartu. Untuk mengambil artwork asli dan meregenerasi
thumbnail:

```bash
make fetch-card-images
```

```bash
# generate web/public/data/*.json + web/public/cards/*.webp
python3 web/scripts/prepare-assets.py

# build API + web
make web
# buka http://localhost:3000
```

Atau jalankan lokal:

```bash
cd web
npm install
npm run prepare:assets
npm run dev
```

Detail: `web/src/pages/archive.astro`, `web/src/pages/atlas.astro`,
`web/src/lib/catalog.ts`, `web/src/lib/archive-engine.ts`,
`web/src/lib/graph.ts`, dan `web/src/styles/global.css` untuk palet/tipografi.
Tidak memakai JetBrains Mono.

## Perintah Make

| Perintah | Fungsi |
|---|---|
| `make up` | jalankan Neo4j + Qdrant |
| `make web` | build + jalankan UI Astro di port 3000 |
| `make extract` | ekstrak `latest` → `data/processed/` |
| `make load-graph` | ekstrak (jika perlu) + load ke Neo4j |
| `make load-vector` | embedding `cards.jsonl` + upsert Qdrant |
| `make load-vector-recreate` | drop collection lalu rebuild dari awal |
| `make vector-verify` | validasi jumlah dan identitas collection Qdrant |
| `make verify` | validasi isi graph |
| `make reset-graph` | hapus semua node/edge |
| `make down` | hentikan semua service |
| `make test` | jalankan pytest lokal |
| `make validate` | validasi manifest, kontrak 2x2, kohort, retrieval, filter, dan klaim dokumen |
| `make manifest-verify` | verifikasi checksum artefak beku |

## Run lokal (tanpa Docker)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export NEO4J_URI=bolt://localhost:7687
export DATA_DIR=./data
export PROCESSED_DIR=./data/processed

python -m src.graph.extract
python -m src.graph.load
python -m src.graph.validate

pip install -r requirements-vector.txt
python -m src.vector.load --recreate
python -m src.vector.validate
python -m src.vector.search "kartu yang membekukan musuh"
```

## Struktur repo

```
.
├─ docker-compose.yml
├─ Dockerfile
├─ Dockerfile.vector
├─ Makefile
├─ requirements.txt
├─ requirements-vector.txt
├─ data/
│  ├─ latest/                 # dataset sumber
│  ├─ globals-en_us.json
│  └─ processed/              # artefak hasil ekstraksi
├─ src/
│  ├─ common/                 # config, model, text helper
│  ├─ graph/                  # extract, load, queries, validate, reset
│  ├─ vector/                 # teks embedding, schema, ingest, search
│  ├─ retrieval/              # graph ranking, RRF, hybrid, mode demo
│  └─ api/                    # FastAPI, LLM adapter
├─ web/                       # Astro UI + nginx proxy
├─ tests/
└─ docs/
   ├─ kontrak-integrasi.md
   └─ arsitektur.md
```

## Skema graph singkat

```
(Card)-[:IN_REGION]->(Region)
(Card)-[:HAS_KEYWORD]->(Keyword)
(Card)-[:HAS_SUBTYPE]->(Subtype)
(Card)-[:IN_SET]->(CardSet)
(Card)-[:HAS_RARITY]->(Rarity)
(Card)-[:AVAILABLE_IN]->(Format)
(Card)-[:HAS_SPELL_SPEED]->(SpellSpeed)
(Card)-[:ASSOCIATED_WITH {role}]->(Card)
(Card)-[:REFERENCES {count, spans}]->(Card)
(Card)-[:MENTIONS_KEYWORD {count}]->(Keyword)
(Card)-[:MENTIONS_TERM {count}]->(VocabTerm)
```

## Vector retrieval

- Collection Qdrant: `cards`
- Model: `intfloat/multilingual-e5-large` (1024 dimensi, cosine)
- Prefix E5: `passage:` saat indexing, `query:` saat search
- Identitas: `card_code` di payload, UUID5 deterministik dari `cardCode`
- Teks embedding berlabel, bukan pipe-separated
- `Missing Translation` dibuang dari keyword untuk kebutuhan vector
- Flavor text tetap di graph, belum di-embed pada v1

Payload penting: `card_code`, `name`, `type`, `supertype`, `regions`,
`keywords`, `subtypes`, `formats`, `cost`, `attack`, `health`, `set`,
`rarity`, `collectible`, `has_native_text`, `has_embedding_text`,
`text_status`, `patch`, `embedding_model`, `text_hash`.

Manifest ingestion ditulis ke `data/processed/vector_manifest.json`.

## API

Endpoint utama:

| Method | Path | Fungsi |
|---|---|---|
| GET | `/health` | cek Neo4j dan Qdrant |
| GET | `/search` | pencarian graph |
| POST | `/vector/search` | pencarian vector |
| POST | `/hybrid/search` | graph + vector + RRF |
| POST | `/query` | jawaban hybrid dengan sitasi `cardCode` |

`/query` memakai satu API LLM (`API_LLM_*`) untuk operasi definition, card,
filter, relation, dan semantic. Refusal tetap deterministik: `Bukti tidak cukup.`
Tanpa API key, API memakai fallback deterministik berbasis bukti.

## Benchmark

Benchmark silver-standard ada di `benchmarks/`.

```bash
make benchmark-build      # core 47 query -> benchmarks/queries.jsonl
make benchmark-extended   # core + ekstensi -> benchmarks/queries_v0.2.jsonl
make benchmark            # jalankan semua mode pada query core
make benchmark-build-v03  # v0.2 + 46 query baru -> queries_v0.3.jsonl
make benchmark-v03        # jalankan semua mode pada v0.3
```

Benchmark v0.5 dibangun lewat `notebooks/01_build_qrels_v2.ipynb`, bukan CLI.
Gate LLM default `False`; satu konfigurasi `RUN_FULL_BUILD` menjalankan seluruh
pipeline 120 query. Output penuh: `benchmarks/queries_v0.5.jsonl`.

Generation v0.5 memakai hybrid retrieval + `API_LLM_*`:

```bash
make generate-v05
```

Output default: `benchmarks/runs/v05/ragas_v2/generation_hybrid.jsonl`.
Artefak v0.4 tetap disimpan sebagai baseline/legacy.

Evaluasi RAGAS v2 memakai judge API `gpt-6-luna` dan embedding lokal
`intfloat/multilingual-e5-large` di GPU (sama dengan Qdrant). Evaluator v2
memakai hardened prompts dan output validation, bukan konfigurasi vanilla:

```bash
make ragas-v05
```

Report HTML low-score + trace:

```bash
make ragas-report-v05
```

Evaluator legacy v0.4 tetap tersedia: `make generate-v04`, `make ragas-v04`, dan
`make ragas-report`.

Mode:

```text
vector
graph
hybrid
hybrid_expand
hybrid_weighted
semantic_first
```

Tidak ada router yang memilih mode otomatis. Pada demo, mode dipilih eksplisit
lewat UI. Pada benchmark, setiap mode dijalankan pada himpunan query yang sama.

Metrik retrieval: Recall@K, Precision@K, MRR, nDCG@K, latency p50/p95.
Metrik evidence: evidence recall/precision/completeness, context size.

Hasil v0.2 (top-10, silver labels):

```text
core 47 query           ext 94 query
vector          nDCG 0.821   nDCG 0.718
graph           nDCG 0.600   nDCG 0.494
hybrid          nDCG 0.710   nDCG 0.617
hybrid_weighted nDCG 0.816   nDCG 0.706
semantic_first  nDCG 0.721   nDCG 0.648
```

Vector adalah mode terkuat secara agregat. Graph hanya kompetitif saat query
cocok dengan filter exact: kategori `attribute` 1,000 di vector dan graph,
tetapi `mention` vector 0,728 berbanding graph 0,000, `variant` 0,771 berbanding
0,663, dan `semantic` 0,148 berbanding 0,000 pada query tambahan v0.3. Hybrid
dan weighted tidak otomatis lebih baik dari vector; RRF setara justru turun ke
0,617, sedangkan bobot graph 0,5 memulihkan sebagian ke 0,706.

Hasil v0.3 (140 query, 124 bisa dijawab, top-10, silver labels):

```text
vector          nDCG 0.687
graph           nDCG 0.463
hybrid          nDCG 0.560
hybrid_weighted nDCG 0.681
semantic_first  nDCG 0.622
```

Pada subset v0.2 vector 0,718 dan hybrid_weighted 0,706. Pada 40 query
tambahan vector 0,621 dan hybrid_weighted 0,628, jadi selisihnya kecil dan
berbalik arah. Keluarga `semantic` turun ke 0.118 berbanding vector 0.148. Sebagian parafrase
masih memuat petunjuk leksikal, dan 12 query semantic hanya membentuk lima
cluster, jadi ini bukan uji generalisasi semantik yang independen. Detail:
`benchmarks/README.md`.

Label dibuat dari aturan deterministik, markup, associated role, dan aturan
teks. Label semantic effect masih silver dan belum divalidasi ahli. Detail dan
batasan: `benchmarks/README.md` dan `benchmarks/baselines/v0.2/README.md`.

## Generation via API

Generation runtime memakai satu API LLM untuk `POST /query`:

```dotenv
API_LLM_API_KEY=...
API_LLM_BASE_URL=https://opencode.ai/inference/go/openai/v1
API_LLM_MODEL=deepseek-v4.1-flash
API_LLM_TIMEOUT=60
API_LLM_MAX_TOKENS=1600
```

Operasi yang memakai LLM: `definition`, `card`, `filter`, `relation`, dan
`semantic`. Operasi `refusal` selalu deterministik. Jika API gagal, sitasi tidak
valid, atau `content` kosong, API kembali ke jawaban deterministik.

Eksperimen generation G1–G4 sudah dihapus. Tidak ada lagi grid benchmark
generation atau adapter QLoRA sebagai gate.

## Handoff vector

Vector yang sudah jadi dibagikan sebagai **snapshot Qdrant** lewat GitHub
Release, bukan di-commit ke Git.

```text
Release tag: vectors-7_11_0-e5large-v1
Asset: runeterra-cards-7_11_0-e5large-v1.snapshot
Asset: runeterra-cards-7_11_0-e5large-v1.sha256
Asset: vector_manifest.json
```

Membuat snapshot dari collection lokal:

```bash
make snapshot-vector
```

Restore snapshot di mesin lain:

```bash
make restore-vector SNAPSHOT=runeterra-cards-7_11_0-e5large-v1.snapshot
make vector-verify
```

Panduan lengkap: `docs/handoff-vector.md`.

Snapshot hanya menggantikan embedding corpus. Query tetap membutuhkan model
`intfloat/multilingual-e5-large`.

## Text-to-Cypher Graph/Hybrid

Graph dan Hybrid bisa memakai filter regex lama atau Cypher dari LLM. Atur di
`.env`:

```dotenv
CYPHER_PROVIDER=llm
API_LLM_API_KEY=...
API_LLM_BASE_URL=https://opencode.ai/inference/go/openai/v1
API_LLM_MODEL=deepseek-v4.1-flash
API_LLM_MAX_RETRIES=2
```

Jika API gagal atau Cypher tetap salah setelah retry, retrieval kembali ke regex
dan mencatat `cypher_used_fallback=true`. Untuk eksperimen A:

```bash
python -m benchmarks.run \
  --queries benchmarks/queries_v0.2.jsonl \
  --mode all --top-k 10 \
  --graph-provider llm \
  --cypher-cache benchmarks/results/cypher_cache.jsonl \
  --output benchmarks/results/v0.2_llm.json
```

Pembanding `gold` dan `regex` untuk v0.2 ada di
`notebooks/archive/02b_retrieval_llm.ipynb`. Evaluasi retrieval v0.4 memakai
`notebooks/02_retrieval.ipynb` dengan provider text-to-Cypher saja.

## Catatan data penting

- 183 kartu tanpa `descriptionRaw` (179 vanilla + 4 placeholder).
- 43 kartu punya keyword `Missing Translation` (23 collectible). Graph masih
  menyimpannya; vector membuangnya dari teks dan payload keyword.
- 12 champion level 1 tanpa teks (Darius, Lucian, Lux, Fiora, Jinx,
  Tryndamere, Kalista, Thresh, Nautilus, Sivir, LeBlanc, Pantheon).
- 4 placeholder: `02BW041`, `02BW030T4`, `06SH008`, `06SH010`.
- `06DE048` Blocking Badgerbear kehilangan teks di `7_11_0`.
- 3 Equipment mencurigakan: `06DE032`, `06FR024`, `06NX026`.
- Tidak ada data deck/match/meta.

Detail lengkap: `docs/kontrak-integrasi.md`.

## Kolaborasi

| Bagian | PIC | Mulai dari |
|---|---|---|
| Graph ingestion | Lolo | `src/graph/` |
| Vector ingestion | Yuda | `src/vector/load.py` |
| Hybrid + API | Kesan | `src/retrieval/hybrid.py`, `src/api/main.py` |
