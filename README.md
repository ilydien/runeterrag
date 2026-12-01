# RuneTerraG

Hybrid Graph RAG untuk dataset **Legends of Runeterra (LoR) Data Dragon**.
Proyek ini menggabungkan **Neo4j** (graph), **Qdrant** (vector), dan **FastAPI**
sebagai kerangka integrasi.

> Status: graph ingestion dan vector ingestion sudah diimplementasikan;
> hybrid retrieval masih stub untuk dikerjakan Kesan.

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
```

Neo4j Browser: http://localhost:7474 (user `neo4j`, password dari `.env`).
API: http://localhost:8000/docs (setelah `docker compose up api`).

## Web UI (preview)

UI ada di `web/` (Astro):

- `/` — landing, architecture, ringkasan atlas, method
- `/archive` — graph knowledge di kiri + chat oracle di kanan
- `/atlas` — gallery 2.512 kartu dengan filter region/set/type/rarity/format/mana, search, dan sort
- `/docs` — penjelasan arsitektur, status, dan pembuat proyek

Saat ini UI **belum terhubung ke Neo4j/API**. Graph, pencarian, dan jawaban
dibangun dari katalog lokal `data/latest`; gambar memakai thumbnail WebP lokal
dari `data/image`. Asset turunan **tidak di-commit** ke Git.

```bash
# generate web/public/data/*.json + web/public/cards/*.webp dari data lokal
python3 web/scripts/prepare-assets.py

# build + jalankan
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
│  ├─ retrieval/              # RRF + stub hybrid (Kesan)
│  └─ api/                    # FastAPI skeleton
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
