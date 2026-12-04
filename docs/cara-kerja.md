# Cara Kerja RuneTerraRAG

Dokumen ini menjelaskan ekosistem yang sudah dibangun: dari file Data Dragon
sampai user mengirim query dan menerima daftar kartu. Fokusnya bukan sekadar
"fungsi apa yang dipanggil", tetapi **kenapa** data dibelah menjadi graph dan
vector, dan bagaimana hasil keduanya disatukan.

## 1. Gambaran besar

Satu sumber data dibangun menjadi dua index dengan kekuatan berbeda:

| Penyimpanan | Isi | Kekuatan | Kelemahan |
|---|---|---|---|
| **Neo4j** (graph) | `Card` + node dimensi + relasi eksplisit | filter pasti, relasi antar kartu | tidak paham makna kalimat |
| **Qdrant** (vector) | 1 vektor 1024-dim per kartu | kemiripan makna, lintas bahasa | tidak tahu angka/relasi secara exact |

Saat query masuk, keduanya dicari paralel lalu digabung dengan **Reciprocal
Rank Fusion (RRF)**. Tidak ada model reranker dan belum ada LLM.

```mermaid
flowchart LR
    A["data/latest/set*-en_us.json<br/>+ globals-en_us.json"]
    B["src.graph.extract"]
    C["data/processed/<br/>cards.jsonl · dims.jsonl<br/>edges.jsonl · aliases.json"]
    D["src.graph.load"]
    E[("Neo4j<br/>Card + dimensi + relasi")]
    F["src.vector.load<br/>embedding e5-large"]
    G[("Qdrant<br/>collection cards")]
    H["POST /query"]
    I["src.retrieval.hybrid<br/>graph + vector + RRF"]

    A --> B --> C
    C --> D --> E
    C --> F --> G
    H --> I
    I --> E
    I --> G
```

## 2. Sumber data

- `data/latest/set*-en_us.json` → **2.512 kartu**, 11 set, patch final `7_11_0`.
- `data/globals-en_us.json` → daftar region, keyword, vocab term, set, format,
  rarity, spell speed.
- `data/versioned/` **tidak di-ingest**; hanya arsip untuk backfill manual.

Keputusan penting: identitas kartu selalu **`cardCode`** (mis. `01IO015`),
bukan nama. Ada 193 nama duplikat, sehingga nama tidak aman sebagai kunci.

## 3. Tahap ekstraksi — `src/graph/extract.py`

Ini tahap yang mengubah JSON mentah menjadi artefak netral yang dipakai graph
maupun vector. Output ke `data/processed/`:

| File | Isi |
|---|---|
| `cards.jsonl` | 2.512 kartu, satu JSON per baris (properti siap Neo4j) |
| `dims.jsonl` | node dimensi: Region, Keyword, Subtype, CardSet, Format, Rarity, SpellSpeed, VocabTerm |
| `edges.jsonl` | semua relasi graph |
| `aliases.json` | nama/alias → `cardCode`, keyword, region |
| `extract_report.json` | statistik hasil ekstraksi |
| `unresolved_mentions.json` | sebutan markup yang ambigu/tidak ter-resolve |

### 3.1 Normalisasi kartu

Untuk setiap kartu:

1. Teks markup (`description`, `levelupDescription`) dibersihkan menjadi
   `descriptionRaw`. Teks asli tetap disimpan di `descriptionMarkup`.
2. Status teks diklasifikasikan:
   - `native` — ada teks mekanik asli;
   - `placeholder` — hanya placeholder gaya `<style=Variable>`;
   - `attributes_only` — benar-benar kosong (183 kartu vanilla/token).
3. `attack/health`, `cost`, `rarity`, `set`, `regions`, `keywords`, `subtypes`,
   `formats`, `patch`, aset gambar, dan flag seperti `collectible`,
   `hasNativeText`, `isChampion`, `level1TextMissing` disalin ke `CardRecord`.

Kartu tanpa teks tetap masuk ke graph **dan** vector; vector-nya dibentuk dari
atribut (nama, tipe, region, keyword, cost) agar tidak ada kartu tanpa vektor.

### 3.2 Node dimensi

Nilai yang berulang tidak disimpan sebagai string di kartu, tetapi sebagai
node hub: `Region`, `Keyword`, `Subtype`, `CardSet`, `Format`, `Rarity`,
`SpellSpeed`, `VocabTerm`. Semua memakai `name` sebagai kunci.

### 3.3 Edge yang dibangun

**Dari atribut langsung:**

```
(Card)-[:IN_REGION]->(Region)
(Card)-[:HAS_KEYWORD]->(Keyword)
(Card)-[:HAS_SUBTYPE]->(Subtype)
(Card)-[:IN_SET]->(CardSet)
(Card)-[:HAS_RARITY]->(Rarity)
(Card)-[:AVAILABLE_IN]->(Format)
(Card)-[:HAS_SPELL_SPEED]->(SpellSpeed)
```

**Dari `associatedCardRefs`:**

```
(Card)-[:ASSOCIATED_WITH {role}]->(Card)
```

`role` diinferensi dari kode keluarga dan tipe target: `LEVELS_INTO`,
`CHAMPION_SPELL`, `BACKREF_BASE`, `SAME_FAMILY`, `SKILL`, `TOKEN_OR_UNIT`,
`SPELL`, `LANDMARK`, `TRAP`, `EQUIPMENT`, `OTHER`.

**Dari parsing markup teks:**

```
(Card)-[:REFERENCES {count, spans, linkKeys, confidence}]->(Card)
(Card)-[:MENTIONS_KEYWORD {count}]->(Keyword)
(Card)-[:MENTIONS_TERM {count}]->(VocabTerm)
```

`REFERENCES` adalah hasil entity linking: `<link=card.xxx>` dicocokkan ke
`cardCode`. Resolusi memakai prioritas: self-reference → `associatedCardRefs`
sumber → nama unik global. Nama yang ambigu sengaja **tidak** dipaksa resolve;
masuk ke `unresolved_mentions.json`.

Inilah yang membuat graph lebih dari sekadar tabel atribut: kartu bisa
"menyebut" kartu lain, dan relasi itu bisa ditelusuri (`/related`).

## 4. Memuat graph — `src/graph/load.py`

Alur: pastikan artefak ada (kalau belum, jalankan extract) → muat dimensi →
muat kartu → muat edge.

Sebelum memuat, `create_schema()` membuat:

```cypher
CREATE CONSTRAINT card_cardcode_unique ...   // cardCode unik
CREATE CONSTRAINT <label>_name_unique ...    // name unik per dimensi
CREATE INDEX card_type_cost ...              // filter umum
CREATE INDEX card_set / card_rarity / card_collectible / card_text_status ...
CREATE FULLTEXT INDEX card_text              // name + descriptionRaw + flavorText
```

Pemuatan memakai `MERGE` sehingga aman dijalankan berulang (idempotent):

```cypher
UNWIND $rows AS row
MERGE (c:Card {cardCode: row.cardCode})
SET c += row.props
```

Edge dimuat per grup `(label sumber, rel, label tujuan)` dan batch 500 baris.
Properti `set` di-rename menjadi `setRef` saat load agar tidak rancu dengan
kata kunci Cypher.

Hasil di Neo4j: 2.512 `Card`, ±2.600 edge region, ±2.300 keyword, ribuan edge
format, ditambah relasi antar kartu hasil parsing markup.

## 5. Memuat vector — `src/vector/load.py`

Vector membaca **sumber yang sama**, `data/processed/cards.jsonl`, sehingga
graph dan vector tidak mungkin berbeda isi.

### 5.1 Teks embedding

`src/vector/text.py` membangun teks berlabel (bukan pipe-separated):

```text
Card: Yasuo
Type: Unit
Supertype: Champion
Region: Ionia
Keywords: Quick Attack
Cost: 4
Stats: 5 Attack, 4 Health
Description: ...
Level-up Condition: ...
```

Aturannya:

- `set`, `rarity`, dan `flavorText` tidak di-embed pada versi v1;
- spell/ability tidak ditulis `0 Attack, 0 Health`;
- Equipment memakai `Bonus Stats: +X/+Y`;
- kartu tanpa teks memakai
  `Card Description: No native card description available.`;
- `Missing Translation` dibuang dari keyword.

### 5.2 Embedding

Model default `intfloat/multilingual-e5-large` (1024 dimensi), dengan prefix
wajib:

```python
embed_passages -> "passage: <teks kartu>"   # saat indexing
_encode_query  -> "query: <pertanyaan>"     # saat search
```

Vektor dinormalisasi (`normalize_embeddings=True`), sehingga Qdrant memakai
cosine similarity.

### 5.3 Collection dan payload

- Satu point per kartu.
- Point ID deterministik: `uuid5(namespace, cardCode)` → ingest ulang tidak
  membuat duplikat.
- Payload menyimpan field untuk filter dan audit: `card_code`, `name`, `type`,
  `supertype`, `regions`, `keywords`, `subtypes`, `formats`, `cost`, `attack`,
  `health`, `set`, `rarity`, `collectible`, `has_native_text`, `text_status`,
  `patch`, plus metadata model (`embedding_model`, `text_hash`).
- Payload index dibuat untuk field yang sering difilter.
- Setelah selesai, `vector_manifest.json` ditulis sebagai bukti versi.

## 6. Saat query masuk

Endpoint di `src/api/main.py`:

```http
POST /query
{"query": "unit murah yang elusive", "top_k": 5,
 "filters": {"region": "Ionia", "keyword": "Elusive", "max_cost": 2}}
```

Handler memanggil `hybrid_search()` di `src/retrieval/hybrid.py`.

### 6.1 Cabang graph

```python
graph_filters = filters or {"text": query}
queries.search(driver, graph_filters, limit=top_k)
```

`queries.search` membangun Cypher dengan parameter (tidak ada string
interpolation dari input user):

```cypher
MATCH (c:Card)
WHERE c.type = $type
  AND $region IN c.regions
  AND c.cost <= $max_cost
RETURN c
ORDER BY c.cost, c.name
LIMIT $limit
```

Filter yang dikenali graph: `type`, `supertype`, `set`, `rarity`,
`spell_speed`, `min_cost`, `max_cost`, `min_attack`, `max_attack`,
`min_health`, `max_health`, `collectible`, `has_text`, `region`, `keyword`,
`subtype`, `format`, dan `text`.

Kalau tidak ada filter, `text` = query dan graph mencari `CONTAINS` di nama,
deskripsi, flavor text. Ini cocok untuk nama kartu ("Yasuo"), tetapi tidak
untuk kalimat panjang.

### 6.2 Cabang vector

```python
vector_search(query, filters, top_k)
```

1. Query di-embed dengan prefix `query:`.
2. Filter diterjemahkan ke Qdrant (`build_qdrant_filter`):
   - skalar → `MatchValue` (`type`, `set`, `rarity`, ...);
   - list → `MatchAny` (`region`, `keyword`, ...);
   - boolean → `MatchValue`;
   - min/max → `Range`.
3. Qdrant mengembalikan `top_k` point terdekat, sudah diurutkan cosine dan
   dideduplikasi by `card_code`.

### 6.3 Normalisasi

Graph memakai camelCase (`cardCode`, `setRef`, `hasNativeText`), vector
memakai snake_case (`card_code`, `set`, `has_native_text`). `_normalize_card`
menyamakan keduanya ke field tetap:

```
card_code, name, type, supertype, regions, keywords, subtypes, formats,
cost, attack, health, rarity, set, collectible, has_native_text,
text_status, fusion_score
```

Field mentah seperti `assetFull` atau `descriptionMarkup` dibuang dari output
hybrid. `score` (cosine) muncul bila payload yang dipakai berasal dari cabang
vector (lihat keterbatasan di bagian 10).

### 6.4 RRF

```python
for rank, item in enumerate(results, start=1):
    score[card_code] += 1 / (60 + rank)
```

Kartu yang muncul di **dua** daftar mendapat dua kontribusi. `k = 60` membuat
selisih rank berdekatan kecil, sehingga konsensus lebih penting daripada
peringkat ekstrem di satu sisi. Hasil diurutkan menurun lalu dipotong `top_k`.

Contoh nyata:

| Kartu | Graph | Vector | `fusion_score` | Posisi |
|---|---|---|---|---|
| The Mourned | rank 4 | rank 4 | `1/64 + 1/64 = 0.03125` | 1 |
| Dancing Droplet | rank 1 | — | `1/61 = 0.01639` | 2 |
| Airis | — | rank 1 | `1/61 = 0.01639` | 3 |

## 7. Contoh satu query, langkah demi langkah

Query: `"unit murah yang elusive"` + filter `region=Ionia, keyword=Elusive,
max_cost=2`.

1. **Graph** mencari kartu Ionia yang punya keyword Elusive dan cost ≤ 2,
   urut cost/nama → mengembalikan kandidat (mis. Dancing Droplet, The Mourned,
   Fading Husk).
2. **Vector** meng-embed kalimat, mencari kemiripan makna dengan filter yang
   sama → mengembalikan kandidat (mis. Airis, The Mourned).
3. **Normalisasi** menyamakan bentuk kedua daftar.
4. **RRF** memberi skor; The Mourned yang ada di dua daftar naik ke #1.
5. API mengembalikan `results` berisi field tetap + `fusion_score`.

Perhatikan: tanpa filter, graph biasanya kosong untuk kalimat bebas, sehingga
hasil efektif = vector saja. Itu keterbatasan yang diketahui, bukan bug.

## 8. Endpoint lain

| Endpoint | Fungsi | Sumber |
|---|---|---|
| `GET /health` | cek koneksi Neo4j | Neo4j |
| `GET /cards/{card_code}` | detail kartu + kartu terkait | graph |
| `GET /search` | filter kartu tanpa ranking makna | graph |
| `GET /related/{card_code}` | telusuri relasi (default `ASSOCIATED_WITH`, `REFERENCES`) | graph |
| `GET /aggregate` | hitung per type/set/rarity/cost/region/keyword/subtype/format | graph |
| `POST /query` | hybrid graph + vector | RRF |

Fungsi graph lain yang tersedia sebagai modul: `compare()`, `level_up()`,
`mentions_of()`.

## 9. Konfigurasi dan perintah

Konfigurasi terpusat di `src/common/config.py`, dibaca dari environment
(`.env` untuk lokal, Compose untuk Docker):

| Variabel | Default |
|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `runeterra123` |
| `QDRANT_URL` | `http://localhost:6333` |
| `QDRANT_COLLECTION` | `cards` |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-large` |
| `EMBEDDING_DIM` | `1024` |
| `BATCH_SIZE` | `500` |

Perintah utama:

```bash
make up                    # Neo4j + Qdrant
make load-graph            # extract (jika perlu) + load Neo4j
make load-vector-recreate  # embed + upsert Qdrant (paling lama)
make verify                # validasi graph
make vector-verify         # validasi collection
make test                  # pytest
docker compose up -d api   # API di :8000 (butuh dependency vector)
```

`make load-vector-recreate` mengunduh model (±2GB) pada run pertama lalu
meng-embed 2.512 kartu. Container API memakai `Dockerfile.vector` karena
membutuhkan `qdrant-client` dan `sentence-transformers`.

## 10. Keterbatasan yang perlu diketahui

- **Belum ada LLM**: `/query` mengembalikan daftar kartu, bukan jawaban
  natural.
- **Belum ada query understanding**: "Ionia" atau "murah" dalam kalimat tidak
  otomatis menjadi filter; user harus mengirim `filters`.
- **Graph belum relevance-ranked**: kandidat graph masih `ORDER BY cost, name`.
  Full-text index `card_text` sudah dibuat tetapi belum dipakai
  `queries.search`.
- **Kualitas hybrid bergantung bentuk query**: kalimat bebas → vector-only.
- **`score` cosine hilang** untuk kartu yang muncul di graph lebih dulu,
  karena payload yang dipakai RRF adalah kemunculan pertama.
- **183 kartu tanpa teks native**: vektornya hanya dari atribut, jadi kualitas
  semantic-nya lebih rendah.
- **Tidak ada data deck/match/meta**: pertanyaan win-rate tidak bisa dijawab.

## 11. Peta modul

```
src/
├─ common/
│  ├─ config.py        # env & path
│  ├─ models.py        # CardRecord, DimensionNode, EdgeRecord
│  └─ text.py          # normalisasi, markup, status teks
├─ graph/
│  ├─ extract.py       # JSON mentah -> cards/dims/edges/aliases
│  ├─ load.py          # artefak -> Neo4j
│  ├─ schema.py        # constraint, index, rel type
│  ├─ queries.py       # Cypher search/detail/related/aggregate/compare
│  ├─ validate.py      # validasi isi graph
│  └─ reset.py         # hapus graph
├─ vector/
│  ├─ text.py          # teks embedding berlabel
│  ├─ schema.py        # collection, payload, point ID
│  ├─ load.py          # embedding + upsert Qdrant
│  ├─ search.py        # vector_search + filter Qdrant
│  └─ validate.py      # validasi collection
├─ retrieval/
│  └─ hybrid.py        # graph + vector + RRF
└─ api/
   └─ main.py          # FastAPI
```

Kalau membaca kode, urutannya paling mudah: `extract.py` → `load.py` (graph)
→ `vector/text.py` → `vector/load.py` → `vector/search.py` → `hybrid.py` →
`api/main.py`.
