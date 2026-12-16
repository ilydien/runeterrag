# RuneTerraG

Hybrid Graph Retrieval-Augmented Generation (GraphRAG) untuk pengetahuan kartu Legends of Runeterra. RuneTerraG menggabungkan Neo4j, Qdrant, FastAPI, dan antarmuka Astro untuk pencarian kartu dan jawaban berbasis bukti.

## Arsitektur

- Neo4j menyimpan atribut, entitas, dan relasi eksplisit antarkartu.
- Qdrant menyimpan embedding multilingual-e5-large (1.024 dimensi, cosine similarity).
- Hybrid retrieval menggabungkan vector dan text-to-Cypher menggunakan Reciprocal Rank Fusion (RRF).
- Generation menyusun jawaban berdasarkan konteks kartu dan sitasi cardCode.

Korpus menggunakan Riot Data Dragon patch 7_11_0: 2.512 kartu dari 11 set. Data historis tidak di-ingest.

## Menjalankan aplikasi

Prasyarat: Docker dan Docker Compose. Isi konfigurasi .env sesuai [.env.example](.env.example).

```sh
cp .env.example .env
make up
make load-graph
make load-vector
make vector-verify
make verify
make web
```

Sebagai alternatif embedding ulang, gunakan [snapshot Qdrant](#snapshot-qdrant). Model embedding tetap diperlukan untuk query. Untuk text-to-Cypher dan generation berbasis LLM, konfigurasi API_LLM_* dan CYPHER_PROVIDER=llm sesuai .env.example.

| Layanan | Alamat |
|---|---|
| Web | http://localhost:3000 |
| API (OpenAPI) | http://localhost:8000/docs |
| Neo4j Browser | http://localhost:7474 |

Web menyediakan katalog (/atlas), pencarian dan tanya jawab (/archive), serta dokumentasi (/docs). Artwork opsional dapat diunduh dengan `make fetch-card-images`; tanpa artwork, build menggunakan placeholder.

## Evaluasi

Benchmark v0.5 mencakup 120 query, enam kategori dengan 20 query per kategori, dan 1.986 label relevansi silver-standard. Evaluasi retrieval menggunakan top-10, pool 30 per retriever, dan RRF k=60.

| Mode | nDCG@10 | MRR@10 | Precision@10 | Recall@10 |
|---|---:|---:|---:|---:|
| Vector | 0,560 | 0,619 | 0,226 | 0,552 |
| Graph | 0,680 | 0,698 | 0,256 | 0,610 |
| Hybrid | 0,748 | 0,790 | 0,287 | 0,676 |

Evaluasi generation hybrid dengan RAGAS v2 menghasilkan faithfulness 0,853 dan answer relevancy 0,866 pada 120 query. Pada 112 respons non-abstain, nilainya 0,879 dan 0,921. Angka ini merupakan hasil eksperimen tersimpan, bukan pengukuran ulang kode terkini.

Hybrid unggul secara agregat, tetapi tidak pada setiap kategori. Label silver belum diverifikasi manusia secara sistematis. Faithfulness mengukur kesesuaian jawaban dengan konteks, bukan kebenaran mutlak.

Lihat [benchmark](benchmarks/README.md) dan [notebook](notebooks/README.md) untuk metodologi dan reproduksi. Output notebook dapat dibaca tanpa eksekusi ulang. Hasil retrieval final tersedia di [benchmarks/v05/artifacts/retrieval/](benchmarks/v05/artifacts/retrieval/). Run baru dan artefak mentah RAGAS di benchmarks/runs/ tidak dilacak Git.

## Struktur

| Path | Isi |
|---|---|
| src/graph/ | Ekstraksi, ingestion, query Neo4j |
| src/vector/ | Embedding, ingestion, pencarian Qdrant |
| src/retrieval/ | Retrieval dan fusion |
| src/answer/, src/generation/ | Konteks dan generation |
| src/api/ | FastAPI |
| web/ | Antarmuka Astro |
| data/ | Data Dragon |
| benchmarks/ | Qrels, evaluasi, baseline |
| notebooks/ | Analisis eksperimen |
| tests/ | Pengujian |
| docs/ | Dokumentasi teknis |

## Snapshot Qdrant

Untuk menggunakan embedding yang sudah tersedia, jalankan `make up` dan `make load-graph`, lalu unduh snapshot dan checksum dari [GitHub Release](https://github.com/ilydien/runeterrag/releases/tag/vectors-7_11_0-e5large-v1).

```sh
gh release download vectors-7_11_0-e5large-v1 --pattern "*.snapshot" --pattern "*.sha256"
sha256sum -c runeterra-cards-7_11_0-e5large-v1.sha256
make restore-vector SNAPSHOT=runeterra-cards-7_11_0-e5large-v1.snapshot
make vector-verify
make verify
make web
```

Snapshot berisi collection cards, 2.512 vector dan payload; bukan model embedding atau graph. Gunakan versi Qdrant pada docker-compose.yml. Untuk membangun ulang collection secara sengaja, gunakan make load-vector-recreate.

## Data dan API

Data sumber berada di data/latest/ dan data/globals-en_us.json. Ekstraksi menghasilkan cards.jsonl, dims.jsonl, edges.jsonl, aliases.json dan laporan ekstraksi di data/processed/. Identitas kartu adalah cardCode (card_code pada payload vektor); nama tidak unik. Embedding memakai prefiks passage: untuk indexing dan query: untuk pencarian.

POST /query menerima query dan retrieval_mode (vector, graph, hybrid). Dokumentasi endpoint dan schema tersedia melalui OpenAPI di /docs pada API. Graph menyimpan relasi eksplisit, termasuk REFERENCES dan ASSOCIATED_WITH dengan role. Korpus tidak mencakup data deck, match, atau meta; beberapa kartu memiliki teks kosong atau placeholder.

## Pengujian

Siapkan Python environment dengan dependensi requirements.txt, requirements-vector.txt, requirements-notebooks.txt, dan requirements-ragas.txt sesuai kebutuhan. Jalankan `make test` untuk pengujian dan `make validate` untuk validasi artefak. Validasi manifest lokal membutuhkan corpus dengan checksum yang sesuai.

## Sumber data

[Riot Games Developer Portal: Legends of Runeterra](https://developer.riotgames.com/docs/lor). RuneTerraG merupakan proyek akademik independen.
