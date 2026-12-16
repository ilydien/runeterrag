# Benchmark RuneTerraG

## Benchmark utama: v0.5

Dataset [queries_v0.5.jsonl](queries_v0.5.jsonl) terdiri dari 120 query, 84 development dan 36 evaluation. Setiap kategori memiliki 20 query.

| Kategori | Label positif | Pelabelan |
|---|---:|---|
| Entity lookup | 23 | Deterministik |
| Structured filter | 270 | Deterministik |
| Relational | 27 | Deterministik |
| Multi-hop | 42 | Deterministik |
| Semantic | 1.244 | Anotasi LLM seluruh korpus |
| Mixed | 380 | Irisan label semantic dengan hard constraint |
| Total | 1.986 | |

Label merupakan silver-standard, bukan ground truth yang telah diverifikasi manusia secara sistematis. Query semantic dan mixed dipasangkan melalui pair_id.

## Retrieval

[Notebook retrieval](../notebooks/02_retrieval_v2.ipynb) membandingkan vector tanpa filter, graph berbasis text-to-Cypher, dan hybrid RRF. Pool kandidat 30 per retriever, top-k 10, konstanta RRF 60, strict Cypher aktif. Qrels tidak digunakan sebagai input retriever.

| Mode | nDCG@10 | MRR@10 | P@10 | R@10 |
|---|---:|---:|---:|---:|
| Vector | 0,560 | 0,619 | 0,226 | 0,552 |
| Graph | 0,680 | 0,698 | 0,256 | 0,610 |
| Hybrid | 0,748 | 0,790 | 0,287 | 0,676 |

Precision@10 menggunakan pembagi tetap 10. Recall@10 dibatasi jumlah kartu relevan. Latency mencakup retrieval, termasuk text-to-Cypher, tetapi tidak mencakup generation jawaban akhir.

## Generation dan RAGAS

[Notebook RAGAS](../notebooks/03_ragas_generation_v2.ipynb) menyimpan output evaluasi hybrid v0.5. Evaluator memakai exact generation context, judge gpt-6-luna, embedding multilingual-e5-large, hardened prompts dan output validation.

| Skenario | n | Faithfulness | Answer relevancy |
|---|---:|---:|---:|
| Include abstain | 120 | 0,853 | 0,866 |
| Exclude abstain | 112 | 0,879 | 0,921 |

## Reproduksi

Siapkan Neo4j, Qdrant, model embedding, dependensi Python dan konfigurasi API sesuai [panduan notebook](../notebooks/README.md). Dataset final sudah tersedia; konstruksi ulang qrels tidak diperlukan untuk evaluasi.

- Konstruksi qrels: notebooks/01_build_qrels_v2.ipynb.
- Retrieval: notebooks/02_retrieval_v2.ipynb, aktifkan RUN_RETRIEVAL hanya untuk run baru.
- Generation dan RAGAS: gunakan notebook atau perintah berikut (menggunakan API dan menulis hasil lokal).

```sh
make generate-v05
make ragas-v05
make ragas-report-v05
```

Hasil retrieval final (records, manifest, summary) tersedia di [v05/artifacts/retrieval/](v05/artifacts/retrieval/). Notebook membaca hasil tersebut jika execution gate nonaktif dan tidak ada run lokal. Run baru ditulis ke runs/v05/retrieval/ dan generation ke runs/v05/ragas_v2/; direktori runs/ tidak dilacak Git. Output RAGAS tersimpan pada notebook, sedangkan artefak mentah RAGAS tidak tersedia di Git. Modul runner RAGAS berada di v04/ tetapi target Makefile di atas memakai dataset v0.5.

## Eksperimen historis

Dataset v0.1 hingga v0.4, runner lama, dan baseline dipertahankan untuk reproduksi historis. Hasil lintas versi tidak langsung sebanding karena komposisi dan label benchmark berubah. Artefak beku berada di baselines/v0.1/, baselines/v0.2/ dan baselines/v0.3/. Baseline v0.1 memuat 47 query; v0.2 memuat 47 core dan 94 extended dengan mode intent_aware historis; v0.3 memuat hasil superset 140 query. Konfigurasi dan hasil mentah dipertahankan. Tooling generation historis berada di rag/.

## Integritas artefak

Manifest frozen-v0.2.json dan frozen-v0.3.json di manifests/ mengikat baseline ke checksum. Jalankan make manifest-verify untuk memeriksa baseline. Manifest local-corpus-and-adapter.json mencatat corpus hasil ekstraksi lokal; jangan memperbarui checksum tanpa memeriksa provenance data. Manifest run retrieval dan RAGAS berada di direktori run masing-masing.

## Batasan

- Label semantic berasal dari anotasi LLM dan belum diverifikasi manusia secara sistematis.
- Graph menangkap relasi eksplisit, bukan seluruh makna mekanik kartu.
- RAGAS mengukur kesesuaian konteks dan relevansi, bukan akurasi faktual independen atau validitas semua sitasi.
- Semua query v0.5 berstatus answerable; abstain merupakan status keluaran sistem.
