# Notebook eksperimen

Notebook ini memuat ulang eksperimen dari artefak yang tersimpan, dengan tabel
dan grafik di tiap bagian. Notebook 01 dan 02 adalah pengecualian: keduanya
menjalankan pipeline dengan gate eksplisit, bukan sekadar membaca hasil.
Sistem tetap berjalan di Docker.

Urutan baca yang disarankan: **01 -> 02 -> 00 -> 03 -> 04**. Urutan ini
membawa pembaca dari definisi benchmark, ke pilihan retrieval, ke asal adapter,
ke eksperimen generation, lalu ke batas klaim.

```text
01_build_qrels.ipynb   konstruksi dan analisis benchmark v0.4
02_retrieval.ipynb     retrieval v0.4: vector, text-to-Cypher, hybrid RRF
00_finetune.ipynb      QLoRA, GPU, hanya saat melatih ulang
03_generation.ipynb    G0-G4 dan B1-B4
04_evaluation.ipynb    grounding, claim support, dan P1 context filtering
archive/               notebook lama: 02b provider gold/regex dan 02c chart agregat
lib.py                 loader, tema seaborn, kamus warna
```

Notebook di `archive/` disimpan untuk riwayat dan tidak dijalankan oleh
`make notebooks-run`.

Benchmark v0.3 adalah superset v0.2: 94 query lama ditambah 46 query baru.
Generation tetap memakai 94 query. Hasil v0.3 tersimpan di
`benchmarks/baselines/v0.3/` dan tidak lagi ditampilkan di notebook 02.

Benchmark v0.4 adalah benchmark baru: 120 query, 20 per kategori, dengan
qrels silver-standard. Workflow ada di `01_build_qrels.ipynb`, output
`benchmarks/queries_v0.4.jsonl`, dan gate LLM default `False`. Tidak ada mode
offline dan tidak ada dua konfigurasi pilot/full. Satu konfigurasi
`RUN_FULL_BUILD` menjalankan seluruh pipeline. LLM annotation memakai batch
70 kartu dan concurrency terbatas 16, dengan progress bar dan checkpoint per batch.

Notebook 02 khusus evaluasi retrieval v0.4: tiga mode (`vector`, `graph`
text-to-Cypher, `hybrid` RRF paralel) dan empat metrik (nDCG, MRR, precision,
recall). Gate `RUN_RETRIEVAL` default `False`. Hasil per query dan cache Cypher
ada di `benchmarks/runs/v04/`. Perbandingan provider `gold` dan `regex` untuk
v0.2 dipindah ke `archive/02b_retrieval_llm.ipynb` dan tidak dipakai lagi untuk
v0.4.

## Pasang

```bash
uv pip install --python .venv/bin/python -r requirements-notebooks.txt
.venv/bin/python -m ipykernel install --user --name runeterrag --display-name "RuneTerraG"
```

## Dua mode

Notebook memakai gate eksplisit: `RUN_TRAINING`, `RUN_GENERATION`, `RUN_FRESH`, `RUN_RETRIEVAL`, `RUN_CONTEXT_FILTER`, dan `RUN_RAGAS`. Semua default `False`.

| Mode | Arti |
|---|---|
| `cached` | baca `benchmarks/baselines/*`, request manifest, dan `baselines/generation/*`. Tanpa Docker, tanpa GPU, selesai dalam detik |
| `fresh` | hitung ulang dari sistem. Retrieval ke Neo4j dan Qdrant, generation di GPU |

`fresh` tidak pernah menimpa baseline. Generation korektif memakai gate
`RUN_GENERATION` dan menulis ke `benchmarks/rag/runs/gen-2x2-v1/`; retrieval
fresh memakai `RUN_FRESH` dan menulis ke `benchmarks/results/runs/`. Notebook
membaca manifest, bukan path default.

`00_finetune` punya saklar sendiri, `RUN_TRAINING`, yang default-nya `False`.
`04_evaluation` punya dua saklar tambahan, `RUN_CONTEXT_FILTER` dan
`RUN_RAGAS`, keduanya default `False`. Bagian P1-a dan koreksi metrik tetap
berjalan offline.

## Jalankan semua

```bash
for nb in 01_build_qrels 02_retrieval 00_finetune 03_generation 04_evaluation; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=runeterrag notebooks/$nb.ipynb
done
```

## Catatan

- Setiap bagian utama diikuti markdown **Insight** yang merangkum angka dan cara
  membacanya. Markdown itu boleh dikutip ke narasi Bab IV setelah dicek terhadap
  manifest dan tabel validasi.
- Notebook generation memakai kode evaluator yang sama dengan `benchmarks/rag/evaluate.py`,
  tetapi `labelP` resmi dan precision pada penyitir bersama adalah dua metrik
  berbeda. Jangan memakai perbandingan precision bersyarat lintas kohort; angka itu membandingkan kelompok query yang berbeda.
- Grafik memakai seaborn dengan palet `colorblind` dan kamus warna di `lib.py`.
  Sel notebook tidak memilih warna sendiri.
- RAGAS belum masuk `requirements-notebooks.txt` karena berat dan butuh judge
  LLM. Pasang terpisah saat B5 benar-benar dijalankan.
