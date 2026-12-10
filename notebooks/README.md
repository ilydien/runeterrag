# Notebook eksperimen

Notebook 01 dan 02 menjalankan pipeline v0.4 dengan gate eksplisit. Notebook
lain adalah arsip atau analisis offline.

Urutan baca:

```text
01_build_qrels.ipynb   konstruksi dan analisis benchmark v0.4
02_retrieval.ipynb     retrieval v0.4: vector, text-to-Cypher, hybrid RRF
03_ragas_generation.ipynb   faithfulness + answer relevancy
archive/02b_retrieval_llm.ipynb   perbandingan provider gold/regex/text-to-Cypher
archive/02c_chart_agregat.ipynb   chart agregat metode × metrik
lib.py                 loader, tema seaborn, kamus warna
```

Notebook di `archive/` disimpan untuk riwayat dan tidak dijalankan oleh
`make notebooks-run`.

## Benchmark v0.4

v0.4 adalah benchmark baru: 120 query, 20 per kategori, dengan qrels
silver-standard. Workflow ada di `01_build_qrels.ipynb`, output
`benchmarks/queries_v0.4.jsonl`, dan gate LLM default `False`. Satu
konfigurasi `RUN_FULL_BUILD` menjalankan seluruh pipeline. LLM annotation
memakai batch 70 kartu dan concurrency terbatas 16, dengan progress bar dan
checkpoint per batch.

Notebook 02 khusus evaluasi retrieval v0.4: tiga mode (`vector`, `graph`
text-to-Cypher, `hybrid` RRF paralel) dan empat metrik (nDCG, MRR, precision,
recall). Gate `RUN_RETRIEVAL` default `False`. Hasil per query dan cache Cypher
ada di `benchmarks/runs/v04/`.

## Generation

Eksperimen generation G1–G4 sudah dihapus. Generation runtime memakai satu API
LLM (`API_LLM_*`) melalui `POST /query`; refusal tetap deterministik.
Evaluasi RAGAS ada di `03_ragas_generation.ipynb`: `faithfulness` dan
`answer_relevancy`, dengan judge API `gpt-6-luna` dan embedding lokal
`intfloat/multilingual-e5-large` di GPU (sama dengan Qdrant).

## Pasang

```bash
uv pip install --python .venv/bin/python -r requirements-notebooks.txt
.venv/bin/python -m ipykernel install --user --name runeterrag --display-name "RuneTerraG"
```

## Jalankan

```bash
for nb in 01_build_qrels 02_retrieval 03_ragas_generation; do
  jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=runeterrag notebooks/$nb.ipynb
done
```

## Catatan

- Grafik memakai seaborn dengan palet `colorblind` dan kamus warna di `lib.py`.
- Jangan menimpa `benchmarks/baselines/`.
- `archive/` tidak dijalankan otomatis.
