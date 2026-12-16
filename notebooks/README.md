# Notebook eksperimen

Benchmark utama menggunakan v0.5.

| Notebook | Fungsi |
|---|---|
| [01_build_qrels_v2.ipynb](01_build_qrels_v2.ipynb) | Konstruksi qrels v0.5 |
| [02_retrieval_v2.ipynb](02_retrieval_v2.ipynb) | Evaluasi vector, graph, hybrid |
| [03_ragas_generation_v2.ipynb](03_ragas_generation_v2.ipynb) | Evaluasi generation dengan RAGAS v2 |

Output tersimpan dapat dibaca tanpa eksekusi ulang. Notebook retrieval dapat menganalisis [records final](../benchmarks/v05/artifacts/retrieval/) secara offline dengan RUN_RETRIEVAL = False; jalankan make extract untuk inspeksi detail kartu. Run baru memerlukan Neo4j, Qdrant, model embedding dan konfigurasi API. RAGAS dapat dibaca dari output notebook; eksekusi ulang membutuhkan artefak generation dan evaluasi di benchmarks/runs/v05/ragas_v2/ (tidak dilacak Git).

## Environment

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-vector.txt -r requirements-notebooks.txt -r requirements-ragas.txt
.venv/bin/python -m ipykernel install --user --name runeterrag --display-name RuneTerraG
```

Jalankan dari root repository. Aktifkan gate konstruksi qrels, RUN_RETRIEVAL, RUN_GENERATION atau RUN_RAGAS hanya untuk mengulang tahap terkait. Eksekusi dapat menggunakan API berbayar dan mengubah artefak lokal.

Notebook historis berada di archive/; bukan bagian dari workflow evaluasi v0.5. Helper analisis berada di lib.py dan retrieval_v2_helpers.py.
