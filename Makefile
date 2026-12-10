SHELL := /bin/bash
.RECIPEPREFIX = >

.PHONY: help up web web-assets down logs ps extract load-graph load-vector load-vector-recreate vector-verify snapshot-vector restore-vector benchmark-build benchmark-extended benchmark-build-v03 benchmark-v03 generate-v04 generate-v04-v2 generate-v05 generate-v05-v2 ragas-v04 ragas-v2 ragas-v05 ragas-report ragas-report-v2 ragas-report-v05 benchmark notebooks-install notebooks-run fetch-card-images manifest-build manifest-verify validate verify reset-graph test shell

help:
> @echo "RuneTerraG - perintah utama"
> @echo "  make up           # jalankan Neo4j + Qdrant"
> @echo "  make web          # generate asset lokal + build + jalankan UI di port 3000"
> @echo "  make web-assets   # generate thumbnail WebP + catalog JSON dari data lokal"
> @echo "  make extract      # ekstrak dataset latest -> data/processed"
> @echo "  make load-graph   # ekstrak (jika perlu) + load graph ke Neo4j"
> @echo "  make load-vector  # load vektor ke Qdrant (tugas Yuda)"
> @echo "  make load-vector-recreate # rebuild collection Qdrant"
> @echo "  make vector-verify # validasi collection Qdrant"
> @echo "  make snapshot-vector # buat snapshot Qdrant untuk handoff"
> @echo "  make restore-vector SNAPSHOT=... # restore snapshot Qdrant"
> @echo "  make benchmark-build # bangun ulang query benchmark dari Data Dragon"
> @echo "  make benchmark-extended # bangun query core + ekstensi v0.2"
> @echo "  make benchmark-build-v03 # bangun query v0.2 + 46 query baru"
> @echo "  make benchmark    # jalankan A1/A2/A4 retrieval benchmark"
> @echo "  make benchmark-v03 # jalankan retrieval pada benchmark v0.3"
> @echo "  make generate-v05 # generate jawaban v0.5 (ragas_v2) via hybrid + API"
> @echo "  make generate-v05-v2 # alias generation v2; OUTPUT=... QUERY_ID=SF19 untuk isolasi"
> @echo "  make ragas-v05    # evaluasi RAGAS v2 untuk v0.5"
> @echo "  make ragas-report-v05 # buat HTML RAGAS v2 v0.5"
> @echo "  make generate-v04 # generate legacy v0.4 (ragas_v2)"
> @echo "  make ragas-v04    # evaluasi RAGAS legacy v0.4"
> @echo "  make ragas-report # buat HTML legacy v0.4"
> @echo "  make notebooks-install # pasang pandas, matplotlib, seaborn, ipykernel"
> @echo "  make notebooks-run     # eksekusi semua notebook eksperimen"
> @echo "  make validate          # validasi manifest, loader, retrieval, dan dokumen"
> @echo "  make verify       # validasi isi graph"
> @echo "  make reset-graph  # hapus semua node/edge"
> @echo "  make down         # hentikan semua service"
> @echo "  make test         # jalankan pytest lokal"

up:
> docker compose up -d neo4j qdrant

web-assets:
> python3 web/scripts/prepare-assets.py

web: web-assets
> docker compose up -d --build api web

down:
> docker compose down

logs:
> docker compose logs -f --tail=100

ps:
> docker compose ps

extract:
> docker compose --profile ingest run --rm graph-ingest python -m src.graph.extract

load-graph:
> docker compose --profile ingest run --rm graph-ingest

load-vector:
> docker compose --profile ingest run --rm vector-ingest

load-vector-recreate:
> docker compose --profile ingest run --rm vector-ingest python -m src.vector.load --recreate

vector-verify:
> docker compose --profile ingest run --rm vector-ingest python -m src.vector.validate

snapshot-vector:
> ./scripts/create_qdrant_snapshot.sh

restore-vector:
> ./scripts/restore_qdrant_snapshot.sh $(SNAPSHOT)

benchmark-build:
> .venv/bin/python -m benchmarks.build_queries

benchmark-extended:
> .venv/bin/python -m benchmarks.build_queries --extended

benchmark-build-v03:
> .venv/bin/python -m benchmarks.build_queries_v03

benchmark-v03:
> docker compose run --rm -v "$(PWD):/app" -w /app api python -m benchmarks.run --queries benchmarks/queries_v0.3.jsonl --output benchmarks/results/v0.3.json --top-k 10

generate-v05:
> .venv/bin/python -m benchmarks.v04.generate_answers --queries benchmarks/queries_v0.5.jsonl --output benchmarks/runs/v05/ragas_v2/generation_hybrid.jsonl $(if $(QUERY_ID),--query-id $(QUERY_ID),)

generate-v05-v2:
> .venv/bin/python -m benchmarks.v04.generate_answers --queries benchmarks/queries_v0.5.jsonl --output $(if $(OUTPUT),$(OUTPUT),benchmarks/runs/v05/ragas_v2/generation_hybrid.jsonl) $(if $(QUERY_ID),--query-id $(QUERY_ID),)

ragas-v05:
> .venv/bin/python -m benchmarks.v04.ragas_eval_v2 $(if $(QUERY_ID),--query-id $(QUERY_ID),)

ragas-report-v05:
> .venv/bin/python -m benchmarks.v04.report_low_scores_v2

generate-v04:
> .venv/bin/python -m benchmarks.v04.generate_answers --queries benchmarks/queries_v0.4.jsonl --output benchmarks/runs/v04/ragas_v2/generation_hybrid.jsonl $(if $(QUERY_ID),--query-id $(QUERY_ID),)

generate-v04-v2:
> .venv/bin/python -m benchmarks.v04.generate_answers --queries benchmarks/queries_v0.4.jsonl --output $(if $(OUTPUT),$(OUTPUT),benchmarks/runs/v04/ragas_v2/generation_hybrid.jsonl) $(if $(QUERY_ID),--query-id $(QUERY_ID),)

ragas-v04:
> .venv/bin/python -m benchmarks.v04.ragas_eval

ragas-v2:
> .venv/bin/python -m benchmarks.v04.ragas_eval_v2 $(if $(QUERY_ID),--query-id $(QUERY_ID),)

ragas-report:
> .venv/bin/python -m benchmarks.v04.report_low_scores

ragas-report-v2:
> .venv/bin/python -m benchmarks.v04.report_low_scores_v2

fetch-card-images:
> python3 scripts/fetch_card_images.py --workers 8 --refresh-thumbnails
> python3 web/scripts/prepare-assets.py

notebooks-install:
> uv pip install --python .venv/bin/python -r requirements-notebooks.txt
> .venv/bin/python -m ipykernel install --user --name runeterrag --display-name "RuneTerraG"

notebooks-run:
> for nb in 01_build_qrels_v2 02_retrieval_v2 03_ragas_generation_v2; do \
>   jupyter nbconvert --to notebook --execute --inplace \
>     --ExecutePreprocessor.kernel_name=runeterrag notebooks/$$nb.ipynb; \
> done

benchmark:
> docker compose run --rm -v "$(PWD):/app" -w /app api python -m benchmarks.run --mode all --top-k 10

manifest-build:
> .venv/bin/python -m benchmarks.manifests.build

manifest-verify:
> .venv/bin/python -m benchmarks.manifest verify --manifest benchmarks/manifests/frozen-v0.2.json --strict
> .venv/bin/python -m benchmarks.manifest verify --manifest benchmarks/manifests/frozen-v0.3.json --strict

validate:
> .venv/bin/python -m benchmarks.validate --suite all

verify:
> docker compose --profile ingest run --rm graph-ingest python -m src.graph.validate

reset-graph:
> docker compose --profile ingest run --rm graph-ingest python -m src.graph.reset

test:
> pytest -q

shell:
> docker compose --profile ingest run --rm graph-ingest bash
