SHELL := /bin/bash
.RECIPEPREFIX = >

LLM_BASE_URL ?= http://localhost:11434/v1
LLM_MODEL ?= qwen2.5:3b-instruct

.PHONY: help up web web-assets down logs ps extract load-graph load-vector load-vector-recreate vector-verify snapshot-vector restore-vector benchmark-build benchmark-extended benchmark-build-v03 benchmark-v03 benchmark notebooks-install notebooks-run fetch-card-images manifest-build manifest-verify conditions-build conditions-verify conditions-finalize validate rag-export rag-generate rag-evaluate rag-train-data rag-train rag-b2-control rag-b3 verify reset-graph test shell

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
> @echo "  make notebooks-install # pasang pandas, matplotlib, seaborn, ipykernel"
> @echo "  make notebooks-run     # eksekusi semua notebook eksperimen"
> @echo "  make validate          # validasi manifest, kondisi, kohort, dan klaim"
> @echo "  make rag-train-data # bangun dataset QLoRA (bebas kebocoran benchmark)"
> @echo "  make rag-train    # QLoRA Qwen2.5-3B-Instruct"
> @echo "  make rag-b2-control # B2 ulang di stack transformers 4-bit"
> @echo "  make rag-b3       # B3 dengan adapter, stack yang sama dengan B2 control"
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

fetch-card-images:
> python3 scripts/fetch_card_images.py --workers 8 --refresh-thumbnails
> python3 web/scripts/prepare-assets.py

notebooks-install:
> uv pip install --python .venv/bin/python -r requirements-notebooks.txt
> .venv/bin/python -m ipykernel install --user --name runeterrag --display-name "RuneTerraG"

notebooks-run:
> for nb in 01_build_qrels 02_retrieval 00_finetune 03_generation 04_evaluation; do \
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
> .venv/bin/python -m benchmarks.manifest verify --manifest benchmarks/manifests/generation-frozen.json --strict

conditions-build:
> .venv/bin/python -m benchmarks.rag.conditions --build --run-dir benchmarks/rag/runs/gen-2x2-v1

conditions-verify:
> .venv/bin/python -m benchmarks.rag.conditions --dry-run --run-dir benchmarks/rag/runs/gen-2x2-v1

conditions-finalize:
> .venv/bin/python -m benchmarks.rag.conditions --finalize --run-dir benchmarks/rag/runs/gen-2x2-v1

validate:
> .venv/bin/python -m benchmarks.validate --suite all

rag-export:
> .venv/bin/python -m benchmarks.rag.export_requests --results benchmarks/baselines/v0.2/results_extended.json --queries benchmarks/queries_v0.2.jsonl --mode intent_aware --output benchmarks/rag/requests_v0.2.jsonl

rag-generate:
> .venv/bin/python -m benchmarks.rag.generate --requests benchmarks/rag/requests_v0.2.jsonl --output benchmarks/rag/answers.jsonl --base-url $(LLM_BASE_URL) --model $(LLM_MODEL) --resume

rag-evaluate:
> .venv/bin/python -m benchmarks.rag.evaluate --answers benchmarks/rag/answers.jsonl --requests benchmarks/rag/requests_v0.2.jsonl --output benchmarks/rag/eval_answers.json

rag-train-data:
> .venv/bin/python -m benchmarks.rag.build_training_data --output benchmarks/rag/train.jsonl

rag-train:
> .venv-train/bin/python -m benchmarks.rag.train_qlora --train benchmarks/rag/train.jsonl --output-dir benchmarks/rag/runs/train-qlora-v1/adapter --epochs 1 --max-seq-len 896

rag-b2-control:
> .venv-train/bin/python -m benchmarks.rag.generate_peft --output benchmarks/rag/answers_b2c.jsonl

rag-b3:
> .venv-train/bin/python -m benchmarks.rag.generate_peft --adapter benchmarks/rag/adapter --output benchmarks/rag/answers_b3.jsonl

verify:
> docker compose --profile ingest run --rm graph-ingest python -m src.graph.validate

reset-graph:
> docker compose --profile ingest run --rm graph-ingest python -m src.graph.reset

test:
> pytest -q

shell:
> docker compose --profile ingest run --rm graph-ingest bash
