# Retrieval dan Generation RuneTerraG

Folder `benchmarks/rag/` sekarang hanya menyimpan tooling retrieval,
text-to-Cypher, dan generation runtime. Eksperimen generation G1–G4 sudah
dihapus.

## Retrieval

Benchmark retrieval memakai query silver-standard di:

```text
benchmarks/queries.jsonl          core 47
benchmarks/queries_v0.2.jsonl     94
benchmarks/queries_v0.3.jsonl     140
```

Mode yang diukur:

```text
vector
graph
hybrid
hybrid_expand
hybrid_weighted
semantic_first
intent_aware (legacy)
```

Text-to-Cypher dapat diuji dengan:

```bash
python -m benchmarks.run \
  --queries benchmarks/queries_v0.2.jsonl \
  --mode all --top-k 10 \
  --graph-provider llm \
  --cypher-cache benchmarks/results/cypher_cache.jsonl \
  --output benchmarks/results/v0.2_llm.json
```

Provider graph:

```text
gold   query.filters dari benchmark
regex  parse_query_filters
llm    text-to-Cypher
```

## Generation runtime

Generation jawaban tidak lagi memakai grid G1–G4. `POST /query` memakai satu
API LLM (`API_LLM_*`) untuk operasi definition, card, filter, relation, dan
semantic. Refusal tetap deterministik (`Bukti tidak cukup.`).

Konfigurasi:

```dotenv
API_LLM_API_KEY=...
API_LLM_BASE_URL=https://opencode.ai/inference/go/openai/v1
API_LLM_MODEL=deepseek-v4.1-flash
API_LLM_TIMEOUT=60
API_LLM_MAX_TOKENS=1600
```

Jika API gagal, sitasi tidak valid, atau respons kosong, API kembali ke jawaban
deterministik.

## Perintah

```bash
make benchmark
make benchmark-v03
make validate
```

Artefak beku retrieval ada di `benchmarks/baselines/v0.2/` dan
`benchmarks/baselines/v0.3/`. Jangan menimpa baseline tersebut.
