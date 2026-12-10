"""Konfigurasi terpusat untuk RuneTerraG.

Semua path dan kredensial dibaca dari environment variable agar aman
dipakai baik saat run lokal maupun di dalam Docker Compose.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# .env hanya ada saat run lokal; di Docker env sudah di-inject oleh Compose.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _path_from_env(name: str, default: Path) -> Path:
    value = os.getenv(name)
    if not value:
        return default.resolve()
    return Path(value).expanduser().resolve()


DATA_DIR = _path_from_env("DATA_DIR", PROJECT_ROOT / "data")
LATEST_DIR = DATA_DIR / "latest"
GLOBALS_FILE = DATA_DIR / "globals-en_us.json"
PROCESSED_DIR = _path_from_env("PROCESSED_DIR", DATA_DIR / "processed")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "runeterra123")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "500"))
DEFAULT_PATCH = os.getenv("DATA_PATCH", "7_11_0")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "cards")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-large"
)
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))

# Satu konfigurasi universal untuk jawaban /query dan text-to-Cypher.
API_LLM_API_KEY = os.getenv("API_LLM_API_KEY", "")
API_LLM_BASE_URL = os.getenv(
    "API_LLM_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
)
API_LLM_MODEL = os.getenv("API_LLM_MODEL", "deepseek-v4.1-flash")
API_LLM_TIMEOUT = int(os.getenv("API_LLM_TIMEOUT", "60"))
API_LLM_MAX_RETRIES = int(os.getenv("API_LLM_MAX_RETRIES", "2"))
API_LLM_TEMPERATURE = float(os.getenv("API_LLM_TEMPERATURE", "0"))
API_LLM_MAX_TOKENS = int(os.getenv("API_LLM_MAX_TOKENS", "1600"))
API_LLM_CACHE_PATH = os.getenv("API_LLM_CACHE_PATH", "").strip()
# OpenCode Go memakai header ini untuk routing/prompt caching.
API_LLM_SESSION_ID = os.getenv(
    "API_LLM_SESSION_ID", f"runeterrag-{uuid.uuid4().hex}"
).strip()

# Provider graph: regex atau llm.
CYPHER_PROVIDER = os.getenv("CYPHER_PROVIDER", "regex").strip().lower()

# RAGAS judge memakai API; embedding memakai model lokal yang sama dengan Qdrant.
JUDGE_LLM_API_KEY = os.getenv("JUDGE_LLM_API_KEY") or API_LLM_API_KEY
JUDGE_LLM_BASE_URL = os.getenv("JUDGE_LLM_BASE_URL") or API_LLM_BASE_URL
JUDGE_LLM_MODEL = os.getenv("JUDGE_LLM_MODEL", "gpt-6-luna")
JUDGE_LLM_TIMEOUT = int(os.getenv("JUDGE_LLM_TIMEOUT", "180"))
JUDGE_LLM_SESSION_ID = os.getenv(
    "JUDGE_LLM_SESSION_ID", f"runeterrag-judge-{uuid.uuid4().hex}"
).strip()
# Jangan biarkan RAGAS diam-diam turun ke CPU: benchmark ini memakai GPU.
RAGAS_EMBEDDING_MODEL = EMBEDDING_MODEL
RAGAS_EMBEDDING_DEVICE = os.getenv(
    "RAGAS_EMBEDDING_DEVICE", "cuda"
).strip() or "cuda"
RAGAS_EMBEDDING_BATCH_SIZE = int(
    os.getenv("RAGAS_EMBEDDING_BATCH_SIZE", "32")
)

# Alias lama untuk kompatibilitas modul yang belum dimigrasikan.
LLM_API_KEY = API_LLM_API_KEY
LLM_MODEL = API_LLM_MODEL
LLM_BASE_URL = API_LLM_BASE_URL
LLM_TIMEOUT = API_LLM_TIMEOUT
CYPHER_LLM_API_KEY = API_LLM_API_KEY
CYPHER_LLM_BASE_URL = API_LLM_BASE_URL
CYPHER_LLM_MODEL = API_LLM_MODEL
CYPHER_LLM_TIMEOUT = API_LLM_TIMEOUT
CYPHER_LLM_MAX_RETRIES = API_LLM_MAX_RETRIES
CYPHER_LLM_TEMPERATURE = API_LLM_TEMPERATURE
CYPHER_LLM_MAX_TOKENS = API_LLM_MAX_TOKENS
CYPHER_LLM_CACHE_PATH = API_LLM_CACHE_PATH
CYPHER_LLM_SESSION_ID = API_LLM_SESSION_ID
