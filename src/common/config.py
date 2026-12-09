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

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "45"))

# Text-to-Cypher untuk Graph/Hybrid. Default regex menjaga perilaku lama.
CYPHER_PROVIDER = os.getenv("CYPHER_PROVIDER", "regex").strip().lower()
CYPHER_LLM_API_KEY = os.getenv("CYPHER_LLM_API_KEY", "")
CYPHER_LLM_BASE_URL = os.getenv(
    "CYPHER_LLM_BASE_URL", "https://opencode.ai/inference/go/openai/v1"
)
CYPHER_LLM_MODEL = os.getenv("CYPHER_LLM_MODEL", "deepseek-v4.1-flash")
CYPHER_LLM_TIMEOUT = int(os.getenv("CYPHER_LLM_TIMEOUT", "60"))
CYPHER_LLM_MAX_RETRIES = int(os.getenv("CYPHER_LLM_MAX_RETRIES", "2"))
CYPHER_LLM_TEMPERATURE = float(os.getenv("CYPHER_LLM_TEMPERATURE", "0"))
CYPHER_LLM_MAX_TOKENS = int(os.getenv("CYPHER_LLM_MAX_TOKENS", "1200"))
CYPHER_LLM_CACHE_PATH = os.getenv("CYPHER_LLM_CACHE_PATH", "").strip()
# OpenCode Go memakai header ini untuk routing/prompt caching.
CYPHER_LLM_SESSION_ID = os.getenv(
    "CYPHER_LLM_SESSION_ID", f"runeterrag-{uuid.uuid4().hex}"
).strip()
