"""Embedding lokal untuk RAGAS, identik dengan embedding query Qdrant.

Qdrant memakai ``intfloat/multilingual-e5-large`` dengan prefix ``query:``
untuk query dan ``passage:`` untuk dokumen. Answer Relevancy RAGAS
membandingkan pertanyaan asli dengan pertanyaan turunan; keduanya adalah
pertanyaan, jadi keduanya memakai prefix ``query:`` dan normalisasi L2.
"""

from __future__ import annotations

from typing import Any

from langchain_core.embeddings import Embeddings

from src.common import config
from src.vector.load import get_model

QUERY_PREFIX = "query: "


class E5QueryEmbeddings(Embeddings):
    """Wrapper SentenceTransformer yang mengikuti encoding query Qdrant."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = device or config.RAGAS_EMBEDDING_DEVICE
        self.batch_size = max(1, int(batch_size))
        self._model: Any | None = None

    @property
    def sentence_model(self) -> Any:
        if self._model is None:
            self._model = get_model(self.model_name, self.device)
        return self._model

    @property
    def model(self) -> str:
        # RAGAS analytics membaca atribut ``model`` dan mengharapkan string.
        return self.model_name

    @property
    def resolved_device(self) -> str:
        return str(getattr(self.sentence_model, "device", self.device))

    @property
    def embedding_dimension(self) -> int | None:
        for name in (
            "get_embedding_dimension",
            "get_sentence_embedding_dimension",
        ):
            dimension = getattr(self.sentence_model, name, None)
            if callable(dimension):
                return int(dimension())
        return None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.sentence_model.encode(
            [f"{QUERY_PREFIX}{text}" for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return [list(vector) for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Teks dari Answer Relevancy adalah pertanyaan turunan, bukan passage.
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]
