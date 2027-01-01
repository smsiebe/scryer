"""embeddings.py - Matryoshka reduction and lazy-loaded FastEmbed embedding provider."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from scryer.protocols import EmbeddingProviderProtocol


def matryoshka_reduce(vec: np.ndarray, target_dim: int) -> np.ndarray:
    """Apply LayerNorm -> slice to target_dim -> L2 normalize."""
    if len(vec) < target_dim:
        raise ValueError(f"Embedding vector dim {len(vec)} is smaller than target_dim {target_dim}.")
    mean = np.mean(vec)
    var = np.var(vec)
    normed = (vec - mean) / np.sqrt(var + 1e-12)
    sliced = normed[:target_dim]
    l2 = np.linalg.norm(sliced)
    if l2 > 0:
        sliced = sliced / l2
    return sliced.astype(np.float32)


class FastEmbedProvider(EmbeddingProviderProtocol):
    """Lazy-loaded local ONNX embedding provider backed by FastEmbed."""

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5",
        target_dim: int = 768,
        cache_dir: Optional[str | Path] = None,
        local_files_only: bool = True,
        doc_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
    ) -> None:
        self.model_name = model_name
        self._dim = target_dim
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.local_files_only = local_files_only
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix
        self._model = None

    @property
    def dimension(self) -> int:
        return self._dim

    def _get_model(self):
        if self._model is not None:
            return self._model
        from fastembed import TextEmbedding

        kwargs = {"model_name": self.model_name}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            kwargs["cache_dir"] = str(self.cache_dir)
        try:
            self._model = TextEmbedding(**kwargs, local_files_only=self.local_files_only)
        except Exception:
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        model = self._get_model()
        prefixed = [f"{self.doc_prefix}{t}" for t in texts]
        raw_vectors = list(model.embed(prefixed))
        return [
            matryoshka_reduce(np.asarray(v, dtype=np.float32), self._dim).tolist()
            for v in raw_vectors
        ]

    def embed_query(self, text: str) -> List[float]:
        model = self._get_model()
        raw = list(model.embed([f"{self.query_prefix}{text}"]))[0]
        return matryoshka_reduce(np.asarray(raw, dtype=np.float32), self._dim).tolist()
