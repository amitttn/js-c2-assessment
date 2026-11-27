"""FAISS vector index wrapper using inner product on L2-normalized vectors.

Architectural boundary: vector math and persistence only. Chunk authorization
joins happen in SQLite before text is loaded in retrieval (Phase 4).
"""

from __future__ import annotations

import os
from pathlib import Path

import faiss
import numpy as np

FAISS_INDEX_FILENAME = "chunks.index"


def _as_float32(vectors: np.ndarray) -> np.ndarray:
    """Ensure a contiguous ``float32`` 2-D matrix.

    Args:
        vectors: Input matrix of shape ``(n, dim)``.

    Returns:
        Contiguous ``float32`` array.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D vectors, got shape {arr.shape}")
    return np.ascontiguousarray(arr)


class FaissVectorStore:
    """Thin wrapper around ``faiss.IndexFlatIP`` for cosine similarity search.

    Args:
        dimension: Embedding vector size. Must match the embedding model output.
    """

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)

    @property
    def ntotal(self) -> int:
        """Number of vectors in the index."""
        return int(self._index.ntotal)

    def build(self, vectors: np.ndarray) -> None:
        """Replace the index contents with L2-normalized vectors.

        Args:
            vectors: Matrix of shape ``(n, dimension)``. May be empty.
        """
        matrix = _as_float32(vectors)
        if matrix.size == 0:
            self._index.reset()
            return
        if matrix.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dim {matrix.shape[1]} does not match index dimension {self.dimension}"
            )
        faiss.normalize_L2(matrix)
        self._index.reset()
        self._index.add(matrix)

    def search(self, query_vector: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return top-``k`` cosine similarities and vector positions.

        Args:
            query_vector: Shape ``(dimension,)`` or ``(1, dimension)``.
            k: Maximum number of neighbors.

        Returns:
            Tuple ``(scores, indices)`` each of shape ``(1, min(k, ntotal))``.
        """
        if self._index.ntotal == 0:
            return np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.int64)
        query = _as_float32(np.atleast_2d(query_vector))
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Query dim {query.shape[1]} does not match index dimension {self.dimension}"
            )
        faiss.normalize_L2(query)
        effective_k = min(max(k, 1), self._index.ntotal)
        scores, indices = self._index.search(query, effective_k)
        return scores, indices

    def save(self, directory: Path) -> Path:
        """Persist the index to ``<directory>/chunks.index``.

        Args:
            directory: Target folder (created if needed).

        Returns:
            Path to the written index file.
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / FAISS_INDEX_FILENAME
        # WHY: write to a temp file, then rename. A crash mid-write never leaves a torn index.
        tmp_path = directory / f"{FAISS_INDEX_FILENAME}.tmp"
        faiss.write_index(self._index, str(tmp_path))
        os.replace(tmp_path, path)
        return path

    @classmethod
    def load(cls, directory: Path, dimension: int) -> FaissVectorStore:
        """Load an index from disk.

        Args:
            directory: Folder containing ``chunks.index``.
            dimension: Expected vector size (validated against the file).

        Returns:
            A store instance ready for ``search``.

        Raises:
            FileNotFoundError: If the index file is missing.
            ValueError: If the on-disk dimension does not match ``dimension``.
        """
        path = directory / FAISS_INDEX_FILENAME
        if not path.is_file():
            raise FileNotFoundError(f"FAISS index not found at {path}")
        index = faiss.read_index(str(path))
        if index.d != dimension:
            raise ValueError(f"Index dimension {index.d} != expected {dimension}")
        store = cls(dimension)
        store._index = index
        return store