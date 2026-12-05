"""Exact cosine retrieval with FAISS and paired-caption recall metrics."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import faiss
import numpy as np
from numpy.typing import ArrayLike, NDArray

_INDEX_FILE = "index.npz"


def _embedding_matrix(vectors: ArrayLike) -> NDArray[np.float32]:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("Embeddings must be a nonempty matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("Embeddings must be finite")
    return np.ascontiguousarray(matrix)


def _vector_norms(matrix: NDArray[np.float32]) -> NDArray[np.float64]:
    return np.linalg.norm(matrix.astype(np.float64), axis=1)


def _unit_vectors(vectors: ArrayLike) -> NDArray[np.float32]:
    matrix = _embedding_matrix(vectors)
    norms = _vector_norms(matrix)
    if (norms == 0).any():
        raise ValueError("Every embedding must be nonzero")
    return np.ascontiguousarray(matrix / norms[:, None], dtype=np.float32)


@dataclass(frozen=True)
class SearchIndex:
    _index: faiss.IndexFlatIP
    _image_ids: NDArray[np.int64]
    model_id: str | None

    @classmethod
    def build(
        cls, image_ids: ArrayLike, vectors: ArrayLike, *, model_id: str | None = None
    ) -> "SearchIndex":
        return cls._from_unit_vectors(image_ids, _unit_vectors(vectors), model_id)

    @classmethod
    def _from_unit_vectors(
        cls, image_ids: ArrayLike, matrix: NDArray[np.float32], model_id: str | None
    ) -> "SearchIndex":
        ids = np.asarray(image_ids)
        if ids.shape != (len(matrix),):
            raise ValueError("Supply one image ID per embedding")
        if ids.dtype.kind not in "iu" or (ids > np.iinfo(np.int64).max).any():
            raise ValueError("Image IDs must be signed 64-bit integer values")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Image IDs must be distinct")
        if model_id is not None and (
            not isinstance(model_id, str) or not model_id.strip()
        ):
            raise ValueError("model_id must be a nonempty string")

        image_ids = ids.astype(np.int64, copy=True)
        image_ids.flags.writeable = False
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return cls(index, image_ids, model_id)

    @property
    def image_ids(self) -> NDArray[np.int64]:
        return self._image_ids.view()

    def search(
        self, vectors: ArrayLike, top_k: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        matrix = _unit_vectors(vectors)
        if matrix.shape[1] != self._index.d:
            raise ValueError("Query embedding dimension differs from the search index")
        # The small exact index fits on one thread, including alongside PyTorch on macOS.
        faiss.omp_set_num_threads(1)
        scores, rows = self._index.search(matrix, min(top_k, len(self._image_ids)))
        return self._image_ids[rows], np.clip(scores, -1.0, 1.0)

    @cached_property
    def _rows_by_id(self):
        return {int(image_id): row for row, image_id in enumerate(self._image_ids)}

    def score_images(self, vectors: ArrayLike, image_ids) -> NDArray[np.float32]:
        """Compute query cosine for a shortlist in the supplied image-ID order."""
        matrix = _unit_vectors(vectors)
        if matrix.shape != (1, self._index.d):
            raise ValueError("Supply one query with the index embedding dimension")
        try:
            rows = np.fromiter((self._rows_by_id[i] for i in image_ids), dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Unknown image ID: {error.args[0]}") from error
        if not rows.size:
            return np.empty(0, dtype=np.float32)
        embeddings = self._index.reconstruct_batch(rows)
        return np.clip(embeddings @ matrix[0], -1.0, 1.0)

    def save(self, index_dir: Path) -> None:
        """Persist the vectors, row mapping, and model identity together."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=index_dir) as temporary_dir:
            temporary = Path(temporary_dir) / _INDEX_FILE
            np.savez(
                temporary,
                image_ids=self._image_ids,
                vectors=self._index.reconstruct_n(),
                model_id=np.asarray(self.model_id or ""),
            )
            temporary.replace(index_dir / _INDEX_FILE)

    @classmethod
    def load(cls, index_dir: Path) -> "SearchIndex":
        path = Path(index_dir) / _INDEX_FILE
        try:
            with np.load(path, allow_pickle=False) as data:
                model_id = data["model_id"].item()
                matrix = _embedding_matrix(data["vectors"])
                if not np.allclose(_vector_norms(matrix), 1, rtol=0, atol=1e-6):
                    raise ValueError("Saved embeddings must be unit vectors")
                return cls._from_unit_vectors(
                    data["image_ids"], matrix, None if model_id == "" else model_id
                )
        except (BadZipFile, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid search index at {path}: {exc}") from exc


def recall_at_k(
    ranked_ids: ArrayLike, expected_ids: ArrayLike, ks: tuple[int, ...] = (1, 5, 10)
) -> dict[str, float]:
    """Measure retrieval of the one paired image for each caption query."""
    ranked = np.asarray(ranked_ids)
    expected = np.asarray(expected_ids)
    if ranked.ndim != 2 or not all(ranked.shape) or expected.shape != (len(ranked),):
        raise ValueError("Supply ranked results and one expected image per query")
    if any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("Recall cutoffs must be positive integers")
    matches = ranked == expected[:, None]
    return {f"recall@{k}": float(matches[:, :k].any(axis=1).mean()) for k in ks}
