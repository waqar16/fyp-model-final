"""FAISS-backed vector store for L2-normalized face embeddings with JSON metadata."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from .schemas import IdentityRecord, MatchCandidate


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized copy of a 1D or 2D embedding array."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            raise ValueError("Cannot L2-normalize a zero vector.")
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Cannot L2-normalize a zero vector.")
    return arr / norms


class FaissFaceIndex:
    """Cosine-similarity face index using FAISS IndexFlatIP + persistent metadata."""

    INDEX_FILENAME = "faces.faiss"
    META_FILENAME = "metadata.json"

    def __init__(self, embedding_dim: int = 512, index_dir: Path | None = None) -> None:
        self.embedding_dim = embedding_dim
        self.index_dir = index_dir
        self._index = faiss.IndexFlatIP(embedding_dim)
        self._records: list[IdentityRecord] = []
        self._next_id = 1

        if self.index_dir is not None:
            self.load(self.index_dir)

    @property
    def size(self) -> int:
        return self._index.ntotal

    @property
    def records(self) -> list[IdentityRecord]:
        return list(self._records)

    def add(
        self,
        embedding: np.ndarray,
        name: str,
        source_image: str | None = None,
        det_score: float = 1.0,
    ) -> IdentityRecord:
        """Add a single face embedding and metadata record to the index."""
        vec = l2_normalize(embedding).reshape(1, -1)
        if vec.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, got {vec.shape[1]}."
            )

        record = IdentityRecord(
            id=self._next_id,
            name=name.strip(),
            source_image=source_image,
            det_score=float(det_score),
        )
        self._next_id += 1
        self._index.add(vec)
        self._records.append(record)
        return record

    def search(self, embedding: np.ndarray, top_k: int = 5) -> list[MatchCandidate]:
        """Search for the top-k closest embeddings by cosine similarity."""
        if self.size == 0 or top_k <= 0:
            return []

        vec = l2_normalize(embedding).reshape(1, -1)
        if vec.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dim {self.embedding_dim}, got {vec.shape[1]}."
            )

        k = min(top_k, self.size)
        scores, indices = self._index.search(vec, k)
        candidates: list[MatchCandidate] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            rec = self._records[int(idx)]
            candidates.append(
                MatchCandidate(
                    id=rec.id,
                    name=rec.name,
                    similarity=float(score),
                    source_image=rec.source_image,
                )
            )
        return candidates

    def delete_by_name(self, name: str) -> int:
        """Delete all records matching `name` (case-insensitive) and rebuild FAISS index."""
        target = name.strip().lower()
        keep_indices = [
            i for i, rec in enumerate(self._records) if rec.name.lower() != target
        ]
        removed = len(self._records) - len(keep_indices)
        if removed == 0:
            return 0

        self._rebuild_from_indices(keep_indices)
        return removed

    def delete_by_id(self, record_id: int) -> bool:
        """Delete a single record by its integer ID and rebuild FAISS index."""
        keep_indices = [i for i, rec in enumerate(self._records) if rec.id != record_id]
        if len(keep_indices) == len(self._records):
            return False
        self._rebuild_from_indices(keep_indices)
        return True

    def clear(self) -> None:
        """Remove all embeddings and metadata."""
        self._index = faiss.IndexFlatIP(self.embedding_dim)
        self._records = []
        self._next_id = 1

    def _rebuild_from_indices(self, keep_indices: list[int]) -> None:
        new_index = faiss.IndexFlatIP(self.embedding_dim)
        if keep_indices:
            vectors = np.vstack([self._index.reconstruct(i) for i in keep_indices]).astype(
                np.float32
            )
            new_index.add(vectors)
        self._index = new_index
        self._records = [self._records[i] for i in keep_indices]

    def save(self, directory: Path | None = None) -> Path:
        """Persist FAISS index and JSON metadata to disk."""
        target_dir = directory or self.index_dir
        if target_dir is None:
            raise ValueError("No index directory specified for saving.")
        target_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(target_dir / self.INDEX_FILENAME))
        payload = {
            "embedding_dim": self.embedding_dim,
            "next_id": self._next_id,
            "records": [rec.model_dump() for rec in self._records],
        }
        (target_dir / self.META_FILENAME).write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        return target_dir

    def load(self, directory: Path | None = None) -> bool:
        """Load persisted FAISS index and metadata if present. Returns True if loaded."""
        target_dir = directory or self.index_dir
        if target_dir is None:
            return False

        index_path = target_dir / self.INDEX_FILENAME
        meta_path = target_dir / self.META_FILENAME
        if not index_path.exists() or not meta_path.exists():
            return False

        self._index = faiss.read_index(str(index_path))
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        self.embedding_dim = int(payload.get("embedding_dim", self.embedding_dim))
        self._next_id = int(payload.get("next_id", 1))
        self._records = [IdentityRecord(**r) for r in payload.get("records", [])]
        return True
