"""Unit tests for FaissFaceIndex vector operations and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from face_rec.index import FaissFaceIndex, l2_normalize


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim).astype(np.float32))


def test_add_and_search_cosine_similarity() -> None:
    index = FaissFaceIndex(embedding_dim=512)
    v1 = _unit_vec(1)
    v2 = _unit_vec(2)

    rec1 = index.add(v1, name="waqar", source_image="waqar.jpg", det_score=0.98)
    rec2 = index.add(v2, name="obama", source_image="obama.jpg", det_score=0.95)

    assert index.size == 2
    assert rec1.id == 1
    assert rec2.id == 2

    # Slightly perturbed v1 should match waqar with high similarity
    noisy_v1 = l2_normalize(v1 + 0.05 * _unit_vec(99))
    results = index.search(noisy_v1, top_k=2)
    assert len(results) == 2
    assert results[0].name == "waqar"
    assert results[0].similarity > 0.99
    assert results[0].similarity > results[1].similarity


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    index = FaissFaceIndex(embedding_dim=512, index_dir=tmp_path)
    v1 = _unit_vec(10)
    index.add(v1, name="shahrukh", source_image="shahrukh.jpg", det_score=0.99)
    index.save()

    reloaded = FaissFaceIndex(embedding_dim=512, index_dir=tmp_path)
    assert reloaded.size == 1
    assert reloaded.records[0].name == "shahrukh"

    matches = reloaded.search(v1, top_k=1)
    assert matches[0].name == "shahrukh"
    assert matches[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_delete_by_name_and_id() -> None:
    index = FaissFaceIndex(embedding_dim=512)
    index.add(_unit_vec(1), name="waqar", source_image="waqar1.jpg")
    index.add(_unit_vec(2), name="waqar", source_image="waqar2.jpg")
    rec3 = index.add(_unit_vec(3), name="saim", source_image="saim.jpg")

    removed = index.delete_by_name("WAQAR")
    assert removed == 2
    assert index.size == 1
    assert index.records[0].name == "saim"

    assert index.delete_by_id(rec3.id) is True
    assert index.size == 0
    assert index.delete_by_id(999) is False


def test_zero_vector_raises() -> None:
    with pytest.raises(ValueError, match="zero vector"):
        l2_normalize(np.zeros(512, dtype=np.float32))
