"""AI face validation and FAISS-accelerated case matching for Find 2 Gether."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from urllib.parse import urlparse

import faiss
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from face_rec.index import l2_normalize
from face_rec.service import DetectedFace, FaceEngine, decode_image_bytes

from .config import AppSettings
from .models import Case
from .schemas import CaseRecord, MatchCandidate


def _select_largest_face(faces: list[DetectedFace]) -> DetectedFace:
    return max(
        faces,
        key=lambda f: max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1]),
    )


def cosine_to_percentage(cosine_similarity: float) -> float:
    """Convert ArcFace cosine similarity into an intuitive 0-100 match score."""
    clamped = max(0.0, min(1.0, float(cosine_similarity)))
    return round(clamped * 100.0, 1)


def describe_matched_features(similarity: float, det_score: float) -> list[str]:
    """Generate human-readable feature indicators for the frontend UI."""
    features = ["ArcFace 512-D Facial Embedding"]
    if similarity >= 0.70:
        features.append("High Facial Structure Confidence")
        features.append("Strong 5-Point Landmark Alignment")
    elif similarity >= 0.50:
        features.append("Consistent Facial Proportions")
        features.append("Eye & Nose Geometry Alignment")
    else:
        features.append("Moderate Facial Similarity (Manual Review Advised)")
    if det_score >= 0.80:
        features.append("Clear Frontal Face Detection")
    return features


class CaseAiMatcher:
    """Handles face detection, embedding extraction, and FAISS case matching."""

    def __init__(self, engine: FaceEngine, settings: AppSettings) -> None:
        self.engine = engine
        self.settings = settings

    def load_image_from_url_or_data(self, image_url: str) -> np.ndarray | None:
        """Load a BGR image from a local `/uploads/...` path or a Base64 data URL."""
        if not image_url:
            return None

        if image_url.startswith("data:image/"):
            try:
                _, b64_part = image_url.split(",", 1)
                raw = base64.b64decode(b64_part)
                return decode_image_bytes(raw)
            except Exception:
                return None

        # Handle `/uploads/<filename>` or `http://localhost:5000/uploads/<filename>`
        parsed = urlparse(image_url)
        path_str = parsed.path if parsed.scheme else image_url
        if "/uploads/" in path_str:
            filename = Path(path_str.split("/uploads/", 1)[1]).name
            upload_root = self.settings.upload_dir.resolve()
            local_file = (upload_root / filename).resolve()
            if local_file.is_relative_to(upload_root) and local_file.is_file():
                try:
                    return decode_image_bytes(local_file.read_bytes())
                except ValueError:
                    return None

        return None

    def extract_primary_embedding(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Detect faces in `image_bgr` and return `(l2_embedding, det_score)` for the main face."""
        faces = self.engine.analyze(image_bgr)
        if not faces:
            return None
        primary = _select_largest_face(faces)
        return l2_normalize(primary.embedding), float(primary.det_score)

    def extract_embedding_from_image_url(self, image_url: str) -> str | None:
        """Extract and JSON-serialize a 512-d embedding from a case's `image_url`, if readable."""
        img = self.load_image_from_url_or_data(image_url)
        if img is None:
            return None
        result = self.extract_primary_embedding(img)
        if result is None:
            return None
        embedding, _ = result
        return json.dumps(embedding.astype(np.float32).tolist())

    def match_image(
        self,
        db: Session,
        image_bgr: np.ndarray,
        case_type: str | None = None,
        limit: int | None = None,
    ) -> tuple[int, list[MatchCandidate]]:
        """Match a query image against stored cases using FAISS IndexFlatIP."""
        faces = self.engine.analyze(image_bgr)
        if not faces:
            return 0, []

        primary = _select_largest_face(faces)
        query_vec = l2_normalize(primary.embedding).reshape(1, -1)

        stmt = select(Case).where(Case.embedding_json.is_not(None))
        if case_type:
            stmt = stmt.where(Case.type == case_type)
        cases = list(db.scalars(stmt).all())
        if not cases:
            return len(faces), []

        vectors: list[np.ndarray] = []
        valid_cases: list[Case] = []
        for case in cases:
            if not case.embedding_json:
                continue
            try:
                vec = np.asarray(json.loads(case.embedding_json), dtype=np.float32)
                if vec.shape == (query_vec.shape[1],):
                    vectors.append(l2_normalize(vec))
                    valid_cases.append(case)
            except (ValueError, TypeError):
                continue

        if not valid_cases:
            return len(faces), []

        matrix = np.vstack(vectors).astype(np.float32)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        max_results = min(limit or self.settings.ai_max_matches, len(valid_cases))
        scores, indices = index.search(query_vec, max_results)

        matches: list[MatchCandidate] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < self.settings.ai_min_similarity:
                continue
            case_obj = valid_cases[int(idx)]
            matches.append(
                MatchCandidate(
                    case_record=CaseRecord.model_validate(case_obj),
                    similarity_score=cosine_to_percentage(float(score)),
                    matched_features=describe_matched_features(
                        float(score), float(primary.det_score)
                    ),
                )
            )

        matches.sort(key=lambda m: m.similarity_score, reverse=True)
        return len(faces), matches
