"""High-level face recognition service combining detection, embeddings, and FAISS search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import Settings, get_settings
from .index import FaissFaceIndex
from .schemas import (
    BoundingBox,
    BulkEnrollResponse,
    EnrollResponse,
    EvaluationReport,
    EvaluationSample,
    FaceRecognitionResult,
    IdentityRecord,
    RecognizeResponse,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DetectedFace:
    """Standardized output from a face detection + embedding engine."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray  # shape (512,), float32, L2-normalized


class FaceEngine(Protocol):
    """Protocol for face detection + embedding backends."""

    def analyze(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in a BGR image and return normalized embeddings."""
        ...


def infer_identity_from_path(path: Path, root_dir: Path | None = None) -> str:
    """Infer a canonical identity label from a file path.

    - If the image is inside a named subdirectory under `root_dir`
      (e.g. `Database_of_Images/waqar/img1.jpg`), uses the subdirectory name.
    - Otherwise derives the label from the filename stem, stripping common
      test/version suffixes like `_test`, `_old`, trailing digits, etc.
    """
    if root_dir is not None:
        try:
            rel = path.resolve().relative_to(root_dir.resolve())
            if len(rel.parts) > 1:
                return rel.parts[0].strip().lower()
        except ValueError:
            pass

    stem = path.stem.strip().lower()
    stem = re.sub(r"[_-]?(test|old|new|sample|img)\d*$", "", stem)
    stem = re.sub(r"\d+$", "", stem)
    stem = re.sub(r"^local[_-]", "", stem)
    stem = stem.strip("_- ")
    return stem or path.stem.strip().lower()


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes into a BGR OpenCV ndarray."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image bytes. Ensure the file is a valid image.")
    return img


def load_image_bgr(path: Path) -> np.ndarray:
    """Load an image from disk as a BGR ndarray."""
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    data = path.read_bytes()
    return decode_image_bytes(data)


def _select_primary_face(faces: list[DetectedFace]) -> DetectedFace:
    """Select the largest detected face (by bounding box area)."""
    return max(
        faces,
        key=lambda f: max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1]),
    )


class FaceRecognitionService:
    """Orchestrates enrollment, recognition, management, and evaluation."""

    def __init__(
        self,
        engine: FaceEngine,
        index: FaissFaceIndex | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine
        self.index = index or FaissFaceIndex(
            embedding_dim=self.settings.embedding_dim,
            index_dir=self.settings.index_dir,
        )

    def enroll_image(
        self,
        image_bgr: np.ndarray,
        name: str,
        source_image: str | None = None,
        persist: bool = True,
    ) -> EnrollResponse:
        """Detect the primary face in `image_bgr` and enroll it under `name`."""
        faces = self.engine.analyze(image_bgr)
        if not faces:
            return EnrollResponse(
                enrolled=False,
                record=None,
                message=f"No face detected in image for '{name}'.",
            )

        primary = _select_primary_face(faces)
        record = self.index.add(
            embedding=primary.embedding,
            name=name,
            source_image=source_image,
            det_score=primary.det_score,
        )
        if persist and self.index.index_dir is not None:
            self.index.save()

        return EnrollResponse(
            enrolled=True,
            record=record,
            message=f"Enrolled '{record.name}' (id={record.id}, score={record.det_score:.3f}).",
        )

    def enroll_directory(
        self,
        directory: Path,
        clear_existing: bool = False,
        persist: bool = True,
    ) -> BulkEnrollResponse:
        """Enroll all supported images from `directory` into the FAISS index."""
        if not directory.exists() or not directory.is_dir():
            raise FileNotFoundError(f"Enrollment directory not found: {directory}")

        if clear_existing:
            self.index.clear()

        image_paths = sorted(
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        enrolled_records: list[IdentityRecord] = []
        skipped_files: list[str] = []

        for img_path in image_paths:
            try:
                img = load_image_bgr(img_path)
            except ValueError:
                skipped_files.append(f"{img_path.name} (unreadable)")
                continue

            identity = infer_identity_from_path(img_path, root_dir=directory)
            res = self.enroll_image(
                image_bgr=img,
                name=identity,
                source_image=img_path.name,
                persist=False,
            )
            if res.enrolled and res.record is not None:
                enrolled_records.append(res.record)
            else:
                skipped_files.append(f"{img_path.name} (no face)")

        if persist and self.index.index_dir is not None:
            self.index.save()

        return BulkEnrollResponse(
            total_files=len(image_paths),
            enrolled_count=len(enrolled_records),
            skipped_files=skipped_files,
            records=enrolled_records,
        )

    def recognize_image(
        self,
        image_bgr: np.ndarray,
        threshold: float | None = None,
        top_k: int = 3,
    ) -> RecognizeResponse:
        """Detect all faces in `image_bgr` and match each against the FAISS index."""
        sim_thresh = (
            self.settings.similarity_threshold if threshold is None else float(threshold)
        )
        faces = self.engine.analyze(image_bgr)
        results: list[FaceRecognitionResult] = []

        for face in faces:
            candidates = self.index.search(face.embedding, top_k=top_k)
            best = candidates[0] if candidates else None
            matched = best is not None and best.similarity >= sim_thresh

            results.append(
                FaceRecognitionResult(
                    bbox=BoundingBox(
                        x1=face.bbox[0],
                        y1=face.bbox[1],
                        x2=face.bbox[2],
                        y2=face.bbox[3],
                    ),
                    det_score=face.det_score,
                    matched=matched,
                    identity=best.name if matched and best is not None else None,
                    similarity=best.similarity if best is not None else None,
                    top_candidates=candidates,
                )
            )

        return RecognizeResponse(
            faces_detected=len(faces),
            threshold=sim_thresh,
            results=results,
        )

    def list_identities(self) -> list[IdentityRecord]:
        return self.index.records

    def delete_identity(self, name: str, persist: bool = True) -> int:
        removed = self.index.delete_by_name(name)
        if removed > 0 and persist and self.index.index_dir is not None:
            self.index.save()
        return removed

    def evaluate_directory(
        self,
        test_dir: Path,
        threshold: float | None = None,
    ) -> EvaluationReport:
        """Evaluate recognition accuracy on a test directory against enrolled identities."""
        if not test_dir.exists() or not test_dir.is_dir():
            raise FileNotFoundError(f"Test directory not found: {test_dir}")

        sim_thresh = (
            self.settings.similarity_threshold if threshold is None else float(threshold)
        )
        enrolled_names = {rec.name.lower() for rec in self.index.records}

        image_paths = sorted(
            p
            for p in test_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        samples: list[EvaluationSample] = []
        tp = fp = fn = tn = no_face = 0

        for img_path in image_paths:
            inferred = infer_identity_from_path(img_path, root_dir=test_dir)
            expected = inferred if inferred in enrolled_names else None

            try:
                img = load_image_bgr(img_path)
            except ValueError:
                no_face += 1
                samples.append(
                    EvaluationSample(
                        filename=img_path.name,
                        expected_identity=expected,
                        predicted_identity=None,
                        similarity=None,
                        correct=False,
                        status="unreadable",
                    )
                )
                continue

            resp = self.recognize_image(img, threshold=sim_thresh, top_k=1)
            if not resp.results:
                no_face += 1
                if expected is not None:
                    fn += 1
                samples.append(
                    EvaluationSample(
                        filename=img_path.name,
                        expected_identity=expected,
                        predicted_identity=None,
                        similarity=None,
                        correct=False,
                        status="no_face",
                    )
                )
                continue

            primary = max(
                resp.results,
                key=lambda r: max(0.0, r.bbox.x2 - r.bbox.x1)
                * max(0.0, r.bbox.y2 - r.bbox.y1),
            )
            predicted = primary.identity.lower() if primary.identity else None

            if expected is not None:
                if predicted == expected:
                    tp += 1
                    correct = True
                    status = "TP"
                elif predicted is None:
                    fn += 1
                    correct = False
                    status = "FN (missed)"
                else:
                    fp += 1
                    correct = False
                    status = "FP (wrong_id)"
            else:
                if predicted is None:
                    tn += 1
                    correct = True
                    status = "TN (unknown_rejected)"
                else:
                    fp += 1
                    correct = False
                    status = "FP (unknown_accepted)"

            samples.append(
                EvaluationSample(
                    filename=img_path.name,
                    expected_identity=expected,
                    predicted_identity=predicted,
                    similarity=primary.similarity,
                    correct=correct,
                    status=status,
                )
            )

        evaluated = len(image_paths) - no_face
        total_scored = tp + tn + fp + fn
        accuracy = (tp + tn) / total_scored if total_scored > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return EvaluationReport(
            total_images=len(image_paths),
            evaluated_images=evaluated,
            no_face_images=no_face,
            threshold=sim_thresh,
            accuracy=round(accuracy, 4),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1_score=round(f1, 4),
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            true_negatives=tn,
            samples=samples,
        )
