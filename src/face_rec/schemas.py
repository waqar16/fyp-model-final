"""Pydantic schemas shared across the service layer, CLI, and FastAPI endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class IdentityRecord(BaseModel):
    id: int
    name: str
    source_image: str | None = None
    det_score: float = Field(ge=0.0, le=1.0)


class MatchCandidate(BaseModel):
    id: int
    name: str
    similarity: float
    source_image: str | None = None


class FaceRecognitionResult(BaseModel):
    bbox: BoundingBox
    det_score: float
    matched: bool
    identity: str | None = None
    similarity: float | None = None
    top_candidates: list[MatchCandidate] = Field(default_factory=list)


class RecognizeResponse(BaseModel):
    faces_detected: int
    threshold: float
    results: list[FaceRecognitionResult]


class EnrollResponse(BaseModel):
    enrolled: bool
    record: IdentityRecord | None = None
    message: str


class BulkEnrollResponse(BaseModel):
    total_files: int
    enrolled_count: int
    skipped_files: list[str] = Field(default_factory=list)
    records: list[IdentityRecord] = Field(default_factory=list)


class EvaluationSample(BaseModel):
    filename: str
    expected_identity: str | None
    predicted_identity: str | None
    similarity: float | None
    correct: bool
    status: str


class EvaluationReport(BaseModel):
    total_images: int
    evaluated_images: int
    no_face_images: int
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    samples: list[EvaluationSample] = Field(default_factory=list)
