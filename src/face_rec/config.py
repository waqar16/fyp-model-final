"""Application configuration for the face recognition system."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseModel):
    """Runtime settings for detection, embedding, and FAISS indexing."""

    model_pack: str = Field(
        default="buffalo_l",
        description="InsightFace ONNX model pack (buffalo_l = SCRFD-10G + ArcFace ResNet50).",
    )
    model_root: Path = Field(
        default=PROJECT_ROOT / "models",
        description="Directory where ONNX model weights are cached.",
    )
    index_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "index",
        description="Directory for persisted FAISS index and metadata.",
    )
    database_dir: Path = Field(
        default=PROJECT_ROOT / "Database_of_Images",
        description="Default folder of reference images for enrollment.",
    )
    test_dir: Path = Field(
        default=PROJECT_ROOT / "Test_database",
        description="Default folder of test images for evaluation.",
    )
    det_size: tuple[int, int] = Field(
        default=(640, 640),
        description="Input resolution (width, height) for SCRFD face detector.",
    )
    det_thresh: float = Field(
        default=0.5,
        ge=0.1,
        le=0.99,
        description="Minimum confidence score for face detection.",
    )
    similarity_threshold: float = Field(
        default=0.40,
        ge=-1.0,
        le=1.0,
        description="Minimum cosine similarity to accept a face match (ArcFace standard: 0.35-0.45).",
    )
    embedding_dim: int = Field(
        default=512,
        description="Dimensionality of ArcFace face embeddings.",
    )
    providers: list[str] = Field(
        default_factory=lambda: ["CPUExecutionProvider"],
        description="ONNX Runtime execution providers.",
    )


def get_settings() -> Settings:
    """Return default application settings."""
    return Settings()
