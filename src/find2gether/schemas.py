"""Pythonic Pydantic v2 schemas with automatic camelCase JSON serialization for the frontend."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field
from pydantic.alias_generators import to_camel

CaseType = Literal["missing", "found"]
CaseStatus = Literal["urgent", "pending", "resolved"]
Gender = Literal["Male", "Female", "Other"]


class CamelModel(BaseModel):
    """Base schema: snake_case in Python, camelCase in JSON (accepts both on input)."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
        from_attributes=True,
    )


# ---------------------------------------------------------------------------
# Auth & User Schemas
# ---------------------------------------------------------------------------


class UserProfile(CamelModel):
    id: str
    name: str
    email: EmailStr
    phone: str = ""
    city: str = ""
    joined_date: str
    verified: bool


class SignupRequest(CamelModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    city: str = Field(default="", max_length=100)
    phone: str = Field(default="", max_length=40)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(CamelModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class AuthResponse(CamelModel):
    user: UserProfile
    token: str
    verification_token: str | None = None  # Returned in dev/testing for easy verification


class VerifyEmailRequest(CamelModel):
    token: str = Field(..., min_length=1)


class VerifyEmailResponse(CamelModel):
    verified: bool


class ForgotPasswordRequest(CamelModel):
    email: EmailStr


class ResetPasswordRequest(CamelModel):
    token: str = Field(..., min_length=1)
    password: str = Field(..., min_length=6, max_length=128)


class ProfileUpdateRequest(CamelModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = Field(default=None, max_length=40)
    city: str | None = Field(default=None, max_length=100)


class MessageResponse(CamelModel):
    message: str
    reset_token: str | None = None  # Populated in dev/testing for forgot-password flow


# ---------------------------------------------------------------------------
# Case & Tip Schemas
# ---------------------------------------------------------------------------


class CaseCreateRequest(CamelModel):
    type: CaseType
    status: CaseStatus = "pending"
    full_name: str | None = Field(default=None, max_length=150)
    is_unidentified: bool = False
    age: int = Field(..., ge=0, le=120)
    gender: Gender
    city: str = Field(..., min_length=1, max_length=100)
    area: str = Field(default="", max_length=150)
    last_seen_location: str = Field(..., min_length=1, max_length=255)
    date_incident: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    image_url: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    distinguishing_features: str | None = None
    clothing: str | None = None
    height: str | None = None
    contact_name: str = Field(..., min_length=1, max_length=120)
    contact_phone: str = Field(..., min_length=5, max_length=40)
    contact_relation: str | None = None


class CaseUpdateRequest(CamelModel):
    status: CaseStatus | None = None
    full_name: str | None = Field(default=None, max_length=150)
    age: int | None = Field(default=None, ge=0, le=120)
    city: str | None = Field(default=None, max_length=100)
    area: str | None = Field(default=None, max_length=150)
    last_seen_location: str | None = Field(default=None, max_length=255)
    image_url: str | None = Field(default=None, min_length=1)
    description: str | None = None
    distinguishing_features: str | None = None
    clothing: str | None = None
    height: str | None = None
    contact_name: str | None = Field(default=None, max_length=120)
    contact_phone: str | None = Field(default=None, max_length=40)
    contact_relation: str | None = None


class CaseRecord(CamelModel):
    id: str
    case_number: str
    type: CaseType
    status: CaseStatus
    full_name: str
    is_unidentified: bool = False
    age: int
    gender: Gender
    city: str
    area: str
    last_seen_location: str
    date_reported: str
    date_incident: str
    image_url: str
    description: str
    distinguishing_features: str | None = None
    clothing: str | None = None
    height: str | None = None
    contact_name: str
    contact_phone: str
    contact_relation: str | None = None
    submitted_by_user_id: str
    views_count: int


class CaseResponse(CamelModel):
    case: CaseRecord
    face_indexed: bool = False


class CaseListResponse(CamelModel):
    cases: list[CaseRecord]
    total: int = 0


class CaseTipCreateRequest(CamelModel):
    message: str = Field(..., min_length=3, max_length=2000)
    phone: str | None = Field(default=None, max_length=40)


class CaseTipRecord(CamelModel):
    id: str
    case_id: str
    message: str
    phone: str | None = None
    created_at: datetime


class CaseTipListResponse(CamelModel):
    tips: list[CaseTipRecord]


# ---------------------------------------------------------------------------
# Dashboard, Upload & AI Match Schemas
# ---------------------------------------------------------------------------


class DashboardStats(CamelModel):
    total_cases: int
    pending_cases: int
    resolved_cases: int
    urgent_cases: int
    missing_reports: int
    found_reports: int


class ActivityItem(CamelModel):
    id: str
    case_id: str | None = None
    action: str
    title: str
    description: str
    created_at: datetime


class DashboardResponse(CamelModel):
    stats: DashboardStats
    activities: list[ActivityItem]


class UploadImageResponse(CamelModel):
    image_url: str
    face_detected: bool
    faces_count: int


class MatchCandidate(CamelModel):
    case_record: CaseRecord
    similarity_score: float = Field(..., ge=0.0, le=100.0)
    matched_features: list[str] = Field(default_factory=list)


class AiMatchRequest(CamelModel):
    image_url: str = Field(..., min_length=1)
    case_type: CaseType | None = None
    limit: int | None = Field(default=None, ge=1, le=10)


class AiMatchResponse(CamelModel):
    matches: list[MatchCandidate]
    faces_detected: int
