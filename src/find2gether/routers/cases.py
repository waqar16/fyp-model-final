"""Case management, sighting tips, and user dashboard endpoints."""

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session

from ..ai_matcher import CaseAiMatcher
from ..errors import ApiError
from ..models import ActivityLog, Case, CaseTip, User
from ..schemas import (
    ActivityItem,
    CaseCreateRequest,
    CaseListResponse,
    CaseRecord,
    CaseResponse,
    CaseTipCreateRequest,
    CaseTipListResponse,
    CaseTipRecord,
    CaseUpdateRequest,
    DashboardResponse,
    DashboardStats,
    MessageResponse,
)
from ..security import get_current_user, get_db, get_optional_user

router = APIRouter(tags=["Cases & Dashboard"])


def _generate_case_number(db: Session) -> str:
    year = datetime.now(timezone.utc).year
    count = db.scalar(select(func.count()).select_from(Case)) or 0
    seq = int(count) + 1
    while True:
        candidate = f"F2G-{year}-{seq:04d}"
        exists = db.scalar(select(Case.id).where(Case.case_number == candidate))
        if exists is None:
            return candidate
        seq += 1


def _parse_age_range(age_range: str) -> tuple[int | None, int | None]:
    raw = age_range.strip()
    if not raw or raw.lower() == "all":
        return None, None
    if raw.endswith("+"):
        try:
            return int(raw[:-1]), None
        except ValueError:
            return None, None
    if "-" in raw:
        parts = raw.split("-", 1)
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return None, None
    return None, None


@router.get("/api/cases", response_model=CaseListResponse)
def list_cases(
    type: Optional[str] = Query(default=None, description="missing | found"),
    query: Optional[str] = Query(default=None, description="Free-text search"),
    city: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None, description="urgent | pending | resolved"),
    age_range: Optional[str] = Query(default=None, alias="ageRange"),
    sort_by: Optional[str] = Query(default="newest", alias="sortBy"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> CaseListResponse:
    stmt = select(Case)

    if type and type.lower() in {"missing", "found"}:
        stmt = stmt.where(Case.type == type.lower())
    if status and status.lower() in {"urgent", "pending", "resolved"}:
        stmt = stmt.where(Case.status == status.lower())
    if city and city.lower() != "all":
        stmt = stmt.where(func.lower(Case.city) == city.strip().lower())

    if query and query.strip():
        pattern = f"%{query.strip()}%"
        stmt = stmt.where(
            or_(
                Case.full_name.ilike(pattern),
                Case.case_number.ilike(pattern),
                Case.city.ilike(pattern),
                Case.area.ilike(pattern),
                Case.last_seen_location.ilike(pattern),
                Case.description.ilike(pattern),
            )
        )

    if age_range:
        min_age, max_age = _parse_age_range(age_range)
        if min_age is not None:
            stmt = stmt.where(Case.age >= min_age)
        if max_age is not None:
            stmt = stmt.where(Case.age <= max_age)

    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0

    sort_key = (sort_by or "newest").lower()
    if sort_key == "oldest":
        stmt = stmt.order_by(Case.created_at.asc())
    elif sort_key in {"views", "most_viewed", "mostviewed"}:
        stmt = stmt.order_by(Case.views_count.desc(), Case.created_at.desc())
    else:
        stmt = stmt.order_by(Case.created_at.desc())

    cases = db.scalars(stmt.offset(offset).limit(limit)).all()
    return CaseListResponse(
        cases=[CaseRecord.model_validate(c) for c in cases],
        total=int(total),
    )


@router.get("/api/cases/my", response_model=CaseListResponse)
def list_my_cases(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CaseListResponse:
    stmt = (
        select(Case)
        .where(Case.submitted_by_user_id == current_user.id)
        .order_by(desc(Case.created_at))
    )
    cases = list(db.scalars(stmt).all())
    return CaseListResponse(
        cases=[CaseRecord.model_validate(c) for c in cases],
        total=len(cases),
    )


@router.get("/api/cases/{case_id}", response_model=CaseResponse)
def get_case(case_id: str, db: Session = Depends(get_db)) -> CaseResponse:
    case = db.get(Case, case_id)
    if case is None:
        raise ApiError("Case not found.", status_code=404, code="CASE_NOT_FOUND")

    case.views_count += 1
    db.commit()
    db.refresh(case)
    return CaseResponse(
        case=CaseRecord.model_validate(case),
        face_indexed=bool(case.embedding_json),
    )


@router.post("/api/cases", response_model=CaseResponse, status_code=201)
def create_case(
    payload: CaseCreateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CaseResponse:
    if payload.is_unidentified or not (payload.full_name and payload.full_name.strip()):
        full_name = f"Unidentified {payload.gender}"
        is_unidentified = True
    else:
        full_name = payload.full_name.strip()
        is_unidentified = payload.is_unidentified

    matcher: CaseAiMatcher = request.app.state.ai_matcher
    embedding_json = matcher.extract_embedding_from_image_url(payload.image_url)

    case = Case(
        case_number=_generate_case_number(db),
        type=payload.type,
        status=payload.status,
        full_name=full_name,
        is_unidentified=is_unidentified,
        age=payload.age,
        gender=payload.gender,
        city=payload.city.strip(),
        area=payload.area.strip(),
        last_seen_location=payload.last_seen_location.strip(),
        date_incident=payload.date_incident,
        image_url=payload.image_url,
        description=payload.description.strip(),
        distinguishing_features=payload.distinguishing_features,
        clothing=payload.clothing,
        height=payload.height,
        contact_name=payload.contact_name.strip(),
        contact_phone=payload.contact_phone.strip(),
        contact_relation=payload.contact_relation,
        submitted_by_user_id=current_user.id,
        embedding_json=embedding_json,
    )
    db.add(case)
    db.flush()

    db.add(
        ActivityLog(
            user_id=current_user.id,
            case_id=case.id,
            action="case_created",
            title=f"Submitted {case.type} case {case.case_number}",
            description=f"{case.full_name} — {case.city}",
        )
    )
    db.commit()
    db.refresh(case)

    return CaseResponse(
        case=CaseRecord.model_validate(case),
        face_indexed=bool(case.embedding_json),
    )


@router.patch("/api/cases/{case_id}", response_model=CaseResponse)
def update_case(
    case_id: str,
    payload: CaseUpdateRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CaseResponse:
    case = db.get(Case, case_id)
    if case is None:
        raise ApiError("Case not found.", status_code=404, code="CASE_NOT_FOUND")
    if case.submitted_by_user_id != current_user.id:
        raise ApiError(
            "You do not have permission to edit this case.",
            status_code=403,
            code="FORBIDDEN",
        )

    updates = payload.model_dump(exclude_unset=True)
    old_status = case.status
    for field, value in updates.items():
        if value is not None:
            setattr(case, field, value.strip() if isinstance(value, str) else value)

    if "image_url" in updates and updates["image_url"]:
        matcher: CaseAiMatcher = request.app.state.ai_matcher
        case.embedding_json = matcher.extract_embedding_from_image_url(case.image_url)

    if "status" in updates and updates["status"] != old_status:
        db.add(
            ActivityLog(
                user_id=current_user.id,
                case_id=case.id,
                action="status_updated",
                title=f"Updated {case.case_number} status to {case.status}",
                description=f"Changed from {old_status} to {case.status}",
            )
        )

    db.commit()
    db.refresh(case)
    return CaseResponse(
        case=CaseRecord.model_validate(case),
        face_indexed=bool(case.embedding_json),
    )


@router.delete("/api/cases/{case_id}", response_model=MessageResponse)
def delete_case(
    case_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    case = db.get(Case, case_id)
    if case is None:
        raise ApiError("Case not found.", status_code=404, code="CASE_NOT_FOUND")
    if case.submitted_by_user_id != current_user.id:
        raise ApiError(
            "You do not have permission to delete this case.",
            status_code=403,
            code="FORBIDDEN",
        )

    case_num = case.case_number
    db.delete(case)
    db.add(
        ActivityLog(
            user_id=current_user.id,
            case_id=None,
            action="case_deleted",
            title=f"Deleted case {case_num}",
            description="Case removed by owner.",
        )
    )
    db.commit()
    return MessageResponse(message=f"Case {case_num} deleted successfully.")


@router.get("/api/cases/{case_id}/tips", response_model=CaseTipListResponse)
def list_case_tips(
    case_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CaseTipListResponse:
    case = db.get(Case, case_id)
    if case is None:
        raise ApiError("Case not found.", status_code=404, code="CASE_NOT_FOUND")
    if case.submitted_by_user_id != current_user.id:
        raise ApiError(
            "Only the case owner can view submitted tips.",
            status_code=403,
            code="FORBIDDEN",
        )

    tips = list(
        db.scalars(
            select(CaseTip)
            .where(CaseTip.case_id == case.id)
            .order_by(desc(CaseTip.created_at))
        ).all()
    )
    return CaseTipListResponse(tips=[CaseTipRecord.model_validate(t) for t in tips])


@router.post("/api/cases/{case_id}/tips", response_model=MessageResponse, status_code=201)
def submit_case_tip(
    case_id: str,
    payload: CaseTipCreateRequest,
    current_user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    case = db.get(Case, case_id)
    if case is None:
        raise ApiError("Case not found.", status_code=404, code="CASE_NOT_FOUND")

    tip = CaseTip(
        case_id=case.id,
        submitted_by_user_id=current_user.id if current_user else None,
        message=payload.message.strip(),
        phone=payload.phone.strip() if payload.phone else None,
    )
    db.add(tip)

    db.add(
        ActivityLog(
            user_id=case.submitted_by_user_id,
            case_id=case.id,
            action="tip_received",
            title=f"New sighting tip on {case.case_number}",
            description=payload.message.strip()[:160],
        )
    )
    db.commit()
    return MessageResponse(message="Thank you. Your sighting tip has been recorded.")


@router.get("/api/dashboard/stats", response_model=DashboardResponse)
def get_dashboard_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DashboardResponse:
    user_cases = list(
        db.scalars(select(Case).where(Case.submitted_by_user_id == current_user.id)).all()
    )

    stats = DashboardStats(
        total_cases=len(user_cases),
        pending_cases=sum(1 for c in user_cases if c.status == "pending"),
        resolved_cases=sum(1 for c in user_cases if c.status == "resolved"),
        urgent_cases=sum(1 for c in user_cases if c.status == "urgent"),
        missing_reports=sum(1 for c in user_cases if c.type == "missing"),
        found_reports=sum(1 for c in user_cases if c.type == "found"),
    )

    activities = list(
        db.scalars(
            select(ActivityLog)
            .where(ActivityLog.user_id == current_user.id)
            .order_by(desc(ActivityLog.created_at))
            .limit(20)
        ).all()
    )

    return DashboardResponse(
        stats=stats,
        activities=[ActivityItem.model_validate(a) for a in activities],
    )
