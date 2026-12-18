"""AI facial matching endpoint (`/api/ai/match`) supporting multipart file or JSON imageUrl."""

from typing import Optional

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from face_rec.service import decode_image_bytes

from ..ai_matcher import CaseAiMatcher
from ..errors import ApiError
from ..schemas import AiMatchRequest, AiMatchResponse
from ..security import get_db

router = APIRouter(prefix="/api/ai", tags=["AI Matching"])


@router.post("/match", response_model=AiMatchResponse)
async def match_face(
    request: Request,
    db: Session = Depends(get_db),
) -> AiMatchResponse:
    """Match an uploaded face (`multipart/form-data` with `file`) or JSON `{ imageUrl }`."""
    matcher: CaseAiMatcher = request.app.state.ai_matcher
    content_type = (request.headers.get("content-type") or "").lower()

    case_type: Optional[str] = None
    limit: Optional[int] = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise ApiError(
                "Missing 'file' field in multipart/form-data request.",
                status_code=400,
                code="MISSING_FILE",
            )
        raw = await upload.read()
        if not raw:
            raise ApiError("Uploaded file is empty.", status_code=400, code="EMPTY_FILE")
        if len(raw) > matcher.settings.max_upload_bytes:
            raise ApiError(
                "Image exceeds the maximum allowed size of 5 MB.",
                status_code=400,
                code="FILE_TOO_LARGE",
            )
        try:
            img_bgr = decode_image_bytes(raw)
        except ValueError as exc:
            raise ApiError(str(exc), status_code=400, code="INVALID_IMAGE_DATA") from exc

        raw_type = form.get("caseType") or form.get("case_type")
        if isinstance(raw_type, str) and raw_type.lower() in {"missing", "found"}:
            case_type = raw_type.lower()
        raw_limit = form.get("limit")
        if isinstance(raw_limit, str) and raw_limit.isdigit():
            limit = max(1, min(10, int(raw_limit)))
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise ApiError(
                "Send either multipart/form-data with 'file' or JSON with 'imageUrl'.",
                status_code=400,
                code="INVALID_REQUEST_BODY",
            ) from exc

        payload = AiMatchRequest.model_validate(body)
        img_bgr = matcher.load_image_from_url_or_data(payload.image_url)
        if img_bgr is None:
            raise ApiError(
                "Could not load image from the provided imageUrl.",
                status_code=400,
                code="IMAGE_UNREADABLE",
            )
        case_type = payload.case_type
        limit = payload.limit

    faces_detected, matches = matcher.match_image(
        db=db,
        image_bgr=img_bgr,
        case_type=case_type,
        limit=limit,
    )
    if faces_detected == 0:
        raise ApiError(
            "No detectable face found in the query image.",
            status_code=422,
            code="NO_FACE_DETECTED",
        )

    return AiMatchResponse(matches=matches, faces_detected=faces_detected)
