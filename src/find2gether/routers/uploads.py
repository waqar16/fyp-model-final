"""Image upload endpoint with size/type validation, EXIF stripping, and AI face check."""

import uuid

import cv2
from fastapi import APIRouter, Depends, File, Query, Request, UploadFile

from face_rec.service import decode_image_bytes

from ..ai_matcher import CaseAiMatcher
from ..config import AppSettings
from ..errors import ApiError
from ..schemas import UploadImageResponse
from ..security import get_settings_dep

router = APIRouter(prefix="/api/uploads", tags=["Uploads"])

ALLOWED_MIME_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


@router.post("/image", response_model=UploadImageResponse)
async def upload_image(
    request: Request,
    file: UploadFile = File(..., description="Face image (JPEG, PNG, or WebP, max 5 MB)."),
    require_face: bool = Query(
        default=True,
        alias="requireFace",
        description="Reject images where no detectable face is found.",
    ),
    settings: AppSettings = Depends(get_settings_dep),
) -> UploadImageResponse:
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_MIME_TYPES:
        raise ApiError(
            "Unsupported image format. Allowed types: JPEG, PNG, WebP.",
            status_code=400,
            code="INVALID_IMAGE_TYPE",
        )

    raw = await file.read()
    if len(raw) == 0:
        raise ApiError("Uploaded file is empty.", status_code=400, code="EMPTY_FILE")
    if len(raw) > settings.max_upload_bytes:
        raise ApiError(
            "Image exceeds the maximum allowed size of 5 MB.",
            status_code=400,
            code="FILE_TOO_LARGE",
        )

    try:
        img_bgr = decode_image_bytes(raw)
    except ValueError as exc:
        raise ApiError(str(exc), status_code=400, code="INVALID_IMAGE_DATA") from exc

    matcher: CaseAiMatcher = request.app.state.ai_matcher
    faces = matcher.engine.analyze(img_bgr)
    if require_face and not faces:
        raise ApiError(
            "No detectable face found in the uploaded photo. Please upload a clear face photo.",
            status_code=422,
            code="NO_FACE_DETECTED",
        )

    # Re-encode through OpenCV to strip EXIF metadata (GPS/camera info) for privacy
    ext = ALLOWED_MIME_TYPES[content_type]
    filename = f"{uuid.uuid4().hex}{ext}"
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = settings.upload_dir / filename

    ok, encoded = cv2.imencode(ext, img_bgr)
    if not ok:
        raise ApiError("Failed to process uploaded image.", status_code=500, code="IMAGE_ENCODE_FAILED")
    target_path.write_bytes(encoded.tobytes())

    image_url = (
        f"{settings.public_base_url}/uploads/{filename}"
        if settings.public_base_url
        else f"/uploads/{filename}"
    )

    return UploadImageResponse(
        image_url=image_url,
        face_detected=len(faces) > 0,
        faces_count=len(faces),
    )
