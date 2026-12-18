"""Authentication and user profile endpoints (`/api/auth/*`)."""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import AppSettings
from ..errors import ApiError
from ..models import User
from ..schemas import (
    AuthResponse,
    ForgotPasswordRequest,
    LoginRequest,
    MessageResponse,
    ProfileUpdateRequest,
    ResetPasswordRequest,
    SignupRequest,
    UserProfile,
    VerifyEmailRequest,
    VerifyEmailResponse,
)
from ..security import (
    create_access_token,
    generate_secure_token,
    get_current_user,
    get_db,
    get_settings_dep,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/signup", response_model=AuthResponse, status_code=201)
def signup(
    payload: SignupRequest,
    db: Session = Depends(get_db),
    settings: AppSettings = Depends(get_settings_dep),
) -> AuthResponse:
    email = payload.email.lower().strip()
    existing = db.scalar(select(User).where(User.email == email))
    if existing is not None:
        raise ApiError(
            "An account with this email already exists.",
            status_code=409,
            code="EMAIL_ALREADY_EXISTS",
            details={"email": "Already registered"},
        )

    verification_token = generate_secure_token()
    user = User(
        name=payload.name.strip(),
        email=email,
        password_hash=hash_password(payload.password),
        phone=payload.phone.strip(),
        city=payload.city.strip(),
        verified=False,
        verification_token=verification_token,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(user.id, settings)
    return AuthResponse(
        user=UserProfile.model_validate(user),
        token=token,
        verification_token=verification_token,
    )


@router.post("/login", response_model=AuthResponse)
def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
    settings: AppSettings = Depends(get_settings_dep),
) -> AuthResponse:
    email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise ApiError(
            "Invalid email or password.",
            status_code=401,
            code="INVALID_CREDENTIALS",
        )

    token = create_access_token(user.id, settings)
    return AuthResponse(user=UserProfile.model_validate(user), token=token)


@router.post("/verify-email", response_model=VerifyEmailResponse)
def verify_email(
    payload: VerifyEmailRequest,
    db: Session = Depends(get_db),
) -> VerifyEmailResponse:
    user = db.scalar(select(User).where(User.verification_token == payload.token))
    if user is None:
        raise ApiError(
            "Invalid or expired email verification token.",
            status_code=400,
            code="INVALID_VERIFICATION_TOKEN",
        )
    user.verified = True
    user.verification_token = None
    db.commit()
    return VerifyEmailResponse(verified=True)


@router.post("/forgot-password", response_model=MessageResponse)
def forgot_password(
    payload: ForgotPasswordRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == email))
    reset_token: str | None = None
    if user is not None:
        reset_token = generate_secure_token()
        user.reset_token = reset_token
        user.reset_token_expires_at = datetime.now(timezone.utc) + timedelta(hours=1)
        db.commit()

    return MessageResponse(
        message="If an account exists for this email, a password reset link has been sent.",
        reset_token=reset_token,
    )


@router.post("/reset-password", response_model=MessageResponse)
def reset_password(
    payload: ResetPasswordRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    user = db.scalar(select(User).where(User.reset_token == payload.token))
    if user is None:
        raise ApiError(
            "Invalid or expired password reset token.",
            status_code=400,
            code="INVALID_RESET_TOKEN",
        )

    now = datetime.now(timezone.utc)
    expires_at = user.reset_token_expires_at
    if expires_at is not None:
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at < now:
            raise ApiError(
                "Password reset token has expired.",
                status_code=400,
                code="RESET_TOKEN_EXPIRED",
            )

    user.password_hash = hash_password(payload.password)
    user.reset_token = None
    user.reset_token_expires_at = None
    db.commit()
    return MessageResponse(message="Password has been reset successfully.")


@router.get("/me", response_model=UserProfile)
def get_me(current_user: User = Depends(get_current_user)) -> UserProfile:
    return UserProfile.model_validate(current_user)


@router.patch("/profile", response_model=UserProfile)
def update_profile(
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserProfile:
    if payload.name is not None:
        current_user.name = payload.name.strip()
    if payload.phone is not None:
        current_user.phone = payload.phone.strip()
    if payload.city is not None:
        current_user.city = payload.city.strip()
    db.commit()
    db.refresh(current_user)
    return UserProfile.model_validate(current_user)
