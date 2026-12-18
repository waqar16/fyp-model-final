"""Password hashing (bcrypt) and JWT Bearer authentication helpers."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import AppSettings
from .errors import ApiError
from .models import User

bearer_scheme = HTTPBearer(auto_error=False)


def _prehash(password: str) -> bytes:
    """SHA-256 pre-hash so bcrypt safely supports arbitrary-length Unicode passwords."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest().encode("ascii")


def hash_password(password: str) -> str:
    """Hash a plaintext password using SHA-256 pre-hash + bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(_prehash(password), salt).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(_prehash(password), password_hash.encode("utf-8"))
    except ValueError:
        return False


def generate_secure_token() -> str:
    """Generate a URL-safe random token for email verification or password reset."""
    return secrets.token_urlsafe(32)


def create_access_token(user_id: str, settings: AppSettings) -> str:
    """Issue a signed HS256 JWT for `user_id`."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str, settings: AppSettings) -> str:
    """Validate JWT and return the subject (`user_id`), or raise 401 ApiError."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
        )
    except jwt.ExpiredSignatureError as exc:
        raise ApiError("Session expired. Please log in again.", status_code=401, code="TOKEN_EXPIRED") from exc
    except jwt.InvalidTokenError as exc:
        raise ApiError("Invalid authentication token.", status_code=401, code="INVALID_TOKEN") from exc

    user_id = payload.get("sub")
    if not user_id:
        raise ApiError("Invalid authentication token.", status_code=401, code="INVALID_TOKEN")
    return str(user_id)


def get_db(request: Request):
    """Yield a SQLAlchemy Session from app.state.session_factory."""
    db: Session = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def get_settings_dep(request: Request) -> AppSettings:
    return request.app.state.settings


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Require a valid Bearer JWT and return the corresponding User ORM record."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise ApiError("Authentication required.", status_code=401, code="AUTH_REQUIRED")

    settings: AppSettings = request.app.state.settings
    user_id = decode_access_token(credentials.credentials, settings)
    user = db.get(User, user_id)
    if user is None:
        raise ApiError("User account no longer exists.", status_code=401, code="USER_NOT_FOUND")
    return user


def get_optional_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User | None:
    """Return authenticated User if a valid Bearer token is present, else None."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        return None
    settings: AppSettings = request.app.state.settings
    try:
        user_id = decode_access_token(credentials.credentials, settings)
    except ApiError:
        return None
    return db.get(User, user_id)
