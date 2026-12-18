"""Consistent JSON error handling matching `{ error, code, details }`."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class ApiError(Exception):
    """Domain exception serialized to `{ error, code?, details? }`."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        code: str | None = None,
        details: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.details = details


def _error_payload(
    message: str,
    code: str | None = None,
    details: dict[str, str] | None = None,
) -> dict:
    payload: dict = {"error": message}
    if code:
        payload["code"] = code
    if details:
        payload["details"] = details
    return payload


def register_exception_handlers(app: FastAPI) -> None:
    """Attach unified error handlers to the FastAPI application."""

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.message, code=exc.code, details=exc.details),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(message, code=f"HTTP_{exc.status_code}"),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details: dict[str, str] = {}
        for err in exc.errors():
            loc = [str(part) for part in err.get("loc", []) if part not in {"body", "query"}]
            field = ".".join(loc) or "request"
            details[field] = str(err.get("msg", "Invalid value"))
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                "Validation failed. Please check the submitted fields.",
                code="VALIDATION_ERROR",
                details=details,
            ),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                "An unexpected server error occurred.",
                code="INTERNAL_SERVER_ERROR",
            ),
        )
