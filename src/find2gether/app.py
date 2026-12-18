"""FastAPI application factory for Find 2 Gether."""

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from face_rec.config import get_settings as get_face_settings
from face_rec.service import FaceEngine

from . import __version__
from .ai_matcher import CaseAiMatcher
from .config import AppSettings, get_app_settings
from .database import Base, create_db_engine, create_session_factory
from .errors import register_exception_handlers
from .routers import ai, auth, cases, uploads


def create_app(
    settings: Optional[AppSettings] = None,
    face_engine: Optional[FaceEngine] = None,
) -> FastAPI:
    """Create and configure the Find 2 Gether FastAPI application."""
    app_settings = settings or get_app_settings()
    app_settings.upload_dir.mkdir(parents=True, exist_ok=True)

    db_engine = create_db_engine(app_settings.database_url)
    Base.metadata.create_all(bind=db_engine)
    session_factory = create_session_factory(db_engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = app_settings
        app.state.db_engine = db_engine
        app.state.session_factory = session_factory

        if face_engine is not None:
            engine = face_engine
        else:
            from face_rec.detector_embedder import InsightFaceEngine

            engine = InsightFaceEngine(get_face_settings())

        app.state.ai_matcher = CaseAiMatcher(engine=engine, settings=app_settings)
        yield
        db_engine.dispose()

    app = FastAPI(
        title=app_settings.app_name,
        description=(
            "Python/FastAPI backend for Find 2 Gether — AI-Powered Missing Persons Finder "
            "(SCRFD-10G + ArcFace ONNX + FAISS + SQLAlchemy)."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    register_exception_handlers(app)

    app.mount(
        "/uploads",
        StaticFiles(directory=str(app_settings.upload_dir)),
        name="uploads",
    )

    app.include_router(auth.router)
    app.include_router(cases.router)
    app.include_router(uploads.router)
    app.include_router(ai.router)

    @app.get("/api/health", tags=["Health"])
    def health() -> dict:
        return {
            "status": "ok",
            "service": app_settings.app_name,
            "version": __version__,
        }

    return app


app = create_app()
