"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes import router
from app.db.models import Base
from app.db.session import engine

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # For the PoC we create tables on startup; production would use Alembic.
    # A DB outage must not take down the whole API — the algorithm endpoints
    # (/sentiment, /analyze) work without a database, so we log and continue.
    try:
        Base.metadata.create_all(bind=engine)
    except SQLAlchemyError as exc:
        log.warning(
            "Database unavailable (%s): %s. Algorithm endpoints still work; "
            "DB-backed endpoints (/analyze/persist, /companies) will fail until "
            "the DB is reachable. If you set DATABASE_URL with host 'db', that "
            "only resolves inside docker compose — unset it to use SQLite, or "
            "point it at a reachable host.",
            engine.url,
            exc.__class__.__name__,
        )
    yield


app = FastAPI(
    title="News Sentiment & Clustering PoC",
    version="0.1.0",
    description="Анализ новостного фона компаний по данным из домена .ru",
    lifespan=lifespan,
)


@app.exception_handler(SQLAlchemyError)
async def on_db_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    """Turn DB outages into a clean 503 instead of a 500 with a stack trace."""
    log.warning("DB error on %s: %s", request.url.path, exc.__class__.__name__)
    return JSONResponse(
        status_code=503,
        content={"detail": "Database unavailable. Algorithm endpoints "
                           "(/sentiment, /analyze) work without a database."},
    )


app.include_router(router)
