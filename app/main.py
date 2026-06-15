"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.db.models import Base
from app.db.session import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # For the PoC we create tables on startup. Production would use Alembic
    # migrations instead (see docs/architecture.md).
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="News Sentiment & Clustering PoC",
    version="0.1.0",
    description="Анализ новостного фона компаний по данным из домена .ru",
    lifespan=lifespan,
)
app.include_router(router)
