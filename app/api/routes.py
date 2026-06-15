"""HTTP API.

Endpoints:
  GET  /health                  liveness probe
  POST /sentiment               score a single text (Part 2b)
  POST /analyze                 full pipeline: extract + sentiment + cluster (Parts 2a+2b)
  POST /analyze/persist         same, but stores results in the DB
  GET  /companies               aggregated company news background (from DB)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Article
from app.db.repository import persist_clusters
from app.db.session import get_session
from app.schemas.news import (
    AnalyzeRequest,
    AnalyzeResponse,
    CompanyBackground,
    SentimentRequest,
    SentimentResult,
)
from app.services.pipeline import AnalysisPipeline, aggregate_company_backgrounds

router = APIRouter()

# Pipeline holds the (possibly model-backed) providers; build once per process.
# Reuse its sentiment provider for the standalone /sentiment endpoint so we
# don't construct a second (LLM) client.
_pipeline = AnalysisPipeline()
_sentiment = _pipeline.sentiment


@router.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/sentiment", response_model=SentimentResult, tags=["analysis"])
def sentiment(req: SentimentRequest) -> SentimentResult:
    return _sentiment.analyze(req.text)


@router.post("/analyze", response_model=AnalyzeResponse, tags=["analysis"])
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    clusters = _pipeline.analyze(req.items)
    return AnalyzeResponse(total=len(req.items), clusters=clusters)


@router.post("/analyze/persist", response_model=AnalyzeResponse, tags=["analysis"])
def analyze_persist(req: AnalyzeRequest, session: Session = Depends(get_session)) -> AnalyzeResponse:
    clusters = _pipeline.analyze(req.items)
    persist_clusters(session, clusters)  # idempotent: skips already-stored external_ids
    return AnalyzeResponse(total=len(req.items), clusters=clusters)


@router.get("/companies", response_model=list[CompanyBackground], tags=["analysis"])
def companies(session: Session = Depends(get_session)) -> list[CompanyBackground]:
    """Aggregate stored articles into per-company news background."""
    rows = session.execute(
        select(Article.company, Article.sentiment_score).where(Article.company.is_not(None))
    ).all()
    return aggregate_company_backgrounds(rows)
