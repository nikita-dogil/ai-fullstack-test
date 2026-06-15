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

from app.core.config import get_settings
from app.db.models import Article, Cluster
from app.db.session import get_session
from app.schemas.news import (
    AnalyzeRequest,
    AnalyzeResponse,
    CompanyBackground,
    SentimentRequest,
    SentimentResult,
)
from app.services.pipeline import AnalysisPipeline
from app.services.sentiment import build_sentiment_provider

router = APIRouter()

# Pipeline holds the (possibly model-backed) providers; build once per process.
_pipeline = AnalysisPipeline()
_sentiment = build_sentiment_provider(get_settings())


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

    for cluster in clusters:
        db_cluster = Cluster(
            company=cluster.company,
            location=cluster.location,
            industry=cluster.industry,
            size=cluster.size,
            avg_sentiment=cluster.avg_sentiment,
        )
        session.add(db_cluster)
        session.flush()  # assign cluster id
        for member in cluster.members:
            session.add(
                Article(
                    external_id=member.item.external_id,
                    url=member.item.url,
                    source=member.item.source,
                    title=member.item.title,
                    body=member.item.body,
                    published_at=member.item.published_at,
                    company=member.attributes.company,
                    location=member.attributes.location,
                    industry=member.attributes.industry,
                    sentiment_score=member.sentiment.score,
                    sentiment_label=member.sentiment.label,
                    cluster_id=db_cluster.id,
                )
            )
    session.commit()
    return AnalyzeResponse(total=len(req.items), clusters=clusters)


@router.get("/companies", response_model=list[CompanyBackground], tags=["analysis"])
def companies(session: Session = Depends(get_session)) -> list[CompanyBackground]:
    """Aggregate stored articles into per-company news background."""
    rows = session.execute(
        select(Article.company, Article.sentiment_score).where(Article.company.is_not(None))
    ).all()

    from collections import defaultdict

    from app.data.lexicon import score_to_label

    by_company: dict[str, list[float]] = defaultdict(list)
    for company, score in rows:
        if score is not None:
            by_company[company].append(score)

    result = []
    for company, scores in by_company.items():
        avg = sum(scores) / len(scores)
        result.append(
            CompanyBackground(
                company=company,
                articles=len(scores),
                avg_sentiment=round(avg, 4),
                sentiment_label=score_to_label(avg),
                positive=sum(1 for s in scores if s > 0.1),
                neutral=sum(1 for s in scores if -0.1 <= s <= 0.1),
                negative=sum(1 for s in scores if s < -0.1),
            )
        )
    result.sort(key=lambda c: c.avg_sentiment)
    return result
