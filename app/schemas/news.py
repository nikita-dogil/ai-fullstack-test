"""Pydantic request/response models (API contract)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """A single raw news article submitted for analysis."""

    external_id: str | None = Field(default=None, description="ID статьи в источнике")
    url: str | None = None
    source: str | None = None
    title: str
    body: str = ""
    published_at: datetime | None = None


class SentimentResult(BaseModel):
    score: float = Field(description="Тональность в диапазоне [-1, 1]")
    label: str = Field(description="very_negative | negative | neutral | positive | very_positive")
    confidence: float = Field(ge=0.0, le=1.0)
    matched_terms: list[str] = Field(default_factory=list, description="Объяснимость: сработавшие термины")


class Attributes(BaseModel):
    company: str | None = None
    location: str | None = None
    industry: str | None = None


class AnalyzedItem(BaseModel):
    item: NewsItem
    attributes: Attributes
    sentiment: SentimentResult


class ClusterOut(BaseModel):
    cluster_id: int
    company: str | None
    location: str | None
    industry: str | None
    size: int
    avg_sentiment: float
    sentiment_label: str
    members: list[AnalyzedItem]


class AnalyzeRequest(BaseModel):
    items: list[NewsItem]


class AnalyzeResponse(BaseModel):
    total: int
    clusters: list[ClusterOut]


class SentimentRequest(BaseModel):
    text: str


class CompanyBackground(BaseModel):
    """Aggregated 'news background' for one company."""

    company: str
    articles: int
    avg_sentiment: float
    sentiment_label: str
    positive: int
    neutral: int
    negative: int
