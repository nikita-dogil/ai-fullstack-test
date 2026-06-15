"""Analysis pipeline orchestration.

ingest items -> extract attributes -> score sentiment -> cluster -> aggregate.

Kept free of FastAPI/DB imports so it can be reused from the API, the demo
script, tests, or a future background worker without modification.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from app.core.config import Settings, get_settings
from app.data.lexicon import score_to_label
from app.schemas.news import (
    AnalyzedItem,
    Attributes,
    ClusterOut,
    CompanyBackground,
    NewsItem,
)
from app.services.clustering import Document, cluster_documents
from app.services.extraction import build_extractor
from app.services.sentiment import build_sentiment_provider


class AnalysisPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._extractor = build_extractor(self._settings)
        self._sentiment = build_sentiment_provider(self._settings)

    @property
    def sentiment(self):
        """Shared sentiment provider (reused by the /sentiment endpoint)."""
        return self._sentiment

    def analyze_item(self, item: NewsItem) -> tuple[Attributes, Document]:
        text = f"{item.title}. {item.body}".strip()
        attributes = self._extractor.extract(text)
        sentiment = self._sentiment.analyze(text)
        doc = Document(
            index=0,
            title=item.title,
            body=item.body,
            attributes=attributes,
            sentiment=sentiment,
        )
        return attributes, doc

    def analyze(self, items: list[NewsItem]) -> list[ClusterOut]:
        docs: list[Document] = []
        for i, item in enumerate(items):
            _, doc = self.analyze_item(item)
            doc.index = i
            docs.append(doc)

        clusters = cluster_documents(docs)

        out: list[ClusterOut] = []
        for cid, cluster in enumerate(clusters, start=1):
            attrs = cluster.key_attributes()
            avg = cluster.avg_sentiment
            members = [
                AnalyzedItem(
                    item=items[d.index],
                    attributes=d.attributes,
                    sentiment=d.sentiment,
                )
                for d in cluster.members
            ]
            out.append(
                ClusterOut(
                    cluster_id=cid,
                    company=attrs.company,
                    location=attrs.location,
                    industry=attrs.industry,
                    size=len(cluster.members),
                    avg_sentiment=avg,
                    sentiment_label=score_to_label(avg),
                    members=members,
                )
            )
        return out


def aggregate_company_backgrounds(
    rows: Iterable[tuple[str | None, float | None]],
) -> list[CompanyBackground]:
    """Aggregate (company, sentiment_score) pairs into per-company backgrounds.

    Source-agnostic: fed either from in-memory clusters or from DB rows, so the
    API and the pipeline share one implementation.
    """
    by_company: dict[str, list[float]] = defaultdict(list)
    for company, score in rows:
        if company and score is not None:
            by_company[company].append(score)

    result: list[CompanyBackground] = []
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
    result.sort(key=lambda c: c.avg_sentiment)  # most negative background first
    return result


def company_backgrounds(clusters: list[ClusterOut]) -> list[CompanyBackground]:
    """Aggregate per-company 'news background' across all clusters."""
    return aggregate_company_backgrounds(
        (member.attributes.company, member.sentiment.score)
        for cluster in clusters
        for member in cluster.members
    )
