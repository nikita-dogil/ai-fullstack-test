from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import Base
from app.db.repository import persist_clusters
from app.schemas.news import (
    AnalyzedItem,
    Attributes,
    ClusterOut,
    NewsItem,
    SentimentResult,
)


def _session():
    engine = create_engine("sqlite://", future=True)  # in-memory
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, future=True)()


def _cluster(external_id):
    member = AnalyzedItem(
        item=NewsItem(external_id=external_id, title="Газпром увеличил прибыль"),
        attributes=Attributes(company="Газпром"),
        sentiment=SentimentResult(score=0.8, label="very_positive", confidence=0.7),
    )
    return ClusterOut(
        cluster_id=1, company="Газпром", location=None, industry="Нефть и газ",
        size=1, avg_sentiment=0.8, sentiment_label="very_positive", members=[member],
    )


def test_persist_is_idempotent_on_external_id():
    session = _session()
    assert persist_clusters(session, [_cluster("n1")]) == 1
    # Re-persisting the same article must skip it, not raise IntegrityError.
    assert persist_clusters(session, [_cluster("n1")]) == 0


def test_articles_without_external_id_always_inserted():
    session = _session()
    assert persist_clusters(session, [_cluster(None)]) == 1
    assert persist_clusters(session, [_cluster(None)]) == 1
