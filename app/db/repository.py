"""Persistence helpers shared by the API and the demo script.

Keeps the DB-writing logic in one place (instead of duplicated in routes and
the demo) and makes it **idempotent**: re-running the same batch must not crash
on the ``articles.external_id`` unique constraint.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Article, Cluster
from app.schemas.news import ClusterOut


def persist_clusters(session: Session, clusters: list[ClusterOut]) -> int:
    """Store clusters and their articles, skipping already-stored ``external_id``s.

    Returns the number of newly inserted articles. Articles without an
    ``external_id`` are always inserted (nothing to deduplicate on). A cluster
    whose members are all duplicates is skipped entirely so we don't create
    empty cluster rows.
    """
    incoming_ids = {
        m.item.external_id
        for cluster in clusters
        for m in cluster.members
        if m.item.external_id
    }

    seen: set[str] = set()
    if incoming_ids:
        seen = {
            row[0]
            for row in session.execute(
                select(Article.external_id).where(Article.external_id.in_(incoming_ids))
            )
        }

    inserted = 0
    for cluster in clusters:
        new_members = [
            m for m in cluster.members
            if not m.item.external_id or m.item.external_id not in seen
        ]
        if not new_members:
            continue

        db_cluster = Cluster(
            company=cluster.company,
            location=cluster.location,
            industry=cluster.industry,
            size=len(new_members),
            avg_sentiment=cluster.avg_sentiment,
        )
        session.add(db_cluster)
        session.flush()  # assign cluster id

        for member in new_members:
            if member.item.external_id:
                seen.add(member.item.external_id)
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
            inserted += 1

    session.commit()
    return inserted
