"""Run the full analysis pipeline over data/sample_news.json and print results.

    python -m app.scripts.demo            # analyze + print, no DB
    python -m app.scripts.demo --persist  # also store results via /analyze logic

This is the quickest way for a reviewer to see both algorithms working end to
end without starting the API server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Windows consoles default to cp1251 and cannot encode Cyrillic/→ in pipes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

from app.schemas.news import NewsItem
from app.services.pipeline import AnalysisPipeline, company_backgrounds

DATA = Path(__file__).resolve().parents[2] / "data" / "sample_news.json"


def _load_items() -> list[NewsItem]:
    raw = json.loads(DATA.read_text(encoding="utf-8"))
    return [NewsItem(**r) for r in raw]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist", action="store_true", help="store results in the DB")
    args = parser.parse_args()

    items = _load_items()
    pipeline = AnalysisPipeline()
    clusters = pipeline.analyze(items)

    print(f"\n=== АНАЛИЗ {len(items)} НОВОСТЕЙ → {len(clusters)} КЛАСТЕРОВ ===\n")
    for c in clusters:
        print(f"[Кластер #{c.cluster_id}]  размер={c.size}  "
              f"тональность={c.avg_sentiment:+.2f} ({c.sentiment_label})")
        print(f"    компания={c.company or '—'}  локация={c.location or '—'}  "
              f"отрасль={c.industry or '—'}")
        for m in c.members:
            print(f"      • {m.sentiment.score:+.2f} {m.sentiment.label:<14} {m.item.title}")
        print()

    print("=== НОВОСТНОЙ ФОН ПО КОМПАНИЯМ ===\n")
    for bg in company_backgrounds(clusters):
        print(f"  {bg.company:<14} фон={bg.avg_sentiment:+.2f} ({bg.sentiment_label})  "
              f"[+{bg.positive} /0 {bg.neutral} /−{bg.negative}]  статей={bg.articles}")

    if args.persist:
        _persist(items, clusters)
        print("\n[persist] результаты сохранены в БД.")


def _persist(items, clusters) -> None:
    from app.db.models import Article, Base, Cluster
    from app.db.session import SessionLocal, engine

    Base.metadata.create_all(bind=engine)
    by_index = {i: it for i, it in enumerate(items)}  # noqa: F841 - clarity
    with SessionLocal() as session:
        for c in clusters:
            db_cluster = Cluster(
                company=c.company, location=c.location, industry=c.industry,
                size=c.size, avg_sentiment=c.avg_sentiment,
            )
            session.add(db_cluster)
            session.flush()
            for m in c.members:
                session.add(Article(
                    external_id=m.item.external_id, url=m.item.url, source=m.item.source,
                    title=m.item.title, body=m.item.body, published_at=m.item.published_at,
                    company=m.attributes.company, location=m.attributes.location,
                    industry=m.attributes.industry, sentiment_score=m.sentiment.score,
                    sentiment_label=m.sentiment.label, cluster_id=db_cluster.id,
                ))
        session.commit()


if __name__ == "__main__":
    main()
