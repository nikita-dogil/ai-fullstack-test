from app.schemas.news import Attributes, SentimentResult
from app.services.clustering import (
    Document,
    cluster_documents,
    cosine_similarity,
)


def _doc(i, title, body, company=None, industry=None, location=None, score=0.0):
    return Document(
        index=i,
        title=title,
        body=body,
        attributes=Attributes(company=company, industry=industry, location=location),
        sentiment=SentimentResult(score=score, label="neutral", confidence=0.5),
    )


def test_similar_articles_about_same_event_merge():
    docs = [
        _doc(0, "Газпром увеличил прибыль и установил рекорд по экспорту газа",
             "Прибыль газового гиганта выросла на фоне спроса", company="Газпром"),
        _doc(1, "Прибыль Газпрома достигла рекорда на фоне роста экспорта газа",
             "Выручка компании выросла, прибыль рекордная", company="Газпром"),
    ]
    clusters = cluster_documents(docs)
    assert len(clusters) == 1
    assert clusters[0].size == 2


def test_different_companies_do_not_merge():
    docs = [
        _doc(0, "Газпром увеличил прибыль", "рост экспорта газа", company="Газпром"),
        _doc(1, "Сбербанк снизил ставку по ипотеке", "рост кредитов", company="Сбербанк"),
    ]
    clusters = cluster_documents(docs)
    assert len(clusters) == 2


def test_same_company_different_events_split():
    docs = [
        _doc(0, "Сбербанк понизил ставку по ипотеке", "спрос на кредиты вырос", company="Сбербанк"),
        _doc(1, "Против Сбербанка подан крупный иск", "акции снизились на бирже", company="Сбербанк"),
    ]
    clusters = cluster_documents(docs, threshold=0.4)
    assert len(clusters) == 2


def test_cluster_avg_sentiment():
    docs = [
        _doc(0, "Авария Норникель", "утечка", company="Норникель", score=-0.8),
        _doc(1, "Норникель устраняет последствия аварии", "утечка на комбинате",
             company="Норникель", score=-0.6),
    ]
    clusters = cluster_documents(docs)
    assert clusters[0].avg_sentiment < 0


def test_cosine_similarity_bounds():
    assert cosine_similarity(["а", "б"], ["а", "б"]) > 0.9
    assert cosine_similarity(["а", "б"], ["в", "г"]) == 0.0


def test_size_property():
    members = cluster_documents([_doc(0, "Озон выручка выросла", "продажи", company="Озон")])
    assert members[0].size == 1
