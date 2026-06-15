from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_sentiment_endpoint():
    r = client.post("/sentiment", json={"text": "Компания установила рекорд по прибыли"})
    assert r.status_code == 200
    assert r.json()["score"] > 0


def test_analyze_endpoint_clusters():
    payload = {
        "items": [
            {"title": "Газпром увеличил прибыль", "body": "рекорд по экспорту газа"},
            {"title": "Прибыль Газпрома достигла рекорда", "body": "экспорт газа вырос"},
            {"title": "Авария на комбинате Норникеля", "body": "утечка в Норильске"},
        ]
    }
    r = client.post("/analyze", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 3
    assert len(body["clusters"]) >= 2
