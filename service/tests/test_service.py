from datetime import datetime, timezone

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from recommendation.app import create_app
from recommendation.model import HybridRecommender


@pytest.fixture
def client(tmp_path):
    articles = [
        {"content_id": "a", "title": "python data science", "text": "machine learning data", "url": "a", "lang": "en"},
        {"content_id": "b", "title": "python learning", "text": "machine learning guide", "url": "b", "lang": "en"},
        {"content_id": "c", "title": "cooking recipes", "text": "food kitchen recipe", "url": "c", "lang": "en"},
    ]
    vectorizer = TfidfVectorizer().fit([a["title"] + " " + a["text"] for a in articles])
    events = [{"user_id": "u1", "content_id": "a", "event_type": "LIKE"}]
    model = HybridRecommender(vectorizer, articles, events)
    from recommendation.storage import EventStore
    store = EventStore(tmp_path / "events.db")
    for article in articles:
        store.upsert_article(article)
    artifact_path = tmp_path / "model.joblib"
    import joblib
    joblib.dump({"schema_version": 1, "model_version": "test", "model": model}, artifact_path)
    app = create_app(artifact_path, tmp_path / "events.db")
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_and_readiness(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").json["status"] == "ready"


def test_recommendation_excludes_consumed_items(client):
    response = client.get("/v1/recommendations/u1?limit=2")
    assert response.status_code == 200
    assert all(item["content_id"] != "a" for item in response.json["items"])


def test_event_ingestion_is_idempotent(client):
    payload = {"event_id": "evt-1", "user_id": "new-user", "content_id": "a", "event_type": "VIEW"}
    first = client.post("/v1/events", json=payload)
    second = client.post("/v1/events", json=payload)
    assert first.status_code == 201 and first.json["accepted"] is True
    assert second.status_code == 200 and second.json["duplicate"] is True


def test_new_article_is_indexed_and_can_receive_events(client):
    article = {"content_id": "d", "title": "new python tutorial", "text": "data learning"}
    assert client.post("/v1/articles", json=article).status_code == 201
    event = {"event_id": "evt-2", "user_id": "fresh", "content_id": "d", "event_type": "BOOKMARK"}
    assert client.post("/v1/events", json=event).status_code == 201


def test_invalid_event_and_limit_are_rejected(client):
    assert client.get("/v1/recommendations/u1?limit=1000").status_code == 400
    assert client.post("/v1/events", json={"event_id": "x", "user_id": "u", "content_id": "a", "event_type": "UNKNOWN"}).status_code == 400
