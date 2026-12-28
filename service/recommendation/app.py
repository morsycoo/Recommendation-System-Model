"""HTTP API with online event ingestion and incremental article registration."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
import logging

import joblib
from flask import Flask, jsonify, request

from .config import ARTIFACT_PATH, DATABASE_PATH, DEFAULT_LIMIT, MAX_LIMIT, EVENT_WEIGHTS
from .model import HybridRecommender
from .storage import EventStore

logger = logging.getLogger(__name__)


def create_app(artifact_path: str | Path = ARTIFACT_PATH, database_path: str | Path = DATABASE_PATH) -> Flask:
    app = Flask(__name__)
    store = EventStore(database_path)
    lock = RLock()
    app.config["RECOMMENDER"] = None
    app.config["STORE"] = store
    app.config["MODEL_LOCK"] = lock

    try:
        artifact = joblib.load(artifact_path)
        if artifact.get("schema_version") != 1 or not isinstance(artifact.get("model"), HybridRecommender):
            raise ValueError("Unsupported model artifact schema")
        model: HybridRecommender = artifact["model"]
        model.add_articles(store.articles())
        app.config["RECOMMENDER"] = model
        app.config["MODEL_VERSION"] = artifact.get("model_version", "unknown")
    except FileNotFoundError:
        logger.warning("Model artifact missing at %s; run python -m recommendation.training train", artifact_path)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/ready")
    def ready():
        if app.config["RECOMMENDER"] is None:
            return jsonify({"status": "not_ready", "detail": "Train a model before starting recommendations."}), 503
        return jsonify({"status": "ready", "model_version": app.config["MODEL_VERSION"],
                        "article_count": len(app.config["RECOMMENDER"].articles)})

    @app.get("/v1/recommendations/<user_id>")
    def recommendations(user_id: str):
        recommender: HybridRecommender | None = app.config["RECOMMENDER"]
        if recommender is None:
            return jsonify({"error": "model_not_ready", "message": "Train a model first."}), 503
        raw_limit = request.args.get("limit", DEFAULT_LIMIT, type=int)
        if raw_limit is None or not 1 <= raw_limit <= MAX_LIMIT:
            return jsonify({"error": "invalid_limit", "message": f"limit must be between 1 and {MAX_LIMIT}."}), 400
        events = store.user_events(user_id)
        with lock:
            results = recommender.recommend(user_id, events, raw_limit)
        return jsonify({"user_id": user_id, "model_version": app.config["MODEL_VERSION"], "items": results})

    @app.post("/v1/events")
    def ingest_event():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "invalid_json", "message": "Send a JSON object."}), 400
        required = ("event_id", "user_id", "content_id", "event_type")
        missing = [field for field in required if payload.get(field) in (None, "")]
        if missing:
            return jsonify({"error": "missing_fields", "fields": missing}), 400
        event_type = str(payload["event_type"]).upper()
        if event_type not in EVENT_WEIGHTS:
            return jsonify({"error": "unsupported_event_type", "allowed": sorted(EVENT_WEIGHTS)}), 400
        content_id = str(payload["content_id"])
        if not store.has_article(content_id):
            return jsonify({"error": "unknown_article", "content_id": content_id,
                            "message": "Register the article before ingesting its events."}), 404
        occurred_at = payload.get("occurred_at") or datetime.now(timezone.utc).isoformat()
        try:
            datetime.fromisoformat(str(occurred_at).replace("Z", "+00:00"))
        except ValueError:
            return jsonify({"error": "invalid_timestamp"}), 400
        inserted = store.insert_event({"event_id": str(payload["event_id"]), "user_id": str(payload["user_id"]),
                                       "content_id": content_id, "event_type": event_type,
                                       "occurred_at": str(occurred_at)})
        return jsonify({"accepted": inserted, "duplicate": not inserted, "event_id": str(payload["event_id"])}), 201 if inserted else 200

    @app.post("/v1/articles")
    def register_article():
        payload: Any = request.get_json(silent=True)
        if not isinstance(payload, dict) or payload.get("content_id") in (None, ""):
            return jsonify({"error": "content_id_required"}), 400
        article = {"content_id": str(payload["content_id"]), "title": str(payload.get("title", "")),
                   "text": str(payload.get("text", "")), "url": str(payload.get("url", "")),
                   "lang": str(payload.get("lang", ""))}
        if not (article["title"].strip() or article["text"].strip()):
            return jsonify({"error": "article_text_required"}), 400
        store.upsert_article(article)
        recommender: HybridRecommender | None = app.config["RECOMMENDER"]
        if recommender is not None:
            with lock:
                recommender.add_articles([article])
        return jsonify({"accepted": True, "content_id": article["content_id"],
                        "model_indexed": recommender is not None}), 201

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
