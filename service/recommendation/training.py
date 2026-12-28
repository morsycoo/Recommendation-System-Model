"""Reproducible dataset loading, training, and temporal evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ARTIFACT_PATH, DATA_DIR, EVENT_WEIGHTS
from .model import HybridRecommender


def load_dataset(data_dir: str | Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data_dir = Path(data_dir)
    articles_df = pd.read_csv(data_dir / "shared_articles.csv").fillna("")
    if "eventType" in articles_df:
        articles_df = articles_df[articles_df.eventType == "CONTENT SHARED"]
    articles_df = articles_df.drop_duplicates("contentId", keep="last")
    articles = [{"content_id": str(row.contentId), "title": str(getattr(row, "title", "")),
                 "text": str(getattr(row, "text", "")), "url": str(getattr(row, "url", "")),
                 "lang": str(getattr(row, "lang", ""))} for row in articles_df.itertuples(index=False)]
    interactions_df = pd.read_csv(data_dir / "users_interactions.csv").fillna("")
    interactions_df = interactions_df[interactions_df.eventType.isin(EVENT_WEIGHTS)]
    interactions = [{"user_id": str(row.personId), "content_id": str(row.contentId),
                     "event_type": str(row.eventType), "occurred_at": str(getattr(row, "timestamp", ""))}
                    for row in interactions_df.itertuples(index=False)]
    return articles, interactions


def make_vectorizer(articles: list[dict[str, Any]]) -> TfidfVectorizer:
    docs = [(a.get("title", "") + " " + a.get("text", "")).strip() for a in articles]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=10000,
                                 stop_words=["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with", "de", "da", "do", "e", "em", "um", "uma", "para", "por", "que", "com"])
    vectorizer.fit(docs or ["empty article"])
    return vectorizer


def train(data_dir: str | Path = DATA_DIR, artifact_path: str | Path = ARTIFACT_PATH) -> dict[str, Any]:
    articles, interactions = load_dataset(data_dir)
    vectorizer = make_vectorizer(articles)
    model = HybridRecommender(vectorizer, articles, interactions)
    artifact = {"schema_version": 1, "model_version": "hybrid-1", "model": model,
                "metadata": {"article_count": len(articles), "event_count": len(interactions),
                             "vocabulary_size": len(vectorizer.vocabulary_), "data_dir": str(data_dir)}}
    artifact_path = Path(artifact_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path, compress=3)
    metadata_path = artifact_path.with_suffix(".json")
    metadata_path.write_text(json.dumps(artifact["metadata"], indent=2), encoding="utf-8")
    return artifact["metadata"]


def temporal_evaluate(data_dir: str | Path = DATA_DIR, k: int = 10) -> dict[str, float]:
    articles, interactions = load_dataset(data_dir)
    articles_by_id = {a["content_id"]: a for a in articles}
    dated = [e for e in interactions if e.get("occurred_at") not in (None, "", "nan")]
    if not dated:
        raise ValueError("Temporal evaluation needs interaction timestamps")
    cutoff = sorted(e["occurred_at"] for e in dated)[int(len(dated) * 0.8)]
    train_events = [e for e in dated if e["occurred_at"] < cutoff]
    test_events = [e for e in dated if e["occurred_at"] >= cutoff]
    train_items = {e["content_id"] for e in train_events}
    candidate_articles = [a for a in articles if a["content_id"] in train_items]
    model = HybridRecommender(make_vectorizer(articles), candidate_articles, train_events)
    history: dict[str, list[dict[str, Any]]] = {}
    relevant: dict[str, set[str]] = {}
    for event in train_events:
        history.setdefault(event["user_id"], []).append(event)
    for event in test_events:
        if event["content_id"] in model.item_index:
            relevant.setdefault(event["user_id"], set()).add(event["content_id"])
    hits = total = 0
    ndcg_sum = 0.0
    users = 0
    for user_id, targets in relevant.items():
        recs = model.recommend(user_id, history.get(user_id, []), k)
        rec_ids = [item["content_id"] for item in recs]
        hits += len(set(rec_ids) & targets)
        total += len(targets)
        dcg = sum(1 / __import__("math").log2(rank + 2) for rank, item_id in enumerate(rec_ids) if item_id in targets)
        ideal = sum(1 / __import__("math").log2(rank + 2) for rank in range(min(k, len(targets))))
        ndcg_sum += dcg / ideal if ideal else 0.0
        users += 1
    return {f"recall@{k}": hits / total if total else 0.0,
            f"ndcg@{k}": ndcg_sum / users if users else 0.0,
            "evaluated_users": float(users), "catalog_coverage": len(model.item_index) / len(articles) if articles else 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT_PATH)
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()
    result = train(args.data_dir, args.artifact) if args.command == "train" else temporal_evaluate(args.data_dir, args.k)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
