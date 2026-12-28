"""Hybrid content and implicit item-item recommender."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import EVENT_WEIGHTS


class HybridRecommender:
    def __init__(self, vectorizer: TfidfVectorizer, articles: list[dict[str, Any]],
                 interactions: list[dict[str, Any]], content_weight: float = 0.65):
        if not 0.0 <= content_weight <= 1.0:
            raise ValueError("content_weight must be between zero and one")
        self.vectorizer = vectorizer
        self.content_weight = content_weight
        self.articles: list[dict[str, Any]] = []
        self.item_index: dict[str, int] = {}
        self.item_vectors = sp.csr_matrix((0, len(vectorizer.vocabulary_)), dtype=np.float32)
        self._item_neighbors: dict[str, dict[str, float]] = defaultdict(dict)
        self.item_popularity: dict[str, float] = defaultdict(float)
        self.add_articles(articles)
        self.add_historical_interactions(interactions)

    def add_articles(self, articles: list[dict[str, Any]]) -> int:
        fresh = [a for a in articles if str(a["content_id"]) not in self.item_index]
        if not fresh:
            return 0
        texts = [(str(a.get("title") or "") + " " + str(a.get("text") or "")).strip() for a in fresh]
        vectors = self.vectorizer.transform(texts).tocsr().astype(np.float32)
        start = len(self.articles)
        self.item_vectors = sp.vstack([self.item_vectors, vectors], format="csr")
        for offset, article in enumerate(fresh):
            normalized = {**article, "content_id": str(article["content_id"])}
            self.item_index[normalized["content_id"]] = start + offset
            self.articles.append(normalized)
        return len(fresh)

    def add_historical_interactions(self, events: list[dict[str, Any]]) -> None:
        by_user: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for event in events:
            item = str(event["content_id"])
            if item in self.item_index:
                weight = EVENT_WEIGHTS.get(str(event["event_type"]).upper(), 0.0)
                by_user[str(event["user_id"])][item] += weight
                self.item_popularity[item] += weight
        if not by_user:
            return
        users = list(by_user)
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        for row, user_id in enumerate(users):
            for item_id, weight in by_user[user_id].items():
                rows.append(row)
                cols.append(self.item_index[item_id])
                values.append(float(np.log2(1.0 + weight)))
        user_items = sp.csr_matrix((values, (rows, cols)), shape=(len(users), len(self.articles)), dtype=np.float32)
        cooccurrence = (user_items.T @ user_items).tocsr()
        cooccurrence.setdiag(0)
        cooccurrence.eliminate_zeros()
        norms = np.sqrt(np.asarray(cooccurrence.multiply(cooccurrence).sum(axis=1)).ravel())
        inv = np.divide(1.0, norms, out=np.zeros_like(norms), where=norms > 0)
        similarity = sp.diags(inv) @ cooccurrence @ sp.diags(inv)
        self._item_neighbors = defaultdict(dict)
        for source_idx in range(similarity.shape[0]):
            start, end = similarity.indptr[source_idx], similarity.indptr[source_idx + 1]
            for target_idx, score in zip(similarity.indices[start:end], similarity.data[start:end]):
                if score > 0:
                    self._item_neighbors[str(self.articles[source_idx]["content_id"])][str(self.articles[target_idx]["content_id"])] = float(score)

    def recommend(self, user_id: str, events: list[dict[str, Any]], limit: int = 10) -> list[dict[str, Any]]:
        weights: dict[str, float] = defaultdict(float)
        for event in events:
            item_id = str(event["content_id"])
            weights[item_id] += EVENT_WEIGHTS.get(str(event["event_type"]).upper(), 0.0)
        seen = set(weights)
        profile: sp.csr_matrix | None = None
        rows, values = [], []
        for item_id, weight in weights.items():
            index = self.item_index.get(item_id)
            if index is not None and weight > 0:
                rows.append(index)
                values.append(np.log2(1 + weight))
        if rows:
            profile = normalize(sp.csr_matrix(values, dtype=np.float32) @ self.item_vectors[rows], norm="l2")
        content_scores = np.asarray((profile @ self.item_vectors.T).toarray()).ravel() if profile is not None else np.zeros(len(self.articles))
        collaborative: dict[str, float] = defaultdict(float)
        for item_id, weight in weights.items():
            for target, score in self._item_neighbors.get(item_id, {}).items():
                collaborative[target] += np.log2(1 + weight) * score
        max_collab = max(collaborative.values(), default=0.0)
        max_content = float(content_scores.max()) if content_scores.size else 0.0
        popularity_max = max(self.item_popularity.values(), default=0.0)
        fallback_to_popularity = not seen or (max_collab == 0.0 and max_content == 0.0)
        output = []
        for i, article in enumerate(self.articles):
            item_id = str(article["content_id"])
            if item_id in seen:
                continue
            c_score = float(content_scores[i] / max_content) if max_content > 0 else 0.0
            cf_score = float(collaborative.get(item_id, 0.0) / max_collab) if max_collab > 0 else 0.0
            popularity_score = self.item_popularity.get(item_id, 0.0) / popularity_max if popularity_max else 0.0
            score = popularity_score if fallback_to_popularity else self.content_weight * c_score + (1 - self.content_weight) * cf_score
            if fallback_to_popularity:
                reason = "popular_or_recent_fallback"
            elif cf_score > c_score:
                reason = "similar_users_or_items"
            else:
                reason = "similar_article_content"
            output.append({"content_id": item_id, "score": score, "reason": reason,
                           "title": article.get("title", ""), "url": article.get("url", ""), "lang": article.get("lang", "")})
        output.sort(key=lambda item: (-item["score"], item["content_id"]))
        return output[:limit]
