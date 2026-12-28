"""Compatibility facade for callers of the original recommender class.

New applications should use the versioned routes from
``recommendation.app``. This facade reads the new joblib artifact and event
store instead of loading the old, incomplete pickle collection.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import pandas as pd

from recommendation.config import ARTIFACT_PATH, DATABASE_PATH
from recommendation.storage import EventStore


class ContentBasedRecommender:
    MODEL_NAME = "Hybrid-Content-Collaborative"

    def __init__(self, items_df=None, artifact_path: str | Path = ARTIFACT_PATH,
                 database_path: str | Path = DATABASE_PATH):
        artifact = joblib.load(artifact_path)
        if artifact.get("schema_version") != 1:
            raise ValueError("Unsupported model artifact schema")
        self.model = artifact["model"]
        self.items_df = items_df
        self.store = EventStore(database_path)

    def get_model_name(self):
        return self.MODEL_NAME

    def recommend_items(self, user_id, items_to_ignore=None, topn=15, verbose=False):
        ignored = {str(item) for item in (items_to_ignore or [])}
        events = self.store.user_events(str(user_id))
        candidates = self.model.recommend(str(user_id), events, min(len(self.model.articles), topn + len(ignored)))
        rows = [item for item in candidates if item["content_id"] not in ignored][:topn]
        result = pd.DataFrame(rows).rename(columns={"content_id": "contentId", "score": "recStrength"})
        if verbose:
            if self.items_df is None:
                raise ValueError("items_df is required in verbose mode")
            result = result.merge(self.items_df, how="left", on="contentId", suffixes=("", "_metadata"))
        return result
