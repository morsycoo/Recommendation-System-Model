"""Small SQLite event and catalog store used by the demo service."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class EventStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS articles (
                    content_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    lang TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    occurred_at TEXT NOT NULL,
                    received_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(content_id) REFERENCES articles(content_id)
                );
                CREATE INDEX IF NOT EXISTS ix_events_user_time ON events(user_id, occurred_at);
                CREATE INDEX IF NOT EXISTS ix_events_item ON events(content_id);
                """
            )

    def upsert_article(self, article: dict[str, Any]) -> None:
        with self.connect() as db:
            db.execute(
                """INSERT INTO articles(content_id,title,text,url,lang) VALUES(?,?,?,?,?)
                   ON CONFLICT(content_id) DO UPDATE SET title=excluded.title,
                   text=excluded.text,url=excluded.url,lang=excluded.lang""",
                (str(article["content_id"]), article.get("title", ""), article.get("text", ""),
                 article.get("url", ""), article.get("lang", "")),
            )

    def insert_event(self, event: dict[str, Any]) -> bool:
        with self.connect() as db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO events(event_id,user_id,content_id,event_type,occurred_at)
                   VALUES(?,?,?,?,?)""",
                (event["event_id"], str(event["user_id"]), str(event["content_id"]),
                 event["event_type"], event["occurred_at"]),
            )
            return cursor.rowcount == 1

    def user_events(self, user_id: str) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT content_id,event_type,occurred_at FROM events WHERE user_id=? ORDER BY occurred_at",
                (str(user_id),),
            ).fetchall()
        return [dict(row) for row in rows]

    def articles(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute("SELECT content_id,title,text,url,lang FROM articles ORDER BY content_id").fetchall()
        return [dict(row) for row in rows]

    def has_article(self, content_id: str) -> bool:
        with self.connect() as db:
            return db.execute("SELECT 1 FROM articles WHERE content_id=?", (str(content_id),)).fetchone() is not None

    def article_count(self) -> int:
        with self.connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM articles").fetchone()[0])
