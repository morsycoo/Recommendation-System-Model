"""Load the checked-in DeskDrop snapshot into the local event store."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from .config import DATA_DIR, DATABASE_PATH
from .storage import EventStore
from .training import load_dataset


def bootstrap() -> dict[str, int]:
    articles, events = load_dataset(DATA_DIR)
    store = EventStore(DATABASE_PATH)
    article_ids = {article["content_id"] for article in articles}
    for article in articles:
        store.upsert_article(article)
    inserted = 0
    for index, event in enumerate(events):
        if event["content_id"] not in article_ids:
            continue
        timestamp = str(event.get("occurred_at") or datetime.now(timezone.utc).isoformat())
        event_id = hashlib.sha256(f"deskdrop:{index}:{event['user_id']}:{event['content_id']}:{timestamp}:{event['event_type']}".encode()).hexdigest()
        inserted += store.insert_event({**event, "event_id": event_id, "occurred_at": timestamp})
    return {"articles": len(articles), "events_read": len(events), "events_inserted": inserted}


if __name__ == "__main__":
    import json
    print(json.dumps(bootstrap(), indent=2))
