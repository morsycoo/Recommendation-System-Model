# Article Recommendation Service

This repository contains a reproducible hybrid article recommender for the CI&T DeskDrop snapshot, with a small HTTP service that accepts new articles and user events.

## Current system

- TF-IDF article vectors built from titles and text.
- User profiles formed from weighted implicit events: VIEW, LIKE, BOOKMARK, FOLLOW, and COMMENT CREATED.
- Collaborative item-to-item signal from shared interactions, blended with content similarity.
- Temporal holdout evaluation reporting Recall@K, NDCG@K, evaluated users, and catalog coverage.
- Flask JSON API with idempotent event ingestion, article registration, and health/readiness routes.
- SQLite persistence for the live article catalog and event feed. The model loads once per process; new articles are transformed into the trained vocabulary immediately.

The CSV files in archive/ are the historical bootstrap snapshot, not a live feed. New activity can be sent to POST /v1/events; new catalog entries can be sent to POST /v1/articles.

## Setup

Python 3.12 is the supported container/runtime version. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r service/requirements.txt
```

Train and evaluate from the repository root:

```bash
python -m service.recommendation.training train
python -m service.recommendation.training evaluate --k 10
```

Artifacts are written under service/artifacts/ and ignored by Git. Bootstrap the historical snapshot into SQLite and start the API from service/:

```bash
python -m recommendation.bootstrap
python recommender_system_service.py
```

The service listens on port 5000. Check GET /health and GET /ready.

## API

### Get recommendations

```http
GET /v1/recommendations/3609194402293569455?limit=10
```

Returns JSON with user_id, model_version, and items. Each item includes content_id, title, URL, language, score, and a concise reason code. Previously interacted items are excluded. New users receive a popularity fallback until they generate events.

### Register an article

```http
POST /v1/articles
Content-Type: application/json

{
  "content_id": "article-2026-001",
  "title": "A new article about data systems",
  "text": "Article body text goes here.",
  "url": "https://example.org/article-2026-001",
  "lang": "en"
}
```

### Ingest an event

```http
POST /v1/events
Content-Type: application/json

{
  "event_id": "source-event-unique-id",
  "user_id": "user-123",
  "content_id": "article-2026-001",
  "event_type": "VIEW",
  "occurred_at": "2026-11-10T12:30:00Z"
}
```

The event_id is an idempotency key. occurred_at is optional and defaults to UTC now. Register an article before sending its events. Supported event types match the list above.

## Training and evaluation

The reusable pipeline is in service/recommendation/. It uses configurable data and artifact paths, and evaluates against the latest 20% of events by timestamp. It only scores articles available in the training catalog; catalog coverage makes that limitation visible. These temporal metrics are not directly comparable to the previous sampled-negative Recall figures.

Run checks from service/ with `python -m pytest`.

## Docker

Build from the repository root so archive/ and service/ are available:

```bash
docker build -f service/Dockerfile -t article-recommender .
docker run --rm -p 5000:5000 article-recommender
```

Train the model before building or mount a trusted artifact at RECOMMENDER_ARTIFACT_PATH. The service reports not-ready until a valid artifact exists.

## Data flow boundary

This milestone supports actual client event ingestion: SQLite persists events and article metadata; new articles are added to the current process's vector index; recommendations use persisted event history. The included DeskDrop data remains a historical snapshot. Connecting a production application, authentication, multi-instance propagation, scheduled retraining, online experiments, or cloud deployment needs a real event source and deployment settings.

The API currently has no authentication. Keep it on a trusted internal network. SQLite and in-process indexing are suitable for a single-process pilot; use shared storage and coordinated model refresh before running multiple workers or replicas.

## Layout

```text
archive/                       Historical DeskDrop CSV snapshot
notebook/                      Original exploratory notebook
service/recommendation/        Training, model, storage, and API package
service/tests/                 API and event-flow checks
```

See DEVELOPMENT_PLAN.md for the broader roadmap and phase boundaries.
