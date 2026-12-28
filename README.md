<div align="center">

# Article Recommendation System
### From DeskDrop research to a hybrid, event-driven article recommender

<p>
  <a href="https://github.com/morsycoo/Recommendation-System-Model"><img alt="Repository" src="https://img.shields.io/badge/Project-Article%20Recommender-102B3A?style=for-the-badge&logo=github&logoColor=white"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white">
  <img alt="Flask API" src="https://img.shields.io/badge/API-Flask-111111?style=for-the-badge&logo=flask&logoColor=white">
  <img alt="SQLite event store" src="https://img.shields.io/badge/Events-SQLite-07405E?style=for-the-badge&logo=sqlite&logoColor=white">
</p>
<p>
  <a href="#the-project">Project</a> ·
  <a href="#how-recommendations-work">Recommendation engine</a> ·
  <a href="#dataset--baseline-results">Dataset and results</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#run-it-locally">Run locally</a> ·
  <a href="#event-driven-api">Event API</a>
</p>
</div>

---

## The project

This project recommends articles from a user's reading and interaction history. It began as a content-based filtering experiment on the CI&T DeskDrop dataset and now includes a reusable training pipeline, a hybrid content/collaborative ranker, a temporal evaluation command, and a Flask API that accepts new articles and real interaction events.

The goal is practical: turn article text and lightweight behavior signals into a ranked list that can keep adapting as a client sends events. The training snapshot is historical; the API's SQLite store is the integration point for new catalog items and user activity.

### At a glance

| | Project detail |
|---|---|
| **Recommendation task** | Rank articles a user is likely to find relevant, while excluding articles already seen |
| **Content signal** | TF-IDF vectors from article titles and body text |
| **Behavior signal** | Weighted implicit events: views, likes, bookmarks, follows, and comments |
| **Collaborative signal** | Item-to-item similarity estimated from shared user interactions |
| **Cold-start fallback** | Historical interaction popularity when a user has no event history |
| **Training data** | DeskDrop `shared_articles.csv` and `users_interactions.csv` |
| **Serving** | Flask JSON API with recommendation, article-registration, and event-ingestion routes |
| **Live state** | SQLite catalog and event log; new article text is indexed in the current process |
| **Model artifact** | Versioned `joblib` artifact generated locally; it is not committed to Git |
| **Current milestone** | Ready for a client to connect to the event and article endpoints; no client is connected yet |

---

## Why this project matters

A content-only recommender can handle a new article as soon as its text is available, but it cannot learn from patterns shared across users. A collaborative-only recommender can use those shared patterns, but struggles when a user or article is new. This project combines both signals and keeps a popularity fallback for users without history.

The repository also moves the work beyond a single notebook: training, evaluation, serving, article updates, and event persistence have distinct code paths, so each piece can be run and inspected independently.

---

## How recommendations work

### 1. Represent article content

The trainer combines each article's title and body, then fits a `TfidfVectorizer` with word unigrams and bigrams. The fitted vocabulary is saved with the model so the service can transform a new article without changing the existing vector dimensions.

### 2. Turn behavior into preference

Events carry different strengths: `VIEW = 1`, `LIKE = 2`, `BOOKMARK = 3`, `FOLLOW = 4`, and `COMMENT CREATED = 5`. Repeated events for the same user/article are accumulated and smoothed with a base-2 logarithm.

### 3. Score content and collaborative neighbors

The content score is cosine similarity between the user's weighted article profile and each article vector. The collaborative score aggregates item-to-item similarities learned from users' historical interactions. Each signal is normalized before blending:

```text
hybrid_score = 0.65 × content_score + 0.35 × collaborative_score
```

The current implementation uses a fixed `content_weight` of `0.65`. Articles in the user's event history are removed from the result. If the user has no usable history, recommendations fall back to historical popularity.

### 4. Accept new activity

`POST /v1/articles` stores and indexes article metadata and text. `POST /v1/events` stores a uniquely identified event in SQLite. Recommendation requests read that user's persisted events, so new activity can affect the user's content profile without waiting for a full training run.

---

## Dataset & baseline results

The repository includes the DeskDrop CSV snapshot under [`archive/`](archive/). The original notebook reports 3,047 shared articles, 72,312 interaction records, and 1,895 distinct users across the dataset period.

### Original notebook baseline

| Model and evaluation | Recall@5 | Recall@10 | Candidate setup |
|---|---:|---:|---|
| Original content-based TF-IDF model | **16.31%** | **26.12%** | Each held-out positive was ranked against 100 sampled non-interacted articles |

These are the values reported by the original notebook. They are **sampled-negative results**, not full-catalog ranking metrics, and are not directly comparable to the newer temporal evaluator.

### Current hybrid evaluation

The new pipeline provides a chronological holdout evaluation through `python -m service.recommendation.training evaluate --k 10`. It reports Recall@K, NDCG@K, evaluated users, and catalog coverage using future events as the test set. **A result for this hybrid pipeline has not been recorded yet**, so the baseline above is shown separately rather than implying an unmeasured improvement.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline[Training and evaluation]
        CSV[DeskDrop articles + interactions] --> PREP[Load, clean, and weight events]
        PREP --> TFIDF[TF-IDF article vectors]
        PREP --> COOC[User-item interactions]
        TFIDF --> CONTENT[Content profiles and cosine scores]
        COOC --> CF[Collaborative item-item scores]
        CONTENT --> BLEND[Normalize and blend]
        CF --> BLEND
        BLEND --> ART[Versioned joblib model artifact]
    end

    subgraph Online[Serving and live updates]
        CLIENT[Application or event source] --> API[Flask recommendation API]
        API --> STORE[(SQLite articles and events)]
        ART --> MODEL[Loaded hybrid model]
        STORE --> MODEL
        API --> MODEL
        MODEL --> API --> CLIENT
        NEW[New article text] --> API
        API -->|Transform with saved vocabulary| MODEL
    end
```

### Request flow

1. The client requests `GET /v1/recommendations/<user_id>` with an optional result limit.
2. The API reads that user's event history from SQLite.
3. The model builds a weighted profile and scores unseen articles with content and collaborative signals.
4. The API returns ranked article metadata, a score, and a short reason code.

New article text is transformed by the saved vectorizer. Terms that were absent from its fitted vocabulary are not represented until the next training run.

---

## Run it locally

### Requirements

- Python 3.12
- pip
- The checked-in DeskDrop CSV files in `archive/`

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate
pip install -r service/requirements.txt
```

### Train and evaluate

```bash
# Train the hybrid model and write service/artifacts/model.joblib
python -m service.recommendation.training train

# Evaluate on the latest 20% of interactions by timestamp
python -m service.recommendation.training evaluate --k 10
```

The trainer also writes a JSON metadata sidecar. Artifacts and the live SQLite database are ignored by Git. The service returns `503` from `/ready` until a compatible trained artifact exists.

### Bootstrap the historical events and start the API

```bash
cd service
python -m recommendation.bootstrap
python recommender_system_service.py
```

The historical CSV snapshot is loaded into the local SQLite database. The API is available at `http://127.0.0.1:5000`.

### Run automated checks

```bash
cd service
python -m pytest
```

---

## Event-driven API

### Health and readiness

```http
GET /health
GET /ready
```

`/health` reports that the process is responsive. `/ready` also verifies that a model artifact loaded successfully.

### Get recommendations

```bash
curl "http://127.0.0.1:5000/v1/recommendations/3609194402293569455?limit=10"
```

Example response shape:

```json
{
  "user_id": "3609194402293569455",
  "model_version": "hybrid-1",
  "items": [
    {
      "content_id": "123456789",
      "score": 0.82,
      "reason": "similar_article_content",
      "title": "Example article title",
      "url": "https://example.org/article",
      "lang": "en"
    }
  ]
}
```

IDs and scores above are illustrative; actual output depends on the trained artifact and the current event store.

### Register a new article

```bash
curl -X POST "http://127.0.0.1:5000/v1/articles" \
  -H "Content-Type: application/json" \
  -d '{
    "content_id": "article-2026-001",
    "title": "A new article about data systems",
    "text": "Article body text goes here.",
    "url": "https://example.org/article-2026-001",
    "lang": "en"
  }'
```

### Ingest a user event

```bash
curl -X POST "http://127.0.0.1:5000/v1/events" \
  -H "Content-Type: application/json" \
  -d '{
    "event_id": "source-event-unique-id",
    "user_id": "user-123",
    "content_id": "article-2026-001",
    "event_type": "VIEW",
    "occurred_at": "2026-11-10T12:30:00Z"
  }'
```

Supported event types: `VIEW`, `LIKE`, `BOOKMARK`, `FOLLOW`, and `COMMENT CREATED`. `event_id` is the idempotency key: sending the same ID again will not duplicate the event. `occurred_at` is optional and defaults to current UTC time. Register an article before sending its events.

---

## Repository structure

```text
Recommendation-System-Model/
├── archive/
│   ├── shared_articles.csv             # DeskDrop article snapshot
│   └── users_interactions.csv          # Historical user events
├── notebook/
│   └── Recommendation systems model.ipynb  # Original EDA and baseline experiment
├── service/
│   ├── recommendation/
│   │   ├── app.py                      # Flask routes and application setup
│   │   ├── bootstrap.py                # Import CSV snapshot into SQLite
│   │   ├── config.py                   # Paths, event weights, and limits
│   │   ├── model.py                    # Hybrid content + collaborative ranker
│   │   ├── storage.py                  # SQLite catalog and event store
│   │   └── training.py                 # Data loading, training, temporal evaluation
│   ├── tests/
│   │   └── test_service.py             # API and event-flow tests
│   ├── content_based_recommender.py    # Compatibility facade for old imports
│   ├── recommender_system_service.py   # Service startup entrypoint
│   ├── requirements.txt
│   └── Dockerfile
├── .gitignore
└── README.md
```

The original serialized `.p` files are retained as historical repository artifacts. The current service reads `service/artifacts/model.joblib`; it does not load the old pickle set.

---

## Docker

Build from the repository root so both `service/` and `archive/` are in the Docker context:

```bash
docker build -f service/Dockerfile -t article-recommender .
docker run --rm -p 5000:5000 article-recommender
```

Train the model before building the image or mount a trusted artifact at `RECOMMENDER_ARTIFACT_PATH`. The API will report not-ready until a valid artifact is available.

---

## Engineering notes and current limits

- The original Recall values come from the notebook's sampled-negative method. The current chronological evaluator has not yet produced a committed result.
- SQLite and in-process article indexing are intended for a single-process pilot. Multi-worker deployments need shared state and coordinated model refresh.
- The API has no authentication. Keep it on a trusted local or internal network until access control is added.
- New articles are transformed with the existing vocabulary. New terms require a retraining run before they can contribute to text similarity.
- New events update a user's online content profile immediately. The collaborative item-neighbor matrix is learned from historical training events and is refreshed when the model is retrained.
- The repository contains no connected product client or live production event source yet; the API is the integration boundary for that next step.

---

<p align="center">
  <sub>Built as a hands-on recommender systems project: data → features → ranking → evaluation → serving → live events.</sub>
</p>
