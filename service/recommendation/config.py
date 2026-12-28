"""Runtime configuration for the recommendation service."""

from pathlib import Path
import os


SERVICE_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_DIR = SERVICE_DIR.parent
DATA_DIR = Path(os.getenv("RECOMMENDER_DATA_DIR", REPOSITORY_DIR / "archive"))
ARTIFACT_PATH = Path(os.getenv("RECOMMENDER_ARTIFACT_PATH", SERVICE_DIR / "artifacts" / "model.joblib"))
DATABASE_PATH = Path(os.getenv("RECOMMENDER_DATABASE_PATH", SERVICE_DIR / "data" / "events.sqlite3"))
DEFAULT_LIMIT = int(os.getenv("RECOMMENDER_DEFAULT_LIMIT", "10"))
MAX_LIMIT = int(os.getenv("RECOMMENDER_MAX_LIMIT", "50"))
EVENT_WEIGHTS = {
    "VIEW": 1.0,
    "LIKE": 2.0,
    "BOOKMARK": 3.0,
    "FOLLOW": 4.0,
    "COMMENT CREATED": 5.0,
}
