"""Backwards-compatible startup module for the versioned API."""

from recommendation.app import app


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
