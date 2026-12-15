"""Project-wide settings and paths."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_DB_PATH = DATA_DIR / "wms.db"

# The demo dataset is anchored to a fixed date so every run (and the numbers in
# the README) is reproducible. Pass ``--end-date today`` to ``seed`` for a
# dataset that ends yesterday instead.
DEMO_END_DATE = date(2025, 7, 31)
DEMO_HISTORY_DAYS = 1095
DEMO_RANDOM_SEED = 2025

# Evaluation defaults: six 28-day rolling-origin folds (= the last 24 weeks).
BACKTEST_HORIZON_DAYS = 28
BACKTEST_FOLDS = 6

# Replenishment defaults.
SERVICE_LEVEL = 0.95
REVIEW_PERIOD_DAYS = 7


def database_url() -> str:
    """SQLAlchemy URL for the warehouse database.

    Override with the ``WMS_DATABASE_URL`` environment variable, e.g. to point
    at PostgreSQL: ``postgresql+psycopg://user:pass@localhost/wms``.
    """
    url = os.environ.get("WMS_DATABASE_URL")
    if url:
        return url
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"
