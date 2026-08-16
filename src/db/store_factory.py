from __future__ import annotations

import os

from src.config import SQLITE_DB_PATH
from src.db.postgres_store import PostgresRiskMonitorStore
from src.db.sqlite_store import RiskMonitorStore


def create_store():
    backend = os.environ.get("DB_BACKEND", "postgres").lower()
    if backend == "sqlite":
        return RiskMonitorStore(SQLITE_DB_PATH)
    return PostgresRiskMonitorStore()
