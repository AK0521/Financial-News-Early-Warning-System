from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import SQLITE_DB_PATH
from src.db.postgres_store import PostgresRiskMonitorStore


def main() -> int:
    if not SQLITE_DB_PATH.exists():
        raise SystemExit(f"SQLite source not found: {SQLITE_DB_PATH}")
    store = PostgresRiskMonitorStore()
    counts = store.load_from_sqlite(SQLITE_DB_PATH)
    print(json.dumps(counts, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
