from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def connect_read_only(path: Path) -> sqlite3.Connection:
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def profile_sqlite(path: Path, *, sample_rows: int) -> dict[str, Any]:
    tables: list[dict[str, Any]] = []
    with connect_read_only(path) as conn:
        table_rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()
        for (table_name,) in table_rows:
            columns = [
                {"name": row[1], "type": row[2], "not_null": bool(row[3]), "pk": bool(row[5])}
                for row in conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            ]
            count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
            cursor = conn.execute(f'SELECT * FROM "{table_name}" LIMIT ?', (sample_rows,))
            sample = [list(row) for row in cursor.fetchall()]
            tables.append(
                {
                    "name": table_name,
                    "columns": columns,
                    "row_count": count,
                    "sample_rows": sample,
                }
            )
    return {"tables": tables}
