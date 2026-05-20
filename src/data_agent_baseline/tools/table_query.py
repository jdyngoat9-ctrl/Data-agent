from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def _safe_table_name(path: str) -> str:
    stem = Path(path).stem.lower()
    normalized = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    if not normalized:
        normalized = "table"
    if normalized[0].isdigit():
        normalized = f"t_{normalized}"
    return normalized


def _dedupe_table_name(name: str, used_names: set[str]) -> str:
    if name not in used_names:
        used_names.add(name)
        return name
    index = 2
    while f"{name}_{index}" in used_names:
        index += 1
    deduped = f"{name}_{index}"
    used_names.add(deduped)
    return deduped


def _register_file(conn: duckdb.DuckDBPyConnection, context_root: Path, rel_path: str, table_name: str) -> dict[str, Any]:
    path = (context_root / rel_path).resolve()
    root = context_root.resolve()
    if root not in path.parents and path != root:
        raise ValueError(f"Path escapes context dir: {rel_path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing context asset: {rel_path}")

    suffix = path.suffix.lower()
    path_sql = str(path).replace("'", "''")
    if suffix == ".csv":
        conn.execute(f"CREATE VIEW {table_name} AS SELECT * FROM read_csv_auto('{path_sql}')")
    elif suffix == ".json":
        payload = json.loads(path.read_text())
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            conn.register(f"_{table_name}_records", pd.DataFrame(payload["records"]))
            conn.execute(f"CREATE VIEW {table_name} AS SELECT * FROM _{table_name}_records")
        else:
            conn.execute(f"CREATE VIEW {table_name} AS SELECT * FROM read_json_auto('{path_sql}')")
    elif suffix in {".db", ".sqlite", ".sqlite3"}:
        raise ValueError(
            "SQLite/DB files should be queried with execute_context_sql to avoid DuckDB "
            "extension loading during offline evaluation."
        )
    else:
        raise ValueError(f"Unsupported table query file type: {rel_path}")

    columns = [
        {"name": row[1], "type": row[2]}
        for row in conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    ]
    return {
        "path": rel_path,
        "kind": suffix.removeprefix("."),
        "table_name": table_name,
        "columns": columns,
    }


def execute_table_query(
    *,
    context_root: Path,
    files: list[str],
    sql: str,
    limit: int = 200,
) -> dict[str, Any]:
    normalized_sql = sql.lstrip().lower()
    if not normalized_sql.startswith(("select", "with")):
        raise ValueError("Only SELECT/WITH table queries are allowed.")
    if not files:
        raise ValueError("files must contain at least one CSV, JSON, or SQLite/DB file.")

    used_names: set[str] = set()
    with duckdb.connect(database=":memory:") as conn:
        registered = []
        for rel_path in files:
            table_name = _dedupe_table_name(_safe_table_name(rel_path), used_names)
            registered.append(_register_file(conn, context_root, rel_path, table_name))

        limited_sql = f"SELECT * FROM ({sql}) AS q LIMIT {int(limit) + 1}"
        cursor = conn.execute(limited_sql)
        columns = [item[0] for item in cursor.description or []]
        rows = cursor.fetchall()

    truncated = len(rows) > limit
    return {
        "registered_tables": registered,
        "columns": columns,
        "rows": [list(row) for row in rows[:limit]],
        "row_count": min(len(rows), limit),
        "truncated": truncated,
    }
