from __future__ import annotations

from pathlib import Path
from typing import Any

from data_agent_baseline.tools.table_query import execute_table_query


def execute_duckdb_query(
    *,
    context_root: Path,
    files: list[str],
    sql: str,
    limit: int = 200,
) -> dict[str, Any]:
    return execute_table_query(context_root=context_root, files=files, sql=sql, limit=limit)
