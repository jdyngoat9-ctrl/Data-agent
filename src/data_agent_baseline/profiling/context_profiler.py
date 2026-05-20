from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.profiling.db_profile import profile_sqlite
from data_agent_baseline.profiling.table_profile import profile_csv, profile_excel, profile_json

TEXT_SUFFIXES = {".md", ".txt", ".csv.txt", ".json.txt"}
SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
EXCEL_SUFFIXES = {".xls", ".xlsx", ".xlsm"}
_PROFILE_CACHE: dict[str, dict[str, Any]] = {}


def _relative_path(task: PublicTask, path: Path) -> str:
    return path.relative_to(task.context_dir).as_posix()


def _list_context_tree(task: PublicTask, *, max_depth: int = 4) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    def walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        for child in sorted(path.iterdir(), key=lambda item: (item.is_file(), item.name)):
            rel_path = child.relative_to(task.context_dir).as_posix()
            entries.append(
                {
                    "path": rel_path,
                    "kind": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
            if child.is_dir():
                walk(child, depth + 1)

    walk(task.context_dir, 1)
    return {"root": str(task.context_dir), "entries": entries}


def _read_text(path: Path, max_chars: int) -> tuple[str, bool]:
    text = path.read_text(errors="replace")
    return text[:max_chars], len(text) > max_chars


def _file_kind_counts(files: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in files:
        kind = str(entry.get("kind", "unknown"))
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def _route_hints(files: list[dict[str, Any]]) -> list[str]:
    counts = _file_kind_counts(files)
    hints: list[str] = []
    if counts.get("sqlite", 0) > 0:
        hints.append("Use execute_context_sql for .db/.sqlite files after inspecting schema.")
    if counts.get("csv", 0) + counts.get("json", 0) >= 2:
        hints.append("Prefer execute_duckdb for joins, filtering, aggregation, and sorting across CSV/JSON files.")
    if counts.get("excel", 0) > 0:
        hints.append("Prefer execute_pandas for Excel parsing, reshaping, and mixed-type cleaning.")
    if counts.get("text", 0) > 0:
        hints.append("For long text or markdown, use retrieve_context or search_doc before full document reads.")
    if counts.get("csv", 0) + counts.get("json", 0) + counts.get("excel", 0) == 1 and counts.get("sqlite", 0) == 0:
        hints.append("Single structured-file tasks often reduce to targeted filtering, grouping, or sorting.")
    return hints


def _primary_route(file_kind_counts: dict[str, int]) -> str:
    if file_kind_counts.get("sqlite", 0) > 0:
        return "sqlite_query"
    if file_kind_counts.get("excel", 0) > 0:
        return "pandas"
    if file_kind_counts.get("text", 0) > 0 and file_kind_counts.get("csv", 0) + file_kind_counts.get("json", 0) == 0:
        return "document_lookup"
    if file_kind_counts.get("csv", 0) + file_kind_counts.get("json", 0) >= 2:
        return "multi_file_join"
    if file_kind_counts.get("csv", 0) + file_kind_counts.get("json", 0) == 1:
        return "table_query"
    return "mixed"


def _profile_cache_key(
    task: PublicTask,
    *,
    max_csv_rows: int,
    max_doc_chars: int,
    max_json_chars: int,
    max_distinct_values: int,
) -> str:
    fingerprint_parts: list[str] = []
    for path in sorted(task.context_dir.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        fingerprint_parts.append(
            f"{path.relative_to(task.context_dir).as_posix()}:{stat.st_mtime_ns}:{stat.st_size}"
        )
    digest = hashlib.sha256("\n".join(fingerprint_parts).encode("utf-8")).hexdigest()
    return "|".join(
        [
            task.task_id,
            str(max_csv_rows),
            str(max_doc_chars),
            str(max_json_chars),
            str(max_distinct_values),
            digest,
        ]
    )


def profile_context(
    task: PublicTask,
    *,
    max_csv_rows: int = 5,
    max_doc_chars: int = 1200,
    max_json_chars: int = 1200,
    max_distinct_values: int = 4,
) -> dict[str, Any]:
    cache_key = _profile_cache_key(
        task,
        max_csv_rows=max_csv_rows,
        max_doc_chars=max_doc_chars,
        max_json_chars=max_json_chars,
        max_distinct_values=max_distinct_values,
    )
    cached = _PROFILE_CACHE.get(cache_key)
    if cached is not None:
        return json.loads(json.dumps(cached))

    files: list[dict[str, Any]] = []
    for path in sorted(task.context_dir.rglob("*")):
        if not path.is_file():
            continue
        rel_path = _relative_path(task, path)
        suffix = path.suffix.lower()
        entry: dict[str, Any] = {
            "path": rel_path,
            "size_bytes": path.stat().st_size,
            "kind": "unknown",
        }
        try:
            if suffix == ".csv":
                entry["kind"] = "csv"
                entry["profile"] = profile_csv(
                    path,
                    max_rows=max_csv_rows,
                    max_distinct_values=max_distinct_values,
                )
            elif suffix == ".json":
                entry["kind"] = "json"
                entry["profile"] = profile_json(path, max_chars=max_json_chars)
            elif suffix in EXCEL_SUFFIXES:
                entry["kind"] = "excel"
                entry["profile"] = profile_excel(
                    path,
                    max_rows=max_csv_rows,
                    max_distinct_values=max_distinct_values,
                )
            elif suffix in SQLITE_SUFFIXES:
                entry["kind"] = "sqlite"
                entry["profile"] = profile_sqlite(path, sample_rows=max_csv_rows)
            elif suffix in TEXT_SUFFIXES or path.name.lower() == "knowledge.md":
                entry["kind"] = "text"
                preview, truncated = _read_text(path, max_doc_chars)
                entry["profile"] = {"preview": preview, "truncated": truncated}
            else:
                entry["kind"] = "file"
        except Exception as exc:  # noqa: BLE001
            entry["profile_error"] = str(exc)
        files.append(entry)

    result = {
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "question": task.question,
        "tree": _list_context_tree(task),
        "files": files,
        "file_kind_counts": _file_kind_counts(files),
        "primary_route": _primary_route(_file_kind_counts(files)),
        "route_hints": _route_hints(files),
    }
    _PROFILE_CACHE[cache_key] = result
    return json.loads(json.dumps(result))


def profile_context_light(task: PublicTask) -> dict[str, Any]:
    return profile_context(
        task,
        max_csv_rows=2,
        max_doc_chars=400,
        max_json_chars=500,
        max_distinct_values=3,
    )
