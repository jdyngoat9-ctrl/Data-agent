from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


def profile_csv(path: Path, *, max_rows: int, max_distinct_values: int) -> dict[str, Any]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    if not rows:
        return {"columns": [], "row_count": 0, "sample_rows": [], "sample_values": {}}

    columns = rows[0]
    data_rows = rows[1:]
    sample_values: dict[str, list[str]] = defaultdict(list)
    for row in data_rows[: max_rows * 8]:
        for index, column in enumerate(columns):
            if index >= len(row):
                continue
            value = row[index].strip()
            if value and value not in sample_values[column]:
                sample_values[column].append(value)
            if len(sample_values[column]) >= max_distinct_values:
                continue

    return {
        "columns": columns,
        "row_count": len(data_rows),
        "sample_rows": data_rows[:max_rows],
        "sample_values": dict(sample_values),
    }


def json_shape(value: Any, *, depth: int = 0, max_depth: int = 3) -> Any:
    if depth >= max_depth:
        return type(value).__name__
    if isinstance(value, dict):
        return {
            str(key): json_shape(item, depth=depth + 1, max_depth=max_depth)
            for key, item in list(value.items())[:20]
        }
    if isinstance(value, list):
        if not value:
            return []
        return [json_shape(value[0], depth=depth + 1, max_depth=max_depth)]
    return type(value).__name__


def profile_json(path: Path, *, max_chars: int) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    return {
        "shape": json_shape(payload),
        "preview": rendered[:max_chars],
        "truncated": len(rendered) > max_chars,
    }


def profile_excel(path: Path, *, max_rows: int, max_distinct_values: int) -> dict[str, Any]:
    workbook = pd.ExcelFile(path)
    sheets: list[dict[str, Any]] = []
    for sheet_name in workbook.sheet_names[:20]:
        frame = workbook.parse(sheet_name, nrows=max(max_rows * 8, max_rows + 1))
        sample_values: dict[str, list[str]] = {}
        for column in frame.columns:
            values = []
            for raw_value in frame[column].dropna().head(max_rows * 8).tolist():
                value = str(raw_value).strip()
                if value and value not in values:
                    values.append(value)
                if len(values) >= max_distinct_values:
                    break
            sample_values[str(column)] = values
        sheets.append(
            {
                "name": sheet_name,
                "columns": [str(column) for column in frame.columns],
                "sample_rows": frame.head(max_rows).astype(object).where(pd.notna(frame), "").values.tolist(),
                "sample_values": sample_values,
            }
        )
    return {"sheets": sheets}
