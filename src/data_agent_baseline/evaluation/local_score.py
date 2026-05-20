from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from data_agent_baseline.evaluation.normalize import normalize_cell

DEFAULT_EXTRA_COLUMN_PENALTY = 0.2


@dataclass(frozen=True, slots=True)
class CsvTable:
    path: Path
    header: list[str]
    rows: list[list[str]]

    @property
    def row_count(self) -> int:
        return len(self.rows)

    @property
    def column_count(self) -> int:
        if self.header:
            return len(self.header)
        if not self.rows:
            return 0
        return max(len(row) for row in self.rows)


@dataclass(frozen=True, slots=True)
class TaskScore:
    task_id: str
    status: str
    score: float
    exact_match: bool
    matched_columns: int
    gold_columns: int
    prediction_columns: int
    extra_columns: int
    column_recall: float
    row_count_gold: int
    row_count_prediction: int
    failure_reason: str | None = None
    prediction_path: str | None = None
    gold_path: str | None = None


@dataclass(frozen=True, slots=True)
class RunScore:
    run_dir: str
    task_count: int
    exact_count: int
    missing_prediction_count: int
    malformed_prediction_count: int
    mean_score: float
    tasks: list[TaskScore]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tasks"] = [asdict(task) for task in self.tasks]
        return payload


def read_csv_table(path: Path) -> CsvTable:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return CsvTable(path=path, header=[], rows=[])
    return CsvTable(path=path, header=rows[0], rows=rows[1:])


def _column_values(table: CsvTable, index: int) -> list[str]:
    values = []
    for row in table.rows:
        values.append(row[index] if index < len(row) else "")
    return values


def _column_signature(values: list[str]) -> tuple[str, ...]:
    return tuple(sorted(normalize_cell(value) for value in values))


def _column_counter(table: CsvTable) -> Counter[tuple[str, ...]]:
    return Counter(_column_signature(_column_values(table, index)) for index in range(table.column_count))


def _safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return numerator / denominator


def _task_status(
    *,
    exact_match: bool,
    matched_columns: int,
    gold: CsvTable,
    prediction: CsvTable,
) -> str:
    if exact_match:
        return "exact"
    if prediction.column_count == 0:
        return "empty_prediction"
    if prediction.row_count != gold.row_count:
        return "row_count_mismatch"
    if matched_columns > 0:
        return "partial_column_match"
    return "value_mismatch"


def score_tables(
    *,
    task_id: str,
    gold: CsvTable,
    prediction: CsvTable,
    penalty_weight: float = DEFAULT_EXTRA_COLUMN_PENALTY,
    prediction_path: Path | None = None,
    gold_path: Path | None = None,
) -> TaskScore:
    gold_counter = _column_counter(gold)
    prediction_counter = _column_counter(prediction)
    matched_columns = sum(
        min(gold_count, prediction_counter.get(signature, 0))
        for signature, gold_count in gold_counter.items()
    )
    extra_columns = max(prediction.column_count - matched_columns, 0)
    column_recall = _safe_ratio(matched_columns, gold.column_count)
    extra_ratio = _safe_ratio(extra_columns, prediction.column_count)
    score = max(0.0, column_recall - penalty_weight * extra_ratio)
    exact_match = gold_counter == prediction_counter
    status = _task_status(
        exact_match=exact_match,
        matched_columns=matched_columns,
        gold=gold,
        prediction=prediction,
    )
    return TaskScore(
        task_id=task_id,
        status=status,
        score=round(score, 6),
        exact_match=exact_match,
        matched_columns=matched_columns,
        gold_columns=gold.column_count,
        prediction_columns=prediction.column_count,
        extra_columns=extra_columns,
        column_recall=round(column_recall, 6),
        row_count_gold=gold.row_count,
        row_count_prediction=prediction.row_count,
        prediction_path=str(prediction_path) if prediction_path else None,
        gold_path=str(gold_path) if gold_path else None,
    )


def score_task(
    task_id: str,
    run_dir: Path,
    gold_root: Path,
    *,
    penalty_weight: float = DEFAULT_EXTRA_COLUMN_PENALTY,
) -> TaskScore:
    prediction_path = run_dir / task_id / "prediction.csv"
    gold_path = gold_root / task_id / "gold.csv"
    if not gold_path.exists():
        return TaskScore(
            task_id=task_id,
            status="missing_gold",
            score=math.nan,
            exact_match=False,
            matched_columns=0,
            gold_columns=0,
            prediction_columns=0,
            extra_columns=0,
            column_recall=0.0,
            row_count_gold=0,
            row_count_prediction=0,
            failure_reason=f"Missing gold file: {gold_path}",
            prediction_path=str(prediction_path),
            gold_path=str(gold_path),
        )
    gold = read_csv_table(gold_path)
    if not prediction_path.exists():
        return TaskScore(
            task_id=task_id,
            status="missing_prediction",
            score=0.0,
            exact_match=False,
            matched_columns=0,
            gold_columns=gold.column_count,
            prediction_columns=0,
            extra_columns=0,
            column_recall=0.0,
            row_count_gold=gold.row_count,
            row_count_prediction=0,
            failure_reason=f"Missing prediction file: {prediction_path}",
            prediction_path=str(prediction_path),
            gold_path=str(gold_path),
        )

    try:
        prediction = read_csv_table(prediction_path)
    except csv.Error as exc:
        return TaskScore(
            task_id=task_id,
            status="malformed_prediction",
            score=0.0,
            exact_match=False,
            matched_columns=0,
            gold_columns=gold.column_count,
            prediction_columns=0,
            extra_columns=0,
            column_recall=0.0,
            row_count_gold=gold.row_count,
            row_count_prediction=0,
            failure_reason=str(exc),
            prediction_path=str(prediction_path),
            gold_path=str(gold_path),
        )

    return score_tables(
        task_id=task_id,
        gold=gold,
        prediction=prediction,
        penalty_weight=penalty_weight,
        prediction_path=prediction_path,
        gold_path=gold_path,
    )


def _task_id_sort_key(task_id: str) -> tuple[int, str]:
    prefix, _, suffix = task_id.partition("_")
    if prefix == "task" and suffix.isdigit():
        return int(suffix), task_id
    return 10**9, task_id


def score_run(
    run_dir: Path,
    gold_root: Path,
    task_ids: list[str] | None = None,
    *,
    penalty_weight: float = DEFAULT_EXTRA_COLUMN_PENALTY,
) -> RunScore:
    if task_ids is None:
        task_ids = [
            path.name
            for path in gold_root.iterdir()
            if path.is_dir() and path.name.startswith("task_")
        ]
    task_ids = sorted(task_ids, key=_task_id_sort_key)
    tasks = [
        score_task(task_id, run_dir, gold_root, penalty_weight=penalty_weight)
        for task_id in task_ids
    ]
    numeric_scores = [task.score for task in tasks if not math.isnan(task.score)]
    mean_score = sum(numeric_scores) / len(numeric_scores) if numeric_scores else math.nan
    return RunScore(
        run_dir=str(run_dir),
        task_count=len(tasks),
        exact_count=sum(1 for task in tasks if task.exact_match),
        missing_prediction_count=sum(1 for task in tasks if task.status == "missing_prediction"),
        malformed_prediction_count=sum(1 for task in tasks if task.status == "malformed_prediction"),
        mean_score=round(mean_score, 6) if not math.isnan(mean_score) else math.nan,
        tasks=tasks,
    )


def write_run_score(run_score: RunScore, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "score_summary.json"
    csv_path = output_dir / "score_tasks.csv"
    json_path.write_text(json.dumps(run_score.to_dict(), ensure_ascii=False, indent=2) + "\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(asdict(run_score.tasks[0]).keys()) if run_score.tasks else ["task_id"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for task in run_score.tasks:
            writer.writerow(asdict(task))
    return json_path, csv_path
