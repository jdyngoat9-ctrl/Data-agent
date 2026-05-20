from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_agent_baseline.benchmark.schema import PublicTask


@dataclass(frozen=True, slots=True)
class PlanCheck:
    ok: bool
    warnings: list[str]


def mentions_any(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


def has_rank_filter(text: str) -> bool:
    return re.search(r"\brank\s*(?:==|=|is|:)\s*['\"]?\d+", text.lower()) is not None


def has_position_filter(text: str) -> bool:
    return re.search(
        r"\b(?:position|positionorder|place)\s*(?:==|=|is|:)\s*['\"]?\d+",
        text.lower(),
    ) is not None


def value_near_rank_filter(text: str, value: str) -> bool:
    lowered = text.lower()
    rank_match = re.search(r"\brank\s*(?:==|=|is|:)\s*['\"]?\d+", lowered)
    if rank_match is None:
        return False
    window = text[rank_match.start() : rank_match.start() + 180]
    return value in window


def semantic_warnings(task: PublicTask, evidence_text: str) -> list[str]:
    question = task.question.lower()
    warnings: list[str] = []
    asks_rank = mentions_any(question, ("rank", "ranked", "ranking"))
    uses_rank = has_rank_filter(evidence_text)
    uses_position = has_position_filter(evidence_text)
    if asks_rank and uses_position and not uses_rank:
        warnings.append(
            "Question asks for rank/ranked, but the plan/evidence filters position/place fields "
            "without an explicit rank == N filter. Inspect rank-like columns before answering."
        )
    return warnings


def _file_kind_from_path(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix == ".json":
        return "json"
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        return "sqlite"
    if suffix in {".xls", ".xlsx", ".xlsm"}:
        return "excel"
    if suffix in {".md", ".txt"} or path.lower().endswith(("knowledge.md", ".csv.txt", ".json.txt")):
        return "text"
    return "file"


def _task_type_alignment_warnings(plan: dict[str, Any]) -> list[str]:
    task_type = plan.get("task_type")
    target_files = plan.get("target_files")
    if not isinstance(task_type, str) or not isinstance(target_files, list):
        return []
    file_kinds = {_file_kind_from_path(str(path)) for path in target_files if isinstance(path, str)}
    warnings: list[str] = []
    if task_type in {"sqlite_query", "sql"} and "sqlite" not in file_kinds:
        warnings.append("sql-like task_type should usually target at least one sqlite/db file.")
    if task_type in {"document_lookup"} and "text" not in file_kinds:
        warnings.append("document_lookup should usually target at least one markdown/text file.")
    if task_type in {"csv_lookup", "json_lookup", "table_query", "multi_file_join"} and not (
        file_kinds & {"csv", "json", "excel"}
    ):
        warnings.append("table-oriented task_type should usually target csv/json/excel files.")
    if task_type == "pandas" and "excel" not in file_kinds and not (file_kinds & {"csv", "json"}):
        warnings.append("pandas task_type should usually target excel/csv/json files.")
    return warnings


def validate_plan(task: PublicTask, plan: dict[str, Any]) -> PlanCheck:
    required_keys = {"task_type", "target_files", "filters", "output_columns", "method"}
    missing_keys = sorted(required_keys - set(plan))
    warnings: list[str] = []
    allowed_task_types = {
        "csv_lookup",
        "json_lookup",
        "sqlite_query",
        "multi_file_join",
        "document_lookup",
        "mixed",
        "table_query",
        "retrieval_then_compute",
        "pandas",
        "sql",
    }
    if missing_keys:
        warnings.append(f"plan_analysis missing required keys: {missing_keys}")
    task_type = plan.get("task_type")
    if not isinstance(task_type, str) or not task_type.strip():
        warnings.append("task_type must be a non-empty string")
    elif task_type not in allowed_task_types:
        warnings.append(
            "task_type should be one of: "
            + ", ".join(sorted(allowed_task_types))
        )
    if not isinstance(plan.get("target_files"), list) or not plan.get("target_files"):
        warnings.append("target_files must be a non-empty list of context paths")
    if not isinstance(plan.get("filters"), list):
        warnings.append("filters must be a list, even if empty")
    if not isinstance(plan.get("output_columns"), list) or not plan.get("output_columns"):
        warnings.append("output_columns must be a non-empty list")
    method = plan.get("method")
    if not isinstance(method, str) or len(method.strip()) < 12:
        warnings.append("method must be a concise but non-trivial execution description")
    joins = plan.get("joins")
    if joins is not None and not isinstance(joins, list):
        warnings.append("joins must be a list when provided")
    aggregation = plan.get("aggregation")
    if aggregation is not None and not isinstance(aggregation, str):
        warnings.append("aggregation must be a string when provided")
    verification_plan = plan.get("verification_plan")
    if verification_plan is not None and not isinstance(verification_plan, list):
        warnings.append("verification_plan must be a list when provided")
    route = plan.get("route")
    if route is not None and not isinstance(route, str):
        warnings.append("route must be a string when provided")
    if isinstance(route, str) and route.strip() and route.strip() not in {
        "sqlite_query",
        "pandas",
        "document_lookup",
        "multi_file_join",
        "table_query",
        "mixed",
        "retrieval_then_compute",
        "sql",
    }:
        warnings.append("route must be one of the supported execution routes")
    warnings.extend(_task_type_alignment_warnings(plan))
    warnings.extend(semantic_warnings(task, str(plan.get("filters", []))))
    return PlanCheck(ok=not warnings, warnings=warnings)
