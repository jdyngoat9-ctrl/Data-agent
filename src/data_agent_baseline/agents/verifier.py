from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from data_agent_baseline.agents.planner import (
    has_position_filter,
    has_rank_filter,
    mentions_any,
    semantic_warnings,
    value_near_rank_filter,
)
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.evaluation.normalize import normalize_cell


@dataclass(frozen=True, slots=True)
class ValidationFeedback:
    ok: bool
    warnings: list[str]
    categories: list[str]
    suggested_next_action: str | None = None
    missing_values: list[str] | None = None


_NUMERIC_PATTERN = re.compile(r"(?<![A-Za-z0-9_])-?\d[\d,]*(?:\.\d+)?%?")


def _evidence_tokens(evidence: str) -> set[str]:
    raw_tokens = re.split(r"[\s,;|()\[\]{}]+", evidence)
    return {normalize_cell(token.strip("'\"")) for token in raw_tokens if token.strip("'\"")}


def _structured_evidence_values(payload: dict[str, Any]) -> set[str]:
    supported_values: set[str] = set()
    evidence_rows = payload.get("evidence_rows")
    if isinstance(evidence_rows, list):
        for row in evidence_rows:
            if not isinstance(row, list):
                continue
            for value in row:
                normalized = normalize_cell(value)
                rendered = str(value)
                if normalized:
                    supported_values.add(normalized)
                if rendered:
                    supported_values.add(rendered)
    return supported_values


def _combined_evidence_text(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    evidence = str(payload.get("evidence", "")).strip()
    if evidence:
        parts.append(evidence)
    source_query = str(payload.get("source_query", "")).strip()
    if source_query:
        parts.append(source_query)
    source_columns = payload.get("source_columns")
    if isinstance(source_columns, list):
        parts.extend(str(item) for item in source_columns if item is not None)
    selected_keys = payload.get("selected_keys")
    if isinstance(selected_keys, list):
        parts.extend(str(item) for item in selected_keys if item is not None)
    return "\n".join(parts).strip()


def _to_float(text: str) -> float | None:
    cleaned = text.strip().replace(",", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _answer_numeric_tolerance(value: str) -> float:
    cleaned = value.strip().replace(",", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1].strip()
    if "." not in cleaned:
        return 0.5
    decimals = len(cleaned.rsplit(".", maxsplit=1)[-1])
    return 0.5 * (10 ** (-decimals))


def _numeric_values_in_text(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMERIC_PATTERN.findall(text):
        parsed = _to_float(match)
        if parsed is not None:
            values.append(parsed)
    return values


def _numeric_value_supported(value: Any, evidence: str) -> bool:
    rendered_value = str(value).strip()
    answer_number = _to_float(rendered_value)
    if answer_number is None:
        return False
    tolerance = _answer_numeric_tolerance(rendered_value)
    for observed_number in _numeric_values_in_text(evidence):
        if abs(observed_number - answer_number) <= tolerance + 1e-9:
            return True
    return False


def _append_warning(
    warnings: list[str],
    categories: list[str],
    category: str,
    message: str,
) -> None:
    warnings.append(message)
    if category not in categories:
        categories.append(category)


def _looks_like_long_text_answer(rows: Any) -> bool:
    if not isinstance(rows, list):
        return False
    text_values: list[str] = []
    for row in rows:
        if not isinstance(row, list):
            continue
        for value in row:
            if isinstance(value, str):
                text_values.append(value.strip())
    if len(text_values) != 1:
        return False
    return len(text_values[0]) >= 80


def _row_anchor_supported(
    row: list[Any],
    evidence: str,
    evidence_token_set: set[str],
    structured_evidence_values: set[str],
) -> bool:
    supported_anchor_count = 0
    for value in row:
        if isinstance(value, str) and len(value.strip()) >= 80:
            continue
        rendered_value = str(value).strip()
        normalized_value = normalize_cell(value)
        if not rendered_value:
            continue
        if (
            rendered_value in evidence
            or normalized_value in evidence_token_set
            or rendered_value in structured_evidence_values
            or normalized_value in structured_evidence_values
            or _numeric_value_supported(value, evidence)
        ):
            supported_anchor_count += 1
    return supported_anchor_count >= 1


def validate_answer_payload(task: PublicTask, payload: dict[str, Any]) -> ValidationFeedback:
    columns = payload.get("columns")
    rows = payload.get("rows")
    evidence = _combined_evidence_text(payload)
    structured_evidence_values = _structured_evidence_values(payload)
    warnings: list[str] = []
    categories: list[str] = []
    missing_values: list[str] = []
    row_count = payload.get("row_count")
    long_text_answer = _looks_like_long_text_answer(rows)
    if not isinstance(columns, list) or not columns:
        _append_warning(warnings, categories, "invalid_answer_shape", "columns must be a non-empty list")
    if not isinstance(rows, list):
        _append_warning(warnings, categories, "invalid_answer_shape", "rows must be a list")
    elif not rows:
        _append_warning(
            warnings,
            categories,
            "empty_rows_risk",
            "rows is empty; only do this if the correct answer is an empty table",
        )
    if not evidence:
        _append_warning(
            warnings,
            categories,
            "missing_value_in_evidence",
            "evidence is empty; include executed query/code output, source_query, and evidence_rows",
        )
    elif isinstance(rows, list):
        evidence_token_set = _evidence_tokens(evidence)
        for row in rows:
            if not isinstance(row, list):
                continue
            row_anchor_supported = _row_anchor_supported(
                row,
                evidence,
                evidence_token_set,
                structured_evidence_values,
            )
            for value in row:
                rendered_value = str(value)
                normalized_value = normalize_cell(value)
                pieces_supported = all(
                    piece in evidence
                    for piece in rendered_value.split()
                    if piece
                )
                if (
                    rendered_value
                    and rendered_value not in evidence
                    and normalized_value not in evidence_token_set
                    and rendered_value not in structured_evidence_values
                    and normalized_value not in structured_evidence_values
                    and not _numeric_value_supported(value, evidence)
                    and not pieces_supported
                ):
                    if isinstance(value, str) and len(value.strip()) >= 80 and row_anchor_supported:
                        continue
                    missing_values.append(rendered_value)
        if missing_values and not long_text_answer:
            _append_warning(
                warnings,
                categories,
                "missing_value_in_evidence",
                "some answer values do not appear verbatim or normalized in evidence: "
                + ", ".join(missing_values[:5])
            )
        if missing_values and long_text_answer:
            selected_keys = payload.get("selected_keys")
            evidence_rows = payload.get("evidence_rows")
            source_query = str(payload.get("source_query", "")).strip()
            if not selected_keys and not source_query and not evidence_rows:
                _append_warning(
                    warnings,
                    categories,
                    "missing_value_in_evidence",
                    "long-text answers must include source_query, selected_keys, or evidence_rows to anchor the excerpt",
                )
        if (
            mentions_any(task.question, ("rank", "ranked", "ranking"))
            and has_position_filter(evidence)
            and has_rank_filter(evidence)
        ):
            unsupported_rank_values = [
                str(value)
                for row in rows
                if isinstance(row, list)
                for value in row
                if value and not value_near_rank_filter(evidence, str(value))
            ]
            if unsupported_rank_values:
                _append_warning(
                    warnings,
                    categories,
                    "rank_position_conflict",
                    "question asks for rank/ranked, but answer values are not in the local "
                    "evidence span for the explicit rank filter: "
                    + ", ".join(unsupported_rank_values[:5])
                )
    if isinstance(row_count, int) and row_count == 0 and isinstance(rows, list) and rows:
        _append_warning(
            warnings,
            categories,
            "empty_rows_risk",
            "row_count says zero supporting rows, but the answer is non-empty",
        )
    for semantic_warning in semantic_warnings(task, evidence):
        category = "rank_position_conflict" if "rank" in semantic_warning.lower() else "semantic_mismatch"
        _append_warning(warnings, categories, category, semantic_warning)
    suggested_next_action: str | None = None
    if warnings:
        category_set = set(categories)
        if category_set <= {"missing_value_in_evidence"}:
            suggested_next_action = (
                "Keep the current answer rows, but strengthen the evidence package with evidence_rows, "
                "source_query, source_columns, row_count, and selected_keys before validating again."
            )
        elif "rank_position_conflict" in category_set:
            suggested_next_action = (
                "Re-check the question wording against the explicit rank/position columns and re-run a narrower query."
            )
        elif "invalid_answer_shape" in category_set:
            suggested_next_action = (
                "Repair the final answer table shape so columns is a non-empty list and each row matches the column count."
            )
        elif "empty_rows_risk" in category_set:
            suggested_next_action = (
                "Verify whether the correct answer is truly empty; otherwise re-run a narrower extraction query."
            )
        else:
            suggested_next_action = (
                "Revise the candidate answer or gather one tighter, route-consistent query result before validating again."
            )
    return ValidationFeedback(
        ok=not warnings,
        warnings=warnings,
        categories=categories,
        suggested_next_action=suggested_next_action,
        missing_values=missing_values or None,
    )
