from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha1
from math import ceil
from pathlib import Path

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage, ModelStep
from data_agent_baseline.agents.prompt import (
    REACT_SYSTEM_PROMPT,
    build_observation_prompt,
    build_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.runtime import AgentRunResult, AgentRuntimeState, StepRecord
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.harness import HarnessConfig
from data_agent_baseline.profiling.context_profiler import profile_context_light
from data_agent_baseline.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class ReActAgentConfig:
    max_steps: int = 24
    max_response_format_retries: int = 2
    replan_error_streak: int = 2
    budget_warning_fraction: float = 0.7
    harness: HarnessConfig = HarnessConfig()


def _strip_json_fence(raw_response: str) -> str:
    text = raw_response.strip()
    fence_match = re.search(r"```json\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match is not None:
        return fence_match.group(1).strip()
    generic_fence_match = re.search(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
    if generic_fence_match is not None:
        return generic_fence_match.group(1).strip()
    opening_fence_match = re.match(r"```(?:json)?\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if opening_fence_match is not None:
        text = opening_fence_match.group(1).strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    return text


def _load_single_json_object(text: str) -> dict[str, object]:
    start = text.find("{")
    if start < 0:
        raise ValueError("Model response did not contain a JSON object.")
    payload, end = json.JSONDecoder().raw_decode(text[start:])
    remainder = text[start + end :].strip()
    if remainder:
        cleaned_remainder = re.sub(r"(?:\\[nrt])+", "", remainder).strip()
        if cleaned_remainder and set(cleaned_remainder) - {"}", "`"}:
            raise ValueError("Model response must contain only one JSON object.")
    if not isinstance(payload, dict):
        raise ValueError("Model response must be a JSON object.")
    return payload


def parse_model_step(raw_response: str) -> ModelStep:
    normalized = _strip_json_fence(raw_response)
    payload = _load_single_json_object(normalized)

    thought = payload.get("thought", "")
    action = payload.get("action")
    action_input = payload.get("action_input", {})
    if not isinstance(thought, str):
        raise ValueError("thought must be a string.")
    if not isinstance(action, str) or not action:
        raise ValueError("action must be a non-empty string.")
    if isinstance(action_input, str):
        try:
            decoded_input = json.loads(action_input)
        except json.JSONDecodeError as exc:
            raise ValueError("action_input string must contain a JSON object.") from exc
        action_input = decoded_input
    if not isinstance(action_input, dict):
        raise ValueError("action_input must be a JSON object.")

    return ModelStep(
        thought=thought,
        action=action,
        action_input=action_input,
        raw_response=raw_response,
    )


def _normalized_action_signature(action: str, action_input: dict[str, object]) -> str:
    normalized_input = dict(action_input)
    sql = normalized_input.get("sql")
    if isinstance(sql, str):
        normalized_input["sql"] = re.sub(r"\s+", " ", sql).strip().lower()
    code = normalized_input.get("code")
    if isinstance(code, str):
        normalized_input["code"] = "\n".join(line.rstrip() for line in code.strip().splitlines())
    query = normalized_input.get("query")
    if isinstance(query, str):
        normalized_input["query"] = re.sub(r"\s+", " ", query).strip().lower()
    path = normalized_input.get("path")
    if isinstance(path, str):
        normalized_input["path"] = path.strip().lower()
    files = normalized_input.get("files")
    if isinstance(files, list) and all(isinstance(item, str) for item in files):
        normalized_input["files"] = sorted(files)
    payload = json.dumps(normalized_input, ensure_ascii=False, sort_keys=True, default=str)
    return sha1(f"{action}:{payload}".encode("utf-8")).hexdigest()


def _normalized_result_signature(content: dict[str, object] | None) -> str | None:
    if not isinstance(content, dict):
        return None
    important = {
        "columns": content.get("columns"),
        "rows": content.get("rows"),
        "row_count": content.get("row_count"),
        "output": content.get("output"),
        "matches": content.get("matches"),
        "status": content.get("status"),
    }
    if not any(value is not None for value in important.values()):
        return None
    payload = json.dumps(important, ensure_ascii=False, sort_keys=True, default=str)
    return sha1(payload.encode("utf-8")).hexdigest()


def _best_evidence_from_step(step: StepRecord) -> dict[str, object] | None:
    if not step.ok or not isinstance(step.observation, dict):
        return None
    content = step.observation.get("content")
    if not isinstance(content, dict):
        return None
    best: dict[str, object] = {}
    for key in ("columns", "rows", "row_count", "output", "matches", "path"):
        value = content.get(key)
        if value is not None:
            best[key] = value
    if not best:
        return None
    action_input = step.action_input
    if isinstance(action_input, dict):
        for key in ("sql", "code", "query", "files"):
            value = action_input.get(key)
            if value is not None:
                best[f"source_{key}"] = value
    return best


def _candidate_answer_from_payload(payload: dict[str, object]) -> dict[str, object] | None:
    columns = payload.get("columns")
    rows = payload.get("rows")
    if not isinstance(columns, list) or not columns:
        return None
    if not isinstance(rows, list) or not rows:
        return None
    normalized_rows: list[list[object]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            return None
        normalized_rows.append(list(row))
    candidate: dict[str, object] = {
        "columns": list(columns),
        "rows": normalized_rows,
    }
    for key in ("source_query", "source_columns", "row_count", "selected_keys", "evidence_rows"):
        value = payload.get(key)
        if value is not None:
            candidate[key] = value
    return candidate


def _error_type_from_observation(observation: dict[str, object] | None) -> str | None:
    if not isinstance(observation, dict):
        return None
    error_type = observation.get("error_type")
    if isinstance(error_type, str) and error_type:
        return error_type
    content = observation.get("content")
    if not isinstance(content, dict):
        return None
    nested_error_type = content.get("error_type")
    return nested_error_type if isinstance(nested_error_type, str) and nested_error_type else None


class ReActAgent:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: ReActAgentConfig | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config or ReActAgentConfig()
        self.system_prompt = system_prompt or REACT_SYSTEM_PROMPT

    def _write_status_snapshot(self, state: AgentRuntimeState) -> None:
        if not self.config.harness.observability_harness:
            return
        if not state.status_path:
            return
        status_path = Path(state.status_path)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2, default=str) + "\n")

    def _current_route(self, state: AgentRuntimeState) -> str | None:
        if not self.config.harness.use_route_guards:
            return None
        for step in reversed(state.steps):
            if step.action != "plan_analysis" or not step.ok:
                continue
            content = step.observation.get("content") if isinstance(step.observation, dict) else None
            if not isinstance(content, dict):
                continue
            plan = content.get("plan")
            if not isinstance(plan, dict):
                continue
            route = plan.get("route")
            if isinstance(route, str) and route.strip():
                return route.strip()
        if state.context_profile and isinstance(state.context_profile.get("primary_route"), str):
            primary_route = state.context_profile.get("primary_route", "").strip()
            if primary_route:
                return primary_route
        return None

    def _tool_allowed(self, state: AgentRuntimeState, action: str) -> bool:
        if not self.config.harness.use_route_guards:
            return True
        route = self._current_route(state)
        if route == "sqlite_query":
            return action in {
                "plan_analysis",
                "validate_answer",
                "inspect_sqlite_schema",
                "execute_context_sql",
                "read_doc",
                "read_json",
                "list_context",
                "profile_context",
                "retrieve_context",
                "search_doc",
                "answer",
            }
        if route == "pandas":
            return action in {
                "plan_analysis",
                "validate_answer",
                "execute_pandas",
                "execute_python",
                "read_csv",
                "read_json",
                "read_doc",
                "list_context",
                "profile_context",
                "retrieve_context",
                "search_doc",
                "answer",
            }
        if route in {"document_lookup", "retrieval_then_compute"}:
            return action in {
                "plan_analysis",
                "validate_answer",
                "retrieve_context",
                "search_doc",
                "read_doc",
                "list_context",
                "profile_context",
                "answer",
            }
        if route in {"multi_file_join", "table_query", "sql"}:
            return action in {
                "plan_analysis",
                "validate_answer",
                "execute_duckdb",
                "execute_table_query",
                "execute_context_sql",
                "read_csv",
                "read_json",
                "read_doc",
                "list_context",
                "profile_context",
                "retrieve_context",
                "search_doc",
                "answer",
            }
        return True

    def _set_failure(
        self,
        state: AgentRuntimeState,
        *,
        failure_type: str,
        failure_reason: str,
        phase: str,
        failure_origin: str,
    ) -> None:
        state.failure_type = failure_type
        state.failure_reason = failure_reason
        state.failure_origin = failure_origin
        state.phase = phase
        self._write_status_snapshot(state)

    def _clear_failure(self, state: AgentRuntimeState) -> None:
        state.failure_type = None
        state.failure_reason = None
        state.failure_origin = None

    def _build_runtime_diagnostics(self, state: AgentRuntimeState) -> dict[str, object]:
        if not self.config.harness.observability_harness:
            return {}
        action_counts = Counter(step.action for step in state.steps)
        error_type_counts = Counter(
            error_type
            for step in state.steps
            for error_type in [_error_type_from_observation(step.observation)]
            if error_type
        )
        return {
            "step_count": len(state.steps),
            "action_counts": dict(sorted(action_counts.items())),
            "error_type_counts": dict(sorted(error_type_counts.items())),
            "response_format_error_count": action_counts.get("__response_format__", 0),
            "validator_call_count": action_counts.get("validate_answer", 0),
            "validator_failure_count": sum(
                1 for step in state.steps if step.action == "validate_answer" and not step.ok
            ),
            "candidate_answer_count": len(state.candidate_answers),
            "has_best_evidence": isinstance(state.best_evidence, dict) and bool(state.best_evidence),
            "failure_type": state.failure_type,
            "failure_origin": state.failure_origin,
            "completed": state.answer is not None and state.failure_reason is None,
        }

    def _build_messages(self, task: PublicTask, state: AgentRuntimeState) -> list[ModelMessage]:
        state.phase = "building_messages"
        self._write_status_snapshot(state)
        system_content = build_system_prompt(
            self.tools.describe_for_prompt(),
            system_prompt=self.system_prompt,
            harness=self.config.harness,
        )
        messages = [ModelMessage(role="system", content=system_content)]
        if state.initial_task_prompt is None:
            if self.config.harness.use_context_profile:
                state.context_profile = profile_context_light(task)
                state.initial_task_prompt = build_task_prompt(
                    task,
                    context_profile=state.context_profile,
                    harness=self.config.harness,
                )
            else:
                state.initial_task_prompt = f"Question: {task.question}\nWhen you have the final table, call the `answer` tool."
        messages.append(ModelMessage(role="user", content=state.initial_task_prompt))
        for step in state.steps:
            messages.append(ModelMessage(role="assistant", content=step.raw_response))
            messages.append(
                ModelMessage(role="user", content=build_observation_prompt(step.observation))
            )
        return messages

    def _update_best_evidence(self, state: AgentRuntimeState, step: StepRecord) -> None:
        candidate = _best_evidence_from_step(step)
        if candidate is None:
            return
        current = state.best_evidence if isinstance(state.best_evidence, dict) else {}
        merged = dict(current)
        merged.update(candidate)
        state.best_evidence = merged

    def _record_candidate_answer(self, state: AgentRuntimeState, payload: dict[str, object]) -> None:
        candidate = _candidate_answer_from_payload(payload)
        if candidate is None:
            return
        signature = _normalized_action_signature(
            "candidate_answer",
            {
                "columns": candidate["columns"],
                "rows": candidate["rows"],
            },
        )
        for existing in state.candidate_answers:
            if existing.get("signature") == signature:
                existing.update(candidate)
                return
        enriched = dict(candidate)
        enriched["signature"] = signature
        state.candidate_answers.append(enriched)
        state.candidate_answers = state.candidate_answers[-5:]

    def _build_messages_for_step(
        self,
        task: PublicTask,
        state: AgentRuntimeState,
        step_index: int,
    ) -> list[ModelMessage]:
        messages = self._build_messages(task, state)
        remaining_steps = self.config.max_steps - step_index + 1
        warning_step = max(2, ceil(self.config.max_steps * self.config.budget_warning_fraction))
        if self.config.harness.use_budget_guidance and step_index >= warning_step and remaining_steps > 4:
            if self._best_evidence_has_tabular_answer(state):
                messages.append(
                    ModelMessage(
                        role="user",
                        content=(
                            "Budget warning: at least 70% of the step budget has been consumed and a plausible answer "
                            "already exists in prior evidence. Stop opening new broad exploration. Validate the best "
                            "current answer package, then submit it."
                        ),
                    )
                )
            else:
                messages.append(
                    ModelMessage(
                        role="user",
                        content=(
                            "Budget warning: at least 70% of the step budget has been consumed. If recent route or "
                            "query errors suggest the current strategy is weak, call plan_analysis again with a revised "
                            "route, exact target_files, filters, joins, aggregation, and verification_plan before doing "
                            "more execution."
                        ),
                    )
                )
        if self.config.harness.use_finalization_guards and remaining_steps <= 4:
            evidence_hint = ""
            if isinstance(state.best_evidence, dict) and state.best_evidence:
                evidence_hint = (
                    " Best evidence so far: "
                    + json.dumps(state.best_evidence, ensure_ascii=False, default=str)
                    + "."
                )
            messages.append(
                ModelMessage(
                    role="user",
                    content=(
                        "Finalization notice: only "
                        f"{remaining_steps} tool call(s) remain. Stop broad exploration. "
                        f"Use the best observed evidence{evidence_hint} call validate_answer if possible, "
                        "then call answer with a non-empty table."
                    ),
                )
            )
        return messages

    def _validation_feedback(self, state: AgentRuntimeState) -> dict[str, object] | None:
        last_validation = next(
            (step for step in reversed(state.steps) if step.action == "validate_answer"),
            None,
        )
        if last_validation is None or not isinstance(last_validation.observation, dict):
            return None
        content = last_validation.observation.get("content")
        return content if isinstance(content, dict) else None

    def _best_evidence_has_tabular_answer(self, state: AgentRuntimeState) -> bool:
        evidence = state.best_evidence
        if not isinstance(evidence, dict):
            candidate = self._latest_candidate_answer(state)
            if not isinstance(candidate, dict):
                return False
            evidence = candidate
        columns = evidence.get("columns")
        rows = evidence.get("rows")
        if not isinstance(columns, list) or not columns:
            return False
        if not isinstance(rows, list) or not rows:
            return False
        return all(isinstance(row, list) and len(row) == len(columns) for row in rows)

    def _latest_candidate_answer(self, state: AgentRuntimeState) -> dict[str, object] | None:
        if not state.candidate_answers:
            return None
        candidate = state.candidate_answers[-1]
        return candidate if isinstance(candidate, dict) else None

    def _recent_error_type_seen(self, state: AgentRuntimeState, error_type: str, *, window: int = 6) -> bool:
        for step in reversed(state.steps[-window:]):
            if _error_type_from_observation(step.observation) == error_type:
                return True
        return False

    def _validation_needs_evidence_only(self, state: AgentRuntimeState) -> bool:
        validation = self._validation_feedback(state)
        if not validation or validation.get("status") != "needs_review":
            return False
        categories = validation.get("failure_categories")
        if not isinstance(categories, list) or not categories:
            return False
        return set(categories) <= {"missing_value_in_evidence"}

    def _has_strong_evidence(self, state: AgentRuntimeState) -> bool:
        validation = self._validation_feedback(state)
        if not validation:
            return False
        if validation.get("status") != "validated":
            return False
        evidence_rows_supplied = validation.get("evidence_rows_supplied")
        if isinstance(evidence_rows_supplied, int) and evidence_rows_supplied > 0:
            return True
        row_count = validation.get("row_count")
        return isinstance(row_count, int) and row_count > 0

    def _hydrate_best_evidence_from_candidates(self, state: AgentRuntimeState) -> None:
        if self._best_evidence_has_tabular_answer(state):
            return
        candidate = self._latest_candidate_answer(state)
        if not isinstance(candidate, dict):
            return
        current = state.best_evidence if isinstance(state.best_evidence, dict) else {}
        merged = dict(current)
        merged.update(candidate)
        state.best_evidence = merged

    def _finalization_only_actions(self, state: AgentRuntimeState) -> set[str]:
        route = self._current_route(state)
        if route == "sqlite_query":
            return {"validate_answer", "answer", "inspect_sqlite_schema", "execute_context_sql", "plan_analysis"}
        if route == "pandas":
            return {"validate_answer", "answer", "execute_pandas", "execute_python", "plan_analysis"}
        if route in {"document_lookup", "retrieval_then_compute"}:
            return {"validate_answer", "answer", "retrieve_context", "search_doc", "read_doc", "plan_analysis"}
        return {"validate_answer", "answer", "execute_duckdb", "execute_context_sql", "execute_table_query", "plan_analysis"}

    def _finalization_guard(self, state: AgentRuntimeState, model_step: ModelStep, remaining_steps: int) -> dict[str, object] | None:
        if not self.config.harness.use_finalization_guards:
            return None
        tabular_answer_ready = self._best_evidence_has_tabular_answer(state)
        if remaining_steps > 4 and not (tabular_answer_ready and remaining_steps <= 6):
            return None
        validation = self._validation_feedback(state) or {}
        if tabular_answer_ready and remaining_steps <= 2 and model_step.action not in {"validate_answer", "answer"}:
            return {
                "ok": False,
                "error_type": "finalization_mode",
                "error": "A non-empty tabular answer is already available. Use the remaining steps to validate and submit it.",
                "allowed_tools": ["validate_answer", "answer"],
                "suggested_next_action": (
                    "Call validate_answer with the best observed rows and evidence package, then answer immediately."
                ),
            }
        if self._validation_needs_evidence_only(state) and model_step.action not in {"validate_answer", "answer"}:
            return {
                "ok": False,
                "error_type": "validator_repair_mode",
                "error": (
                    "Validation only complained about missing evidence anchors. Do not reopen exploration; "
                    "repair the evidence package and close the task."
                ),
                "allowed_tools": ["validate_answer", "answer"],
                "suggested_next_action": (
                    "Reuse the computed answer, then call validate_answer with evidence_rows, source_query, "
                    "source_columns, row_count, and selected_keys. If it passes, answer immediately."
                ),
            }
        if validation.get("status") == "validated" and model_step.action != "answer":
            return {
                "ok": False,
                "error_type": "finalization_mode",
                "error": "Validation already passed. Submit the answer instead of continuing exploration.",
                "allowed_tools": ["answer"],
                "suggested_next_action": "Call answer now with the validated rows and columns.",
            }
        if model_step.action == "answer" and self._has_strong_evidence(state):
            return None
        allowed_actions = self._finalization_only_actions(state)
        if model_step.action not in allowed_actions:
            return {
                "ok": False,
                "error_type": "finalization_mode",
                "error": (
                    "Finalization mode is active. Stop opening new broad exploration paths and use only closing actions."
                ),
                "allowed_tools": sorted(allowed_actions),
                "suggested_next_action": (
                    "Use the best evidence you already have. Call validate_answer with evidence_rows, source_query, "
                    "source_columns, row_count, and selected_keys, then answer."
                ),
            }
        if model_step.action in {"execute_python", "execute_pandas"} and remaining_steps <= 3:
            if isinstance(state.best_evidence, dict) and state.best_evidence:
                return None
            return {
                "ok": False,
                "error_type": "finalization_mode",
                "error": "Large Python exploration is blocked in the last steps unless it is essential for final extraction.",
                "allowed_tools": sorted(allowed_actions - {"execute_python", "execute_pandas"}),
                "suggested_next_action": "Prefer validate_answer and answer, or run one small route-consistent query.",
            }
        return None

    def _convergence_repair_guard(self, state: AgentRuntimeState, model_step: ModelStep) -> dict[str, object] | None:
        if not self.config.harness.use_convergence_guards:
            return None
        if model_step.action not in {
            "execute_duckdb",
            "execute_table_query",
            "execute_context_sql",
            "execute_python",
            "execute_pandas",
            "retrieve_context",
            "search_doc",
        }:
            return None
        if not self._best_evidence_has_tabular_answer(state):
            return None
        if not any(
            self._recent_error_type_seen(state, signal_type)
            for signal_type in (
                "convergence_hint",
                "repeated_same_action_input",
                "repeated_action_warning",
            )
        ):
            return None
        return {
            "ok": False,
            "error_type": "forced_validation_mode",
            "error": (
                "Recent steps already produced reusable evidence and convergence warnings. "
                "Stop running more near-duplicate exploration."
            ),
            "allowed_tools": ["validate_answer", "answer", "plan_analysis"],
            "suggested_next_action": (
                "Reuse the best observed rows and query/code evidence. Call validate_answer now; "
                "if it passes, submit with answer."
            ),
        }

    def _pre_answer_gate(self, state: AgentRuntimeState) -> dict[str, object] | None:
        if not self.config.harness.use_answer_gate:
            return None
        actions = [step.action for step in state.steps]
        if "plan_analysis" not in actions:
            return {
                "ok": False,
                "error": (
                    "Before calling answer, first call plan_analysis with task_type, target_files, "
                    "filters, output_columns, and method."
                ),
            }
        last_plan = next(
            (step for step in reversed(state.steps) if step.action == "plan_analysis"),
            None,
        )
        if last_plan is not None and not last_plan.ok:
            return {
                "ok": False,
                "error": (
                    "The most recent plan_analysis call reported warnings. Revise the plan using "
                    "the exact question wording and observed schema, then call plan_analysis again."
                ),
            }
        if "validate_answer" not in actions:
            return {
                "ok": False,
                "error": (
                    "Before calling answer, first call validate_answer with the final columns, rows, "
                    "and direct evidence from executed code or SQL output."
                ),
            }
        last_validation = next(
            (step for step in reversed(state.steps) if step.action == "validate_answer"),
            None,
        )
        if last_validation is not None and not last_validation.ok:
            validation = self._validation_feedback(state) or {}
            categories = validation.get("failure_categories", [])
            category_text = ", ".join(categories) if isinstance(categories, list) and categories else "unspecified"
            return {
                "ok": False,
                "error": (
                    "The most recent validate_answer call reported warnings. Inspect the data again "
                    "or provide stronger evidence, then call validate_answer before answer. "
                    f"Failure categories: {category_text}."
                ),
            }
        return None

    def _repeated_action_limit_hit(self, state: AgentRuntimeState, current_action: str) -> bool:
        recent_actions = [step.action for step in state.steps[-5:]]
        return len(recent_actions) >= 4 and all(action == current_action for action in recent_actions)

    def _recent_repeat_warning_seen(self, state: AgentRuntimeState, action: str, error_type: str) -> bool:
        for step in reversed(state.steps[-4:]):
            if step.action != action:
                continue
            if not isinstance(step.observation, dict):
                continue
            if step.observation.get("error_type") == error_type:
                return True
        return False

    def _repeated_action_warning(self, state: AgentRuntimeState, action: str) -> dict[str, object] | None:
        if not self.config.harness.use_repeat_loop_guards:
            return None
        if not self._repeated_action_limit_hit(state, action):
            return None
        if self._recent_repeat_warning_seen(state, action, "repeated_action_warning"):
            return None
        return {
            "ok": False,
            "error_type": "repeated_action_warning",
            "error": (
                f"You have already used `{action}` in several consecutive steps without closing the task."
            ),
            "suggested_next_action": (
                "Do not run the same tool again immediately. Either validate the best current result, answer, "
                "or switch to a route-consistent tool that resolves the remaining ambiguity."
            ),
        }

    def _recent_execution_error_types(self, state: AgentRuntimeState, *, window: int = 6) -> list[str]:
        error_types: list[str] = []
        execution_actions = {
            "execute_duckdb",
            "execute_table_query",
            "execute_context_sql",
            "execute_python",
            "execute_pandas",
            "retrieve_context",
            "search_doc",
            "read_doc",
            "read_csv",
            "read_json",
            "inspect_sqlite_schema",
        }
        for step in reversed(state.steps[-window:]):
            if step.action not in execution_actions and step.action != "__response_format__":
                continue
            error_type = _error_type_from_observation(step.observation)
            if error_type:
                error_types.append(error_type)
        return error_types

    def _replan_guard(self, state: AgentRuntimeState, model_step: ModelStep, remaining_steps: int) -> dict[str, object] | None:
        if not self.config.harness.use_replan_guard:
            return None
        if model_step.action == "plan_analysis":
            return None
        error_types = self._recent_execution_error_types(state)
        if not error_types:
            return None
        replan_signals = {
            "route_mismatch",
            "duckdb_query_error",
            "table_query_error",
            "sql_execution_error",
            "tool_execution_error",
            "response_format_error",
        }
        signal_count = sum(1 for error_type in error_types if error_type in replan_signals)
        if signal_count < self.config.replan_error_streak and not (
            remaining_steps <= 7 and signal_count >= 1
        ):
            return None
        recent_plan = next(
            (step for step in reversed(state.steps[-3:]) if step.action == "plan_analysis"),
            None,
        )
        if recent_plan is not None:
            return None
        route = self._current_route(state) or "mixed"
        return {
            "ok": False,
            "error_type": "replan_required",
            "error": (
                "Recent route or execution errors suggest the current strategy is not converging. "
                "Revise the structured plan before more execution."
            ),
            "route": route,
            "recent_error_types": error_types[:4],
            "allowed_tools": ["plan_analysis", "validate_answer", "answer"],
            "suggested_next_action": (
                "Call plan_analysis again with an updated route, exact target_files, filters, joins, aggregation, "
                "method, and verification_plan. If a candidate answer already exists, prefer validate_answer next."
            ),
        }

    def _repeated_successful_result_hint(self, state: AgentRuntimeState, model_step: ModelStep) -> dict[str, object] | None:
        if not self.config.harness.use_convergence_guards:
            return None
        if model_step.action not in {
            "execute_duckdb",
            "execute_table_query",
            "execute_context_sql",
            "execute_pandas",
            "execute_python",
            "search_doc",
            "retrieve_context",
        }:
            return None
        matching_steps = []
        for step in reversed(state.steps[-6:]):
            if step.action != model_step.action or not step.ok:
                continue
            content = step.observation.get("content") if isinstance(step.observation, dict) else None
            signature = _normalized_result_signature(content if isinstance(content, dict) else None)
            if signature is None:
                continue
            matching_steps.append(signature)
        if len(matching_steps) < 2:
            return None
        if len(set(matching_steps[-2:])) != 1:
            return None
        return {
            "ok": False,
            "error_type": "convergence_hint",
            "error": "Recent successful tool calls returned the same kind of result. Stop re-querying and move to validation.",
            "suggested_next_action": (
                "Call validate_answer with columns, rows, evidence_rows, source_query, source_columns, row_count, "
                "and selected_keys. If validation passes, call answer."
            ),
        }

    def _repeated_input_limit_hit(self, state: AgentRuntimeState, model_step: ModelStep) -> bool:
        if not self.config.harness.use_repeat_loop_guards:
            return False
        if model_step.action not in {
            "execute_python",
            "execute_pandas",
            "execute_duckdb",
            "execute_table_query",
            "execute_context_sql",
            "search_doc",
            "retrieve_context",
        }:
            return False
        current_signature = _normalized_action_signature(model_step.action, model_step.action_input)
        recent_matches = 0
        for step in reversed(state.steps[-6:]):
            if step.action != model_step.action:
                continue
            prior_signature = _normalized_action_signature(step.action, step.action_input)
            if prior_signature == current_signature:
                recent_matches += 1
        return recent_matches >= 2

    def _repeated_input_warning(self, state: AgentRuntimeState, model_step: ModelStep) -> dict[str, object] | None:
        if not self.config.harness.use_repeat_loop_guards:
            return None
        if not self._repeated_input_limit_hit(state, model_step):
            return None
        if self._recent_repeat_warning_seen(state, model_step.action, "repeated_same_action_input"):
            return None
        return {
            "ok": False,
            "error_type": "repeated_same_action_input",
            "error": (
                f"The proposed `{model_step.action}` input is too similar to recent attempts and is unlikely to add new evidence."
            ),
            "suggested_next_action": (
                "Do not repeat the same query/code/search. Tighten the filter, switch tools, or move to validate_answer "
                "with the best evidence already observed."
            ),
        }

    def _validator_stall_limit_hit(self, state: AgentRuntimeState) -> bool:
        if not self.config.harness.use_validation_stall_guard:
            return False
        recent = state.steps[-4:]
        if len(recent) < 3:
            return False
        validation_failures = [
            step
            for step in recent
            if step.action == "validate_answer" and not step.ok
        ]
        return len(validation_failures) >= 3

    def _response_format_retry_limit_hit(self, state: AgentRuntimeState) -> bool:
        recent_format_failures = [
            step
            for step in state.steps[-4:]
            if step.action == "__response_format__"
        ]
        return len(recent_format_failures) >= self.config.harness.max_response_format_retries

    def run(self, task: PublicTask) -> AgentRunResult:
        state = AgentRuntimeState(status_path=os.environ.get("DABENCH_STATUS_PATH"))
        self._write_status_snapshot(state)
        for step_index in range(1, self.config.max_steps + 1):
            state.last_step_index = step_index
            state.phase = "waiting_model"
            self._write_status_snapshot(state)
            remaining_steps = self.config.max_steps - step_index + 1
            raw_response = self.model.complete(self._build_messages_for_step(task, state, step_index))
            try:
                state.phase = "parsing_model_response"
                self._write_status_snapshot(state)
                model_step = parse_model_step(raw_response)
                state.last_action = model_step.action
                self._write_status_snapshot(state)
                finalization_block = self._finalization_guard(state, model_step, remaining_steps)
                if finalization_block is not None:
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=finalization_block,
                            ok=False,
                        )
                    )
                    state.phase = "finalization_mode"
                    self._write_status_snapshot(state)
                    continue
                convergence_repair_block = self._convergence_repair_guard(state, model_step)
                if convergence_repair_block is not None:
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=convergence_repair_block,
                            ok=False,
                        )
                    )
                    state.phase = "forced_validation_mode"
                    self._write_status_snapshot(state)
                    continue
                if not self._tool_allowed(state, model_step.action):
                    route = self._current_route(state)
                    allowed_tools = []
                    if route == "sqlite_query":
                        allowed_tools = ["inspect_sqlite_schema", "execute_context_sql", "validate_answer", "answer"]
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation={
                                "ok": False,
                                "error_type": "route_mismatch",
                                "error": "Tool not allowed by current route; revise the plan and choose a route-consistent tool.",
                                "route": route,
                                "allowed_tools": allowed_tools,
                                "suggested_next_action": (
                                    "For SQLite/DB tasks, inspect the schema and use execute_context_sql with real table names."
                                    if route == "sqlite_query"
                                    else "Choose a tool that matches the planned route before continuing."
                                ),
                            },
                            ok=False,
                        )
                    )
                    self._write_status_snapshot(state)
                    continue
                replan_block = self._replan_guard(state, model_step, remaining_steps)
                if replan_block is not None:
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=replan_block,
                            ok=False,
                        )
                    )
                    state.phase = "replan_required"
                    self._write_status_snapshot(state)
                    continue
                convergence_hint = self._repeated_successful_result_hint(state, model_step)
                if convergence_hint is not None:
                    self._update_best_evidence(state, StepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=convergence_hint,
                        ok=False,
                    ))
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=convergence_hint,
                            ok=False,
                        )
                    )
                    state.phase = "convergence_hint"
                    self._write_status_snapshot(state)
                    continue
                repeated_input_warning = self._repeated_input_warning(state, model_step)
                if repeated_input_warning is not None:
                    self._update_best_evidence(state, StepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=repeated_input_warning,
                        ok=False,
                    ))
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=repeated_input_warning,
                            ok=False,
                        )
                    )
                    state.phase = "repeated_input_warning"
                    self._write_status_snapshot(state)
                    continue
                repeated_action_warning = self._repeated_action_warning(state, model_step.action)
                if repeated_action_warning is not None:
                    self._update_best_evidence(state, StepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=repeated_action_warning,
                        ok=False,
                    ))
                    state.steps.append(
                        StepRecord(
                            step_index=step_index,
                            thought=model_step.thought,
                            action=model_step.action,
                            action_input=model_step.action_input,
                            raw_response=raw_response,
                            observation=repeated_action_warning,
                            ok=False,
                        )
                    )
                    state.phase = "repeated_action_warning"
                    self._write_status_snapshot(state)
                    continue
                if self._repeated_input_limit_hit(state, model_step):
                    self._set_failure(
                        state,
                        failure_type="repeated_action_loop",
                        failure_reason=(
                            f"Agent stopped after repeating near-identical `{model_step.action}` inputs without converging."
                        ),
                        phase="repeated_action_loop",
                        failure_origin="lifecycle_orchestration",
                    )
                    break
                if self._repeated_action_limit_hit(state, model_step.action):
                    if not self.config.harness.use_repeat_loop_guards:
                        pass
                    else:
                        self._set_failure(
                            state,
                            failure_type="repeated_action_loop",
                            failure_reason=(
                                f"Agent stopped after repeated action loop on `{model_step.action}` without converging."
                            ),
                            phase="repeated_action_loop",
                            failure_origin="lifecycle_orchestration",
                        )
                        break
                answer_gate = None
                if model_step.action == "answer":
                    answer_gate = self._pre_answer_gate(state)
                strict_answer_gate = self.config.harness.use_answer_gate and os.environ.get("DABENCH_STRICT_ANSWER_GATE", "1") != "0"
                if answer_gate is not None and strict_answer_gate:
                    state.phase = "answer_gate_blocked"
                    self._write_status_snapshot(state)
                    observation = answer_gate
                    step_record = StepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                    state.steps.append(step_record)
                    continue

                state.phase = "executing_tool"
                self._write_status_snapshot(state)
                try:
                    tool_result = self.tools.execute(task, model_step.action, model_step.action_input)
                except Exception as exc:
                    observation = {
                        "ok": False,
                        "tool": model_step.action,
                        "content": {
                            "error_type": "tool_execution_error",
                            "error": str(exc),
                        },
                    }
                    step_record = StepRecord(
                        step_index=step_index,
                        thought=model_step.thought,
                        action=model_step.action,
                        action_input=model_step.action_input,
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                    state.steps.append(step_record)
                    state.phase = "tool_error"
                    self._write_status_snapshot(state)
                    continue
                observation = {
                    "ok": tool_result.ok,
                    "tool": model_step.action,
                    "content": tool_result.content,
                }
                step_record = StepRecord(
                    step_index=step_index,
                    thought=model_step.thought,
                    action=model_step.action,
                    action_input=model_step.action_input,
                    raw_response=raw_response,
                    observation=observation,
                    ok=tool_result.ok,
                )
                state.steps.append(step_record)
                self._update_best_evidence(state, step_record)
                self._write_status_snapshot(state)
                if self._validator_stall_limit_hit(state):
                    self._set_failure(
                        state,
                        failure_type="validator_stall",
                        failure_reason=(
                            "Agent stopped after repeated validate_answer failures without improving evidence."
                        ),
                        phase="validator_stall",
                        failure_origin="verification",
                    )
                    break
                if tool_result.is_terminal:
                    state.phase = "completed"
                    state.answer = tool_result.answer
                    self._clear_failure(state)
                    self._write_status_snapshot(state)
                    break
                if model_step.action == "validate_answer":
                    if self.config.harness.verification_harness:
                        self._record_candidate_answer(state, model_step.action_input)
                        self._hydrate_best_evidence_from_candidates(state)
            except ValueError as exc:
                observation = {
                    "ok": False,
                    "error_type": "response_format_error",
                    "error": str(exc),
                    "raw_response_excerpt": raw_response[:1200],
                    "suggested_next_action": (
                        "Return exactly one ```json fenced block with one JSON object containing "
                        "thought, action, and action_input. Re-emit the same intended next step in valid JSON only."
                    ),
                }
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__response_format__",
                        action_input={},
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                )
                state.phase = "response_format_error"
                self._write_status_snapshot(state)
                if self._response_format_retry_limit_hit(state):
                    self._set_failure(
                        state,
                        failure_type="response_format_error",
                        failure_reason=(
                            "Task failed after repeated model response format errors prevented tool execution."
                        ),
                        phase="response_format_error",
                        failure_origin="model_format",
                    )
                    break
                continue
            except Exception as exc:
                self._set_failure(
                    state,
                    failure_type="error",
                    failure_reason=f"Task failed with uncaught error: {exc}",
                    phase="error",
                    failure_origin="agent_runtime",
                )
                observation = {
                    "ok": False,
                    "error": str(exc),
                }
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__error__",
                        action_input={},
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                )
                self._write_status_snapshot(state)

        if state.answer is None and state.failure_reason is None:
            if self.config.harness.verification_harness:
                self._hydrate_best_evidence_from_candidates(state)
            self._set_failure(
                state,
                failure_type="max_steps",
                failure_reason="Agent did not submit an answer within max_steps.",
                phase="max_steps",
                failure_origin="lifecycle_orchestration",
            )

        state.diagnostics = self._build_runtime_diagnostics(state)

        return AgentRunResult(
            task_id=task.task_id,
            answer=state.answer,
            steps=list(state.steps),
            failure_reason=state.failure_reason,
            failure_type=state.failure_type,
            failure_origin=state.failure_origin,
            diagnostics=state.diagnostics,
            phase=state.phase,
            last_action=state.last_action,
            last_step_index=state.last_step_index,
            status_path=state.status_path,
        )
