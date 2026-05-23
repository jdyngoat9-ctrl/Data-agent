from __future__ import annotations

import csv
import json
import multiprocessing
import os
import traceback
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

from data_agent_baseline.agents.model import OpenAIModelAdapter
from data_agent_baseline.agents.react import ReActAgent, ReActAgentConfig
from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AppConfig
from data_agent_baseline.evaluation.scorer import score_run, write_run_score
from data_agent_baseline.harness import HarnessConfig
from data_agent_baseline.tools.registry import ToolRegistry, create_default_tool_registry


@dataclass(frozen=True, slots=True)
class TaskRunArtifacts:
    task_id: str
    task_output_dir: Path
    prediction_csv_path: Path | None
    trace_path: Path
    succeeded: bool
    failure_reason: str | None
    failure_type: str | None = None
    failure_origin: str | None = None
    step_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_output_dir": str(self.task_output_dir),
            "prediction_csv_path": str(self.prediction_csv_path) if self.prediction_csv_path else None,
            "trace_path": str(self.trace_path),
            "succeeded": self.succeeded,
            "failure_reason": self.failure_reason,
            "failure_type": self.failure_type,
            "failure_origin": self.failure_origin,
            "step_count": self.step_count,
        }


@dataclass(frozen=True, slots=True)
class ReadinessCheckResult:
    ok: bool
    checks: list[dict[str, Any]]
    failure_reason: str | None = None


def create_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_run_id(run_id: str | None = None) -> str:
    if run_id is None:
        return create_run_id()

    normalized = run_id.strip()
    if not normalized:
        raise ValueError("run_id must not be empty.")
    if normalized in {".", ".."} or "/" in normalized or "\\" in normalized:
        raise ValueError("run_id must be a single directory name, not a path.")
    return normalized


def create_run_output_dir(output_root: Path, *, run_id: str | None = None) -> tuple[str, Path]:
    effective_run_id = resolve_run_id(run_id)
    run_output_dir = output_root / effective_run_id
    run_output_dir.mkdir(parents=True, exist_ok=False)
    return effective_run_id, run_output_dir


def build_model_adapter(config: AppConfig):
    return OpenAIModelAdapter(
        model=config.agent.model,
        api_base=config.agent.api_base,
        api_key=config.agent.api_key,
        temperature=config.agent.temperature,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")


def _write_csv(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)


def _failure_run_result_payload(task_id: str, failure_reason: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "answer": None,
        "steps": [],
        "failure_reason": failure_reason,
        "failure_type": None,
        "failure_origin": None,
        "diagnostics": {},
        "succeeded": False,
        "phase": "failed",
        "last_action": None,
        "last_step_index": 0,
        "status_path": None,
    }


def _status_snapshot_path(task_id: str) -> Path | None:
    status_root = os.environ.get("DABENCH_STATUS_DIR")
    if not status_root:
        return None
    return Path(status_root) / f"{task_id}.json"


def _load_status_snapshot(status_path: Path | None) -> dict[str, Any] | None:
    if status_path is None or not status_path.exists():
        return None
    try:
        payload = json.loads(status_path.read_text())
    except Exception:  # noqa: BLE001
        return None
    return payload if isinstance(payload, dict) else None


def _snapshot_is_completed_success(snapshot: dict[str, Any] | None) -> bool:
    if not snapshot:
        return False
    if snapshot.get("phase") != "completed":
        return False
    answer = snapshot.get("answer")
    return isinstance(answer, dict) and bool(answer.get("columns")) and bool(answer.get("rows"))


def _normalize_completed_success(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("phase") != "completed":
        return payload
    answer = payload.get("answer")
    if not isinstance(answer, dict) or not answer.get("columns") or not answer.get("rows"):
        return payload
    normalized = dict(payload)
    normalized["failure_reason"] = None
    normalized["failure_type"] = None
    normalized["failure_origin"] = None
    normalized["succeeded"] = True
    return normalized


def _merge_status_snapshot(payload: dict[str, Any], snapshot: dict[str, Any] | None) -> dict[str, Any]:
    if snapshot is None:
        return payload
    merged = dict(payload)
    for key in (
        "phase",
        "last_action",
        "last_step_index",
        "steps",
        "failure_reason",
        "failure_type",
        "failure_origin",
        "answer",
        "status_path",
        "diagnostics",
    ):
        if snapshot.get(key) is not None:
            merged[key] = snapshot[key]
    return merged


def _perform_readiness_check(
    *,
    task_id: str,
    config: AppConfig,
    run_output_dir: Path,
) -> ReadinessCheckResult:
    checks: list[dict[str, Any]] = []
    dataset_root = config.dataset.root_path
    task_dir = dataset_root / task_id
    context_dir = task_dir / "context"
    checks.append({
        "name": "dataset_root_exists",
        "ok": dataset_root.exists(),
        "detail": str(dataset_root),
    })
    checks.append({
        "name": "task_dir_exists",
        "ok": task_dir.exists(),
        "detail": str(task_dir),
    })
    checks.append({
        "name": "context_dir_exists",
        "ok": context_dir.exists(),
        "detail": str(context_dir),
    })
    checks.append({
        "name": "output_dir_writable",
        "ok": run_output_dir.exists() and os.access(run_output_dir, os.W_OK),
        "detail": str(run_output_dir),
    })
    model_present = bool(config.agent.model.strip()) if isinstance(config.agent.model, str) else False
    checks.append({
        "name": "model_name_configured",
        "ok": model_present,
        "detail": config.agent.model,
    })
    critical_failures = [check for check in checks if not check["ok"]]
    if critical_failures:
        failed_names = ", ".join(check["name"] for check in critical_failures)
        return ReadinessCheckResult(
            ok=False,
            checks=checks,
            failure_reason=f"Readiness check failed before execution: {failed_names}.",
        )
    return ReadinessCheckResult(ok=True, checks=checks)


def _infer_failure_type(failure_reason: str | None) -> str | None:
    if not failure_reason:
        return None
    lowered = failure_reason.lower()
    if "timed out" in lowered:
        return "timeout"
    if "repeated action loop" in lowered:
        return "repeated_action_loop"
    if "repeated validate_answer failures" in lowered:
        return "validator_stall"
    if "did not submit an answer within max_steps" in lowered:
        return "max_steps"
    if "uncaught error" in lowered:
        return "error"
    if "exited unexpectedly" in lowered:
        return "subprocess_exit"
    if "exited without returning a result" in lowered:
        return "missing_result"
    return "failed"


def _run_single_task_core(
    *,
    task_id: str,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
) -> dict[str, Any]:
    readiness = _perform_readiness_check(task_id=task_id, config=config, run_output_dir=config.run.output_dir)
    if not readiness.ok:
        payload = _failure_run_result_payload(task_id, readiness.failure_reason or "Readiness check failed.")
        payload["failure_type"] = "readiness"
        payload["failure_origin"] = "readiness"
        payload["diagnostics"] = {"readiness_checks": readiness.checks}
        return payload
    public_dataset = DABenchPublicDataset(config.dataset.root_path)
    task = public_dataset.get_task(task_id)

    agent = ReActAgent(
        model=model or build_model_adapter(config),
        tools=tools or create_default_tool_registry(config.harness),
        config=ReActAgentConfig(
            max_steps=config.agent.max_steps,
            max_response_format_retries=config.harness.max_response_format_retries,
            replan_error_streak=config.harness.replan_error_streak,
            budget_warning_fraction=config.harness.budget_warning_fraction,
            harness=config.harness,
        ),
    )
    run_result = agent.run(task)
    payload = run_result.to_dict()
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    diagnostics["readiness_checks"] = readiness.checks
    diagnostics["harness_profile"] = config.harness.profile
    diagnostics["harness_flags"] = {
        "workflow_harness": config.harness.workflow_harness,
        "tool_use_harness": config.harness.tool_use_harness,
        "verification_harness": config.harness.verification_harness,
        "observability_harness": config.harness.observability_harness,
    }
    payload["diagnostics"] = diagnostics
    return payload


def _run_single_task_in_subprocess(
    task_id: str,
    config: AppConfig,
    status_path: str | None,
    queue: multiprocessing.Queue[Any],
) -> None:
    try:
        if status_path is not None:
            os.environ["DABENCH_STATUS_PATH"] = status_path
        queue.put(
            {
                "ok": True,
                "run_result": _run_single_task_core(task_id=task_id, config=config),
            }
        )
    except BaseException as exc:  # noqa: BLE001
        queue.put(
            {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def _run_single_task_with_timeout(*, task_id: str, config: AppConfig, status_path: Path | None) -> dict[str, Any]:
    timeout_seconds = config.run.task_timeout_seconds
    if timeout_seconds <= 0:
        return _run_single_task_core(task_id=task_id, config=config)

    queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_single_task_in_subprocess,
        args=(task_id, config, str(status_path) if status_path is not None else None, queue),
    )
    process.start()
    process.join(timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join()
        payload = _failure_run_result_payload(task_id, f"Task timed out after {timeout_seconds} seconds.")
        payload["phase"] = "timed_out"
        payload["failure_type"] = "timeout"
        payload["failure_origin"] = "execution_timeout"
        snapshot = _load_status_snapshot(status_path)
        if _snapshot_is_completed_success(snapshot):
            return _normalize_completed_success(dict(snapshot))
        return _merge_status_snapshot(payload, snapshot)

    if queue.empty():
        exit_code = process.exitcode
        if exit_code not in (None, 0):
            payload = _failure_run_result_payload(
                task_id,
                f"Task exited unexpectedly with exit code {exit_code}.",
            )
            payload["phase"] = "subprocess_exit"
            payload["exit_code"] = exit_code
            payload["failure_type"] = "subprocess_exit"
            payload["failure_origin"] = "runner_subprocess"
            snapshot = _load_status_snapshot(status_path)
            if _snapshot_is_completed_success(snapshot):
                return _normalize_completed_success(dict(snapshot))
            return _merge_status_snapshot(payload, snapshot)
        payload = _failure_run_result_payload(task_id, "Task exited without returning a result.")
        payload["phase"] = "missing_result"
        payload["failure_type"] = "missing_result"
        payload["failure_origin"] = "runner_subprocess"
        snapshot = _load_status_snapshot(status_path)
        if _snapshot_is_completed_success(snapshot):
            return _normalize_completed_success(dict(snapshot))
        return _merge_status_snapshot(payload, snapshot)

    result = queue.get()
    if result.get("ok"):
        run_result = dict(result["run_result"])
        snapshot = _load_status_snapshot(status_path)
        if _snapshot_is_completed_success(snapshot):
            return _normalize_completed_success(dict(snapshot))
        return _normalize_completed_success(run_result)
    payload = _failure_run_result_payload(task_id, f"Task failed with uncaught error: {result['error']}")
    payload["phase"] = "subprocess_error"
    payload["subprocess_traceback"] = result.get("traceback")
    payload["failure_type"] = "error"
    payload["failure_origin"] = "runner_subprocess"
    snapshot = _load_status_snapshot(status_path)
    if _snapshot_is_completed_success(snapshot):
        return _normalize_completed_success(dict(snapshot))
    return _merge_status_snapshot(payload, snapshot)


def _write_task_outputs(task_id: str, run_output_dir: Path, run_result: dict[str, Any]) -> TaskRunArtifacts:
    task_output_dir = run_output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = task_output_dir / "trace.json"
    _write_json(trace_path, run_result)

    prediction_csv_path: Path | None = None
    answer = run_result.get("answer")
    if isinstance(answer, dict):
        prediction_csv_path = task_output_dir / "prediction.csv"
        _write_csv(
            prediction_csv_path,
            list(answer.get("columns", [])),
            [list(row) for row in answer.get("rows", [])],
        )

    return TaskRunArtifacts(
        task_id=task_id,
        task_output_dir=task_output_dir,
        prediction_csv_path=prediction_csv_path,
        trace_path=trace_path,
        succeeded=bool(run_result.get("succeeded")),
        failure_reason=run_result.get("failure_reason"),
        failure_type=run_result.get("failure_type"),
        failure_origin=run_result.get("failure_origin"),
        step_count=len(run_result.get("steps", [])),
    )


def _task_diagnostics_summary(payload: dict[str, Any]) -> dict[str, Any]:
    diagnostics = payload.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    return {
        "task_id": payload.get("task_id"),
        "succeeded": bool(payload.get("succeeded")),
        "failure_type": payload.get("failure_type"),
        "failure_origin": payload.get("failure_origin"),
        "step_count": len(payload.get("steps", [])),
        "response_format_error_count": diagnostics.get("response_format_error_count", 0),
        "validator_failure_count": diagnostics.get("validator_failure_count", 0),
        "candidate_answer_count": diagnostics.get("candidate_answer_count", 0),
        "action_counts": diagnostics.get("action_counts", {}),
        "error_type_counts": diagnostics.get("error_type_counts", {}),
    }


def _write_run_diagnostics(run_output_dir: Path) -> Path:
    failure_type_counts: Counter[str] = Counter()
    failure_origin_counts: Counter[str] = Counter()
    error_type_counts: Counter[str] = Counter()
    action_counts: Counter[str] = Counter()
    task_diagnostics: list[dict[str, Any]] = []
    total_steps = 0

    for trace_path in sorted(run_output_dir.glob("task_*/trace.json")):
        try:
            payload = json.loads(trace_path.read_text())
        except Exception:  # noqa: BLE001
            continue
        summary = _task_diagnostics_summary(payload)
        task_diagnostics.append(summary)
        total_steps += int(summary.get("step_count", 0))
        failure_type = summary.get("failure_type")
        if isinstance(failure_type, str) and failure_type:
            failure_type_counts[failure_type] += 1
        failure_origin = summary.get("failure_origin")
        if isinstance(failure_origin, str) and failure_origin:
            failure_origin_counts[failure_origin] += 1
        for key, value in dict(summary.get("error_type_counts", {})).items():
            error_type_counts[str(key)] += int(value)
        for key, value in dict(summary.get("action_counts", {})).items():
            action_counts[str(key)] += int(value)

    task_count = len(task_diagnostics)
    payload = {
        "run_id": run_output_dir.name,
        "task_count": task_count,
        "average_step_count": round(total_steps / task_count, 3) if task_count else 0.0,
        "failure_type_counts": dict(sorted(failure_type_counts.items())),
        "failure_origin_counts": dict(sorted(failure_origin_counts.items())),
        "error_type_counts": dict(sorted(error_type_counts.items())),
        "top_action_counts": dict(sorted(action_counts.items())),
        "tasks": task_diagnostics,
    }
    diagnostics_path = run_output_dir / "diagnostics.json"
    _write_json(diagnostics_path, payload)
    return diagnostics_path


def _maybe_write_local_score(run_output_dir: Path, dataset_root: Path) -> dict[str, Any] | None:
    gold_root = dataset_root.parent / "output"
    if not gold_root.exists():
        return None
    run_score = score_run(run_dir=run_output_dir, gold_root=gold_root)
    json_path, csv_path = write_run_score(run_score, run_output_dir / "evaluation")
    return {
        "mean_score": run_score.mean_score,
        "exact_count": run_score.exact_count,
        "task_count": run_score.task_count,
        "summary_json": str(json_path),
        "tasks_csv": str(csv_path),
    }


def _refresh_run_summary(run_output_dir: Path) -> None:
    task_artifacts: list[TaskRunArtifacts] = []
    for trace_path in sorted(run_output_dir.glob("task_*/trace.json")):
        try:
            payload = json.loads(trace_path.read_text())
        except Exception:  # noqa: BLE001
            continue
        task_output_dir = trace_path.parent
        task_id = task_output_dir.name
        prediction_csv_path = task_output_dir / "prediction.csv"
        task_artifacts.append(
            TaskRunArtifacts(
                task_id=task_id,
                task_output_dir=task_output_dir,
                prediction_csv_path=prediction_csv_path if prediction_csv_path.exists() else None,
                trace_path=trace_path,
                succeeded=bool(payload.get("succeeded")),
                failure_reason=payload.get("failure_reason"),
                failure_type=payload.get("failure_type"),
                failure_origin=payload.get("failure_origin"),
                step_count=len(payload.get("steps", [])),
            )
        )
    _write_json(
        run_output_dir / "summary.json",
        {
            "run_id": run_output_dir.name,
            "task_count": len(task_artifacts),
            "succeeded_task_count": sum(1 for artifact in task_artifacts if artifact.succeeded),
            "tasks": [artifact.to_dict() for artifact in task_artifacts],
        },
    )


def run_single_task(
    *,
    task_id: str,
    config: AppConfig,
    run_output_dir: Path,
    model=None,
    tools: ToolRegistry | None = None,
) -> TaskRunArtifacts:
    started_at = perf_counter()
    status_path = run_output_dir / ".status" / f"{task_id}.json"
    if model is None and tools is None:
        run_result = _run_single_task_with_timeout(task_id=task_id, config=config, status_path=status_path)
    else:
        run_result = _run_single_task_core(task_id=task_id, config=config, model=model, tools=tools)
    run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
    run_result = _normalize_completed_success(run_result)
    if run_result.get("failure_type") is None:
        run_result["failure_type"] = _infer_failure_type(run_result.get("failure_reason"))
    if run_result.get("failure_origin") is None and run_result.get("failure_type"):
        default_origin_map = {
            "timeout": "execution_timeout",
            "validator_stall": "verification",
            "repeated_action_loop": "lifecycle_orchestration",
            "max_steps": "lifecycle_orchestration",
            "response_format_error": "model_format",
            "error": "agent_runtime",
            "readiness": "readiness",
            "subprocess_exit": "runner_subprocess",
            "missing_result": "runner_subprocess",
        }
        run_result["failure_origin"] = default_origin_map.get(run_result["failure_type"])
    run_result["status_path"] = str(status_path)
    artifact = _write_task_outputs(task_id, run_output_dir, run_result)
    _refresh_run_summary(run_output_dir)
    _write_run_diagnostics(run_output_dir)
    return artifact


def run_benchmark(
    *,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    limit: int | None = None,
    progress_callback: Callable[[TaskRunArtifacts], None] | None = None,
) -> tuple[Path, list[TaskRunArtifacts]]:
    effective_run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    dataset = DABenchPublicDataset(config.dataset.root_path)
    tasks = dataset.iter_tasks()
    if limit is not None:
        tasks = tasks[:limit]

    effective_workers = config.run.max_workers
    if effective_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if model is not None or tools is not None:
        effective_workers = 1

    task_ids = [task.task_id for task in tasks]

    task_artifacts: list[TaskRunArtifacts]
    if effective_workers == 1:
        shared_model = model or build_model_adapter(config)
        shared_tools = tools or create_default_tool_registry(config.harness)
        task_artifacts = []
        for task_id in task_ids:
            artifact = run_single_task(
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
                model=shared_model,
                tools=shared_tools,
            )
            task_artifacts.append(artifact)
            if progress_callback is not None:
                progress_callback(artifact)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_index = {
                executor.submit(
                    run_single_task,
                    task_id=task_id,
                    config=config,
                    run_output_dir=run_output_dir,
                ): index
                for index, task_id in enumerate(task_ids)
            }
            indexed_artifacts: list[TaskRunArtifacts | None] = [None] * len(task_ids)
            for future in as_completed(future_to_index):
                artifact = future.result()
                indexed_artifacts[future_to_index[future]] = artifact
                if progress_callback is not None:
                    progress_callback(artifact)
            task_artifacts = [artifact for artifact in indexed_artifacts if artifact is not None]

    diagnostics_path = _write_run_diagnostics(run_output_dir)
    local_score_summary = _maybe_write_local_score(run_output_dir, config.dataset.root_path)
    summary_path = run_output_dir / "summary.json"
    _write_json(
        summary_path,
        {
            "run_id": effective_run_id,
            "task_count": len(task_artifacts),
            "succeeded_task_count": sum(1 for artifact in task_artifacts if artifact.succeeded),
            "max_workers": effective_workers,
            "harness_profile": config.harness.profile,
            "harness_flags": {
                "workflow_harness": config.harness.workflow_harness,
                "tool_use_harness": config.harness.tool_use_harness,
                "verification_harness": config.harness.verification_harness,
                "observability_harness": config.harness.observability_harness,
            },
            "diagnostics_path": str(diagnostics_path),
            "local_score": local_score_summary,
            "tasks": [artifact.to_dict() for artifact in task_artifacts],
        },
    )
    return run_output_dir, task_artifacts
