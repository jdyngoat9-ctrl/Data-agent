from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
import json

from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AgentConfig, AppConfig, DatasetConfig, RunConfig
from data_agent_baseline.run.runner import TaskRunArtifacts, run_single_task


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).resolve()


def _env_int(name: str, default: int) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    return int(raw_value)


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _build_submission_config(input_root: Path, output_root: Path) -> AppConfig:
    return AppConfig(
        dataset=DatasetConfig(root_path=input_root),
        agent=AgentConfig(
            model=_require_env("MODEL_NAME"),
            api_base=_require_env("MODEL_API_URL"),
            api_key=_require_env("MODEL_API_KEY"),
            max_steps=_env_int("DABENCH_MAX_STEPS", 24),
            temperature=0.0,
        ),
        run=RunConfig(
            output_dir=output_root,
            run_id=None,
            max_workers=_env_int("DABENCH_MAX_WORKERS", 4),
            task_timeout_seconds=_env_int("DABENCH_TASK_TIMEOUT_SECONDS", 600),
        ),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")


def _run_tasks(config: AppConfig, task_ids: list[str], output_root: Path) -> list[TaskRunArtifacts]:
    max_workers = max(config.run.max_workers, 1)
    if max_workers == 1:
        return [
            run_single_task(task_id=task_id, config=config, run_output_dir=output_root)
            for task_id in task_ids
        ]

    artifacts_by_task_id: dict[str, TaskRunArtifacts] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task_id = {
            executor.submit(
                run_single_task,
                task_id=task_id,
                config=config,
                run_output_dir=output_root,
            ): task_id
            for task_id in task_ids
        }
        for future in as_completed(future_to_task_id):
            task_id = future_to_task_id[future]
            artifacts_by_task_id[task_id] = future.result()
            artifact = artifacts_by_task_id[task_id]
            status = "ok" if artifact.succeeded else "fail"
            print(f"[submission] completed {task_id}: {status}", flush=True)

    return [artifacts_by_task_id[task_id] for task_id in task_ids]


def main() -> None:
    started_at = perf_counter()
    input_root = _env_path("DABENCH_INPUT_ROOT", "/input")
    output_root = _env_path("DABENCH_OUTPUT_ROOT", "/output")
    log_root = _env_path("DABENCH_LOG_ROOT", "/logs")
    output_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    config = _build_submission_config(input_root=input_root, output_root=output_root)
    dataset = DABenchPublicDataset(input_root)
    task_ids = dataset.list_task_ids()
    if not task_ids:
        raise RuntimeError(f"No task directories found under input root: {input_root}")

    print(
        "[submission] starting "
        f"tasks={len(task_ids)} input={input_root} output={output_root} "
        f"model={config.agent.model} max_workers={config.run.max_workers}",
        flush=True,
    )
    artifacts = _run_tasks(config=config, task_ids=task_ids, output_root=output_root)
    elapsed_seconds = round(perf_counter() - started_at, 3)

    summary = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_root": str(input_root),
        "output_root": str(output_root),
        "task_count": len(artifacts),
        "succeeded_task_count": sum(1 for artifact in artifacts if artifact.succeeded),
        "elapsed_seconds": elapsed_seconds,
        "tasks": [artifact.to_dict() for artifact in artifacts],
    }
    _write_json(output_root / "submission_summary.json", summary)
    _write_json(log_root / "submission_summary.json", summary)
    print(
        "[submission] finished "
        f"succeeded={summary['succeeded_task_count']}/{summary['task_count']} "
        f"elapsed={elapsed_seconds}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
