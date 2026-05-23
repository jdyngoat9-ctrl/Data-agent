import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from data_agent_baseline.benchmark.dsbench_adapter import prepare_dsbench_dataset
from data_agent_baseline.benchmark.experiment import experiment_run_id, normalize_harness_profile
from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import load_app_config
from data_agent_baseline.harness import resolve_harness_config
from data_agent_baseline.evaluation.scorer import score_run, write_run_score
from data_agent_baseline.profiling.context_profiler import profile_context
from data_agent_baseline.run.runner import TaskRunArtifacts, create_run_output_dir, run_benchmark, run_single_task
from data_agent_baseline.tools.filesystem import list_context_tree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACT_RUNS_DIR = ARTIFACTS_DIR / "runs"

app = typer.Typer(add_completion=False, no_args_is_help=False)
console = Console()


def _status_value(path: Path) -> str:
    return "present" if path.exists() else "missing"


def _format_compact_rate(completed_count: int, elapsed_seconds: float) -> str:
    if completed_count <= 0 or elapsed_seconds <= 0:
        return "rate=0.0 task/min"
    return f"rate={(completed_count / elapsed_seconds) * 60:.1f} task/min"


def _format_last_task(artifact: TaskRunArtifacts | None) -> str:
    if artifact is None:
        return "last=-"
    status = "ok" if artifact.succeeded else "fail"
    return f"last={artifact.task_id} ({status})"


def _build_compact_progress_fields(
    *,
    completed_count: int,
    succeeded_count: int,
    failed_count: int,
    task_total: int,
    max_workers: int,
    elapsed_seconds: float,
    last_artifact: TaskRunArtifacts | None,
) -> dict[str, str]:
    remaining_count = max(task_total - completed_count, 0)
    running_count = min(max_workers, remaining_count)
    queued_count = max(remaining_count - running_count, 0)
    return {
        "ok": str(succeeded_count),
        "fail": str(failed_count),
        "run": str(running_count),
        "queue": str(queued_count),
        "speed": _format_compact_rate(completed_count, elapsed_seconds),
        "last": _format_last_task(last_artifact),
    }


@app.callback()
def cli() -> None:
    """Utilities for working with the local DABench baseline project."""


@app.command()
def status(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
) -> None:
    """Show the local project layout and public dataset presence."""
    app_config = load_app_config(config)
    config_path = config.resolve()
    public_dataset = DABenchPublicDataset(app_config.dataset.root_path)

    table = Table(title="DABench Baseline Status")
    table.add_column("Item")
    table.add_column("Path")
    table.add_column("State")

    table.add_row("project_root", str(PROJECT_ROOT), "ready")
    table.add_row("data_dir", str(DATA_DIR), _status_value(DATA_DIR))
    table.add_row("configs_dir", str(CONFIGS_DIR), _status_value(CONFIGS_DIR))
    table.add_row("artifacts_dir", str(ARTIFACTS_DIR), _status_value(ARTIFACTS_DIR))
    table.add_row("runs_dir", str(ARTIFACT_RUNS_DIR), _status_value(ARTIFACT_RUNS_DIR))
    table.add_row("dataset_root", str(app_config.dataset.root_path), _status_value(app_config.dataset.root_path))
    table.add_row("config_path", str(config_path), _status_value(config_path))

    console.print(table)

    if public_dataset.exists:
        console.print(f"Public tasks: {len(public_dataset.list_task_ids())}")
        counts = public_dataset.task_counts()
        if counts:
            rendered_counts = ", ".join(
                f"{difficulty}={count}" for difficulty, count in sorted(counts.items())
            )
            console.print(f"Public task counts: {rendered_counts}")


@app.command("inspect-task")
def inspect_task(
    task_id: str,
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
) -> None:
    """Show task metadata and available context files."""
    app_config = load_app_config(config)
    dataset = DABenchPublicDataset(app_config.dataset.root_path)
    task = dataset.get_task(task_id)
    console.print(f"Task: {task.task_id}")
    console.print(f"Difficulty: {task.difficulty}")
    console.print(f"Question: {task.question}")
    context_listing = list_context_tree(task)
    table = Table(title=f"Context Files for {task.task_id}")
    table.add_column("Path")
    table.add_column("Kind")
    table.add_column("Size")
    for entry in context_listing["entries"]:
        table.add_row(str(entry["path"]), str(entry["kind"]), str(entry["size"] or ""))
    console.print(table)


@app.command("profile-task")
def profile_task(
    task_id: str,
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
    output: Path | None = typer.Option(None, help="Optional JSON output path."),
) -> None:
    """Generate a compact deterministic profile for one task context."""
    app_config = load_app_config(config)
    dataset = DABenchPublicDataset(app_config.dataset.root_path)
    task = dataset.get_task(task_id)
    profile = profile_context(task)
    rendered = json.dumps(profile, ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n")
        console.print(f"Profile written: {output}")
    else:
        console.print(rendered)


@app.command("run-task")
def run_task_command(
    task_id: str,
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
) -> None:
    """Run the ReAct baseline on one task."""
    app_config = load_app_config(config)
    try:
        _, run_output_dir = create_run_output_dir(app_config.run.output_dir, run_id=app_config.run.run_id)
    except (ValueError, FileExistsError) as exc:
        raise typer.BadParameter(str(exc), param_hint="run.run_id") from exc
    artifacts = run_single_task(task_id=task_id, config=app_config, run_output_dir=run_output_dir)

    console.print(f"Run output: {run_output_dir}")
    console.print(f"Task output: {artifacts.task_output_dir}")
    if artifacts.prediction_csv_path is not None:
        console.print(f"Prediction CSV: {artifacts.prediction_csv_path}")
    else:
        console.print("Prediction CSV: not generated")
    if artifacts.failure_reason is not None:
        console.print(f"Failure: {artifacts.failure_reason}")


@app.command("run-benchmark")
def run_benchmark_command(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
    limit: int | None = typer.Option(None, min=1, help="Maximum number of tasks to run."),
) -> None:
    """Run the ReAct baseline on multiple tasks from the config selection."""
    app_config = load_app_config(config)
    dataset = DABenchPublicDataset(app_config.dataset.root_path)
    task_total = len(dataset.iter_tasks())
    if limit is not None:
        task_total = min(task_total, limit)
    effective_workers = app_config.run.max_workers

    progress_columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]|[/dim]"),
        TextColumn("[green]ok={task.fields[ok]}[/green]"),
        TextColumn("[red]fail={task.fields[fail]}[/red]"),
        TextColumn("[cyan]run={task.fields[run]}[/cyan]"),
        TextColumn("[yellow]queue={task.fields[queue]}[/yellow]"),
        TextColumn("[dim]|[/dim]"),
        TextColumn("{task.fields[speed]}"),
        TextColumn("[dim]| elapsed[/dim]"),
        TimeElapsedColumn(),
        TextColumn("[dim]| eta[/dim]"),
        TimeRemainingColumn(),
        TextColumn("[dim]|[/dim]"),
        TextColumn("{task.fields[last]}"),
    ]
    with Progress(*progress_columns, console=console) as progress:
        progress_task_id = progress.add_task(
            "Benchmark",
            total=task_total,
            completed=0,
            **_build_compact_progress_fields(
                completed_count=0,
                succeeded_count=0,
                failed_count=0,
                task_total=task_total,
                max_workers=effective_workers,
                elapsed_seconds=0.0,
                last_artifact=None,
            ),
        )

        completion_count = 0
        succeeded_count = 0
        failed_count = 0
        start_time = perf_counter()

        def on_task_complete(artifact) -> None:
            nonlocal completion_count, succeeded_count, failed_count
            completion_count += 1
            if artifact.succeeded:
                succeeded_count += 1
            else:
                failed_count += 1
            progress.update(
                progress_task_id,
                completed=completion_count,
                description="Benchmark",
                refresh=True,
                **_build_compact_progress_fields(
                    completed_count=completion_count,
                    succeeded_count=succeeded_count,
                    failed_count=failed_count,
                    task_total=task_total,
                    max_workers=effective_workers,
                    elapsed_seconds=perf_counter() - start_time,
                    last_artifact=artifact,
                ),
            )

        try:
            run_output_dir, artifacts = run_benchmark(
                config=app_config,
                limit=limit,
                progress_callback=on_task_complete,
            )
        except (ValueError, FileExistsError) as exc:
            raise typer.BadParameter(str(exc), param_hint="run.run_id") from exc
        progress.update(
            progress_task_id,
            completed=task_total,
            description="Benchmark",
            refresh=True,
            **_build_compact_progress_fields(
                completed_count=task_total,
                succeeded_count=succeeded_count,
                failed_count=failed_count,
                task_total=task_total,
                max_workers=effective_workers,
                elapsed_seconds=perf_counter() - start_time,
                last_artifact=artifacts[-1] if artifacts else None,
            ),
        )
    console.print(f"Run output: {run_output_dir}")
    console.print(f"Tasks attempted: {len(artifacts)}")
    console.print(f"Succeeded tasks: {sum(1 for item in artifacts if item.succeeded)}")
    summary_path = run_output_dir / "summary.json"
    if summary_path.exists():
        try:
            payload = json.loads(summary_path.read_text())
        except Exception:  # noqa: BLE001
            payload = {}
        diagnostics_path = payload.get("diagnostics_path")
        if diagnostics_path:
            console.print(f"Diagnostics: {diagnostics_path}")
        local_score = payload.get("local_score")
        if isinstance(local_score, dict):
            console.print(f"Local mean score: {local_score.get('mean_score')}")
            console.print(f"Local exact count: {local_score.get('exact_count')}/{local_score.get('task_count')}")


@app.command("run-benchmark-profile")
def run_benchmark_profile_command(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="YAML config path."),
    harness_profile: str = typer.Option(..., help="baseline|workflow|tool_use|verification|observability|full"),
    limit: int | None = typer.Option(None, min=1, help="Maximum number of tasks to run."),
    run_id_prefix: str | None = typer.Option(None, help="Optional run_id prefix."),
) -> None:
    """Run one benchmark with an explicit harness profile."""
    app_config = load_app_config(config)
    normalized_profile = normalize_harness_profile(harness_profile)
    harness = resolve_harness_config(
        profile=normalized_profile,
        max_response_format_retries=app_config.harness.max_response_format_retries,
        replan_error_streak=app_config.harness.replan_error_streak,
        budget_warning_fraction=app_config.harness.budget_warning_fraction,
    )
    app_config = replace(
        app_config,
        run=replace(
            app_config.run,
            run_id=experiment_run_id("dabench", normalized_profile, run_id_prefix),
        ),
        harness=harness,
    )
    dataset = DABenchPublicDataset(app_config.dataset.root_path)
    task_total = len(dataset.iter_tasks())
    if limit is not None:
        task_total = min(task_total, limit)
    effective_workers = app_config.run.max_workers

    progress_columns = [
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TextColumn("[dim]|[/dim]"),
        TextColumn("[green]ok={task.fields[ok]}[/green]"),
        TextColumn("[red]fail={task.fields[fail]}[/red]"),
        TextColumn("[cyan]run={task.fields[run]}[/cyan]"),
        TextColumn("[yellow]queue={task.fields[queue]}[/yellow]"),
        TextColumn("[dim]|[/dim]"),
        TextColumn("{task.fields[speed]}"),
        TextColumn("[dim]| elapsed[/dim]"),
        TimeElapsedColumn(),
        TextColumn("[dim]| eta[/dim]"),
        TimeRemainingColumn(),
        TextColumn("[dim]|[/dim]"),
        TextColumn("{task.fields[last]}"),
    ]
    with Progress(*progress_columns, console=console) as progress:
        progress_task_id = progress.add_task(
            f"Benchmark[{normalized_profile}]",
            total=task_total,
            completed=0,
            **_build_compact_progress_fields(
                completed_count=0,
                succeeded_count=0,
                failed_count=0,
                task_total=task_total,
                max_workers=effective_workers,
                elapsed_seconds=0.0,
                last_artifact=None,
            ),
        )
        completion_count = 0
        succeeded_count = 0
        failed_count = 0
        start_time = perf_counter()

        def on_task_complete(artifact) -> None:
            nonlocal completion_count, succeeded_count, failed_count
            completion_count += 1
            if artifact.succeeded:
                succeeded_count += 1
            else:
                failed_count += 1
            progress.update(
                progress_task_id,
                completed=completion_count,
                description=f"Benchmark[{normalized_profile}]",
                refresh=True,
                **_build_compact_progress_fields(
                    completed_count=completion_count,
                    succeeded_count=succeeded_count,
                    failed_count=failed_count,
                    task_total=task_total,
                    max_workers=effective_workers,
                    elapsed_seconds=perf_counter() - start_time,
                    last_artifact=artifact,
                ),
            )

        run_output_dir, artifacts = run_benchmark(
            config=app_config,
            limit=limit,
            progress_callback=on_task_complete,
        )
        progress.update(
            progress_task_id,
            completed=task_total,
            description=f"Benchmark[{normalized_profile}]",
            refresh=True,
            **_build_compact_progress_fields(
                completed_count=task_total,
                succeeded_count=succeeded_count,
                failed_count=failed_count,
                task_total=task_total,
                max_workers=effective_workers,
                elapsed_seconds=perf_counter() - start_time,
                last_artifact=artifacts[-1] if artifacts else None,
            ),
        )
    console.print(f"Harness profile: {normalized_profile}")
    console.print(f"Run output: {run_output_dir}")
    console.print(f"Tasks attempted: {len(artifacts)}")
    console.print(f"Succeeded tasks: {sum(1 for item in artifacts if item.succeeded)}")


@app.command("prepare-dsbench")
def prepare_dsbench_command(
    dsbench_root: Path = typer.Option(..., exists=True, file_okay=False, help="Path to cloned DSBench repo."),
    output_root: Path = typer.Option(..., file_okay=False, help="Target directory for converted DSBench tasks."),
    copy_context: bool = typer.Option(False, help="Copy challenge files instead of symlinking them."),
) -> None:
    """Convert DSBench data-analysis tasks into the local task directory format."""
    prepared = prepare_dsbench_dataset(
        dsbench_root=dsbench_root,
        target_root=output_root,
        symlink_context=not copy_context,
    )
    console.print(f"Prepared DSBench input: {prepared.input_root}")
    console.print(f"Prepared DSBench gold: {prepared.output_root}")
    console.print(f"Manifest: {prepared.manifest_path}")
    console.print(f"Task count: {prepared.task_count}")


@app.command("score-run")
def score_run_command(
    run_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Run directory to score."),
    gold_root: Path = typer.Option(
        DATA_DIR / "public" / "output",
        exists=True,
        file_okay=False,
        help="Directory containing task_<id>/gold.csv files.",
    ),
    task_id: list[str] | None = typer.Option(None, help="Optional task id filter."),
    penalty_weight: float = typer.Option(0.2, help="Extra-column penalty lambda for official-style local scoring."),
    output_dir: Path | None = typer.Option(None, help="Directory for score_summary.json and score_tasks.csv."),
) -> None:
    """Score public demo predictions against local gold.csv files."""
    run_score = score_run(
        run_dir=run_dir,
        gold_root=gold_root,
        task_ids=task_id,
        penalty_weight=penalty_weight,
    )
    effective_output_dir = output_dir or (run_dir / "evaluation")
    json_path, csv_path = write_run_score(run_score, effective_output_dir)

    table = Table(title="DABench Local Score")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("run_dir", str(run_dir))
    table.add_row("task_count", str(run_score.task_count))
    table.add_row("exact_count", str(run_score.exact_count))
    table.add_row("missing_prediction_count", str(run_score.missing_prediction_count))
    table.add_row("malformed_prediction_count", str(run_score.malformed_prediction_count))
    table.add_row("mean_score", str(run_score.mean_score))
    table.add_row("summary_json", str(json_path))
    table.add_row("tasks_csv", str(csv_path))
    console.print(table)

    status_counts: dict[str, int] = {}
    for task in run_score.tasks:
        status_counts[task.status] = status_counts.get(task.status, 0) + 1
    status_table = Table(title="Status Counts")
    status_table.add_column("Status")
    status_table.add_column("Count")
    for status, count in sorted(status_counts.items()):
        status_table.add_row(status, str(count))
    console.print(status_table)


def main() -> None:
    app()
