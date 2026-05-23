from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


DATASET_ORDER = [
    "bookreview",
    "crmarenapro",
    "DEPS_DEV_V1",
    "GITHUB_REPOS",
    "googlelocal",
    "PANCANCER_ATLAS",
    "PATENTS",
    "stockindex",
    "stockmarket",
    "yelp",
    "agnews",
    "music_brainz_20k",
]


@dataclass(frozen=True, slots=True)
class RunRecord:
    dataset: str
    query_id: int
    run: int
    root_name: str
    final_result: str
    terminate_reason: str | None
    is_valid: bool
    validation_reason: str | None
    log_dir: str


def _load_validate_fn(query_dir: Path):
    validate_py = query_dir / "validate.py"
    spec = importlib.util.spec_from_file_location(f"validate_{query_dir.name}", str(validate_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load validate.py at {validate_py}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "validate"):
        raise RuntimeError(f"validate.py does not define validate() at {validate_py}")
    return module.validate


def _run_agent(
    *,
    dab_root: Path,
    dataset: str,
    query_id: int,
    llm: str,
    iterations: int,
    use_hints: bool,
    root_name: str,
) -> Path:
    cmd = [
        sys.executable,
        "run_agent.py",
        "--dataset",
        dataset,
        "--query_id",
        str(query_id),
        "--llm",
        llm,
        "--iterations",
        str(iterations),
        "--root_name",
        root_name,
    ]
    if use_hints:
        cmd.append("--use_hints")
    subprocess.run(cmd, cwd=dab_root, check=True)
    return dab_root / f"query_{dataset}" / f"query{query_id}" / "logs" / "data_agent" / root_name


def _discover_queries(dab_root: Path, dataset: str) -> list[int]:
    dataset_dir = dab_root / f"query_{dataset}"
    query_ids: list[int] = []
    for query_dir in sorted(dataset_dir.glob("query*")):
        if not query_dir.is_dir():
            continue
        match = re.fullmatch(r"query(\d+)", query_dir.name)
        if match:
            query_ids.append(int(match.group(1)))
    return query_ids


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the official DataAgentBench benchmark.")
    parser.add_argument("--dab-root", required=True, help="Path to the official DataAgentBench repo.")
    parser.add_argument("--llm", required=True, help="Deployment name passed to run_agent.py.")
    parser.add_argument("--iterations", type=int, default=100, help="Maximum agent iterations.")
    parser.add_argument("--runs", type=int, default=5, help="Trials per query.")
    parser.add_argument("--use-hints", action="store_true", help="Use hint-augmented DB descriptions.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=DATASET_ORDER,
        help="Optional subset of datasets to run.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory for a local summary JSON file.",
    )
    args = parser.parse_args()

    dab_root = Path(args.dab_root).expanduser().resolve()
    if not (dab_root / "run_agent.py").exists():
        raise FileNotFoundError(f"Missing run_agent.py under {dab_root}")

    all_records: list[RunRecord] = []
    for dataset in args.datasets:
        query_ids = _discover_queries(dab_root, dataset)
        if not query_ids:
            continue
        for query_id in query_ids:
            query_dir = dab_root / f"query_{dataset}" / f"query{query_id}"
            validate = _load_validate_fn(query_dir)
            for run_idx in range(args.runs):
                root_name = f"codex_{dataset}_q{query_id}_r{run_idx}"
                log_dir = _run_agent(
                    dab_root=dab_root,
                    dataset=dataset,
                    query_id=query_id,
                    llm=args.llm,
                    iterations=args.iterations,
                    use_hints=args.use_hints,
                    root_name=root_name,
                )
                final_agent = log_dir / "final_agent.json"
                payload = json.loads(final_agent.read_text())
                final_result = str(payload.get("final_result", ""))
                terminate_reason = payload.get("terminate_reason")
                if terminate_reason == "no_tool_call":
                    validation = {"is_valid": False, "reason": "no_tool_call"}
                else:
                    validation = validate(query_dir, final_result, terminate_reason)
                all_records.append(
                    RunRecord(
                        dataset=dataset,
                        query_id=query_id,
                        run=run_idx,
                        root_name=root_name,
                        final_result=final_result,
                        terminate_reason=terminate_reason,
                        is_valid=bool(validation.get("is_valid")),
                        validation_reason=validation.get("reason"),
                        log_dir=str(log_dir),
                    )
                )
                print(
                    f"[dab] {dataset}/query{query_id} run={run_idx} "
                    f"valid={all_records[-1].is_valid} "
                    f"reason={all_records[-1].validation_reason}",
                    flush=True,
                )

    pass1_by_query: dict[str, bool] = {}
    for record in all_records:
        key = f"{record.dataset}/query{record.query_id}"
        pass1_by_query[key] = pass1_by_query.get(key, False) or record.is_valid

    dataset_summary: dict[str, dict[str, float]] = {}
    for dataset in args.datasets:
        dataset_records = [record for record in all_records if record.dataset == dataset]
        if not dataset_records:
            continue
        dataset_query_keys = sorted({f"{record.dataset}/query{record.query_id}" for record in dataset_records})
        dataset_summary[dataset] = {
            "single_run_accuracy": round(
                sum(1 for record in dataset_records if record.is_valid) / len(dataset_records),
                6,
            ),
            "pass@1": round(
                sum(1 for key in dataset_query_keys if pass1_by_query.get(key, False)) / len(dataset_query_keys),
                6,
            ),
            "queries": float(len(dataset_query_keys)),
        }

    overall_query_keys = sorted(pass1_by_query)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dab_root": str(dab_root),
        "llm": args.llm,
        "iterations": args.iterations,
        "runs_per_query": args.runs,
        "use_hints": args.use_hints,
        "record_count": len(all_records),
        "pass1_overall": round(
            sum(1 for key in overall_query_keys if pass1_by_query.get(key, False)) / len(overall_query_keys),
            6,
        ) if overall_query_keys else 0.0,
        "single_run_accuracy": round(
            sum(1 for record in all_records if record.is_valid) / len(all_records),
            6,
        ) if all_records else 0.0,
        "dataset_summary": dataset_summary,
        "records": [record.__dict__ for record in all_records],
    }

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (dab_root / "results" / f"codex_{summary['timestamp_utc'].replace(':', '').replace('-', '')}")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "official_dab_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[dab] summary written to {summary_path}", flush=True)
    print(json.dumps(summary["dataset_summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"[dab] overall pass@1={summary['pass1_overall']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
