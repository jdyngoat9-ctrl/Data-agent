from __future__ import annotations

import csv
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class DSBenchPreparedDataset:
    input_root: Path
    output_root: Path
    manifest_path: Path
    task_count: int


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _write_csv(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def _reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _link_or_copy(src: Path, dst: Path, *, symlink_context: bool) -> None:
    if dst.exists():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    if symlink_context:
        os.symlink(src, dst, target_is_directory=True)
    else:
        shutil.copytree(src, dst)


def prepare_dsbench_dataset(
    *,
    dsbench_root: Path,
    target_root: Path,
    symlink_context: bool = True,
) -> DSBenchPreparedDataset:
    analysis_root = dsbench_root / "data_analysis"
    source_data_root = analysis_root / "data"
    if not source_data_root.exists():
        raise FileNotFoundError(
            f"Missing DSBench processed data directory: {source_data_root}. "
            "Download and unzip the processed DSBench data first."
        )
    records = _read_jsonl(analysis_root / "data.json")

    input_root = target_root / "input"
    output_root = target_root / "output"
    _reset_directory(input_root)
    _reset_directory(output_root)

    manifest: list[dict[str, Any]] = []
    task_index = 0
    for sample in records:
        challenge_id = str(sample.get("id", "")).strip()
        question_names = sample.get("questions", [])
        answers = sample.get("answers", [])
        if not challenge_id or not isinstance(question_names, list):
            continue
        challenge_data_dir = source_data_root / challenge_id
        if not challenge_data_dir.exists():
            continue
        for question_offset, question_name in enumerate(question_names):
            question_file = challenge_data_dir / f"{question_name}.txt"
            if not question_file.exists():
                continue
            task_index += 1
            task_id = f"task_{task_index}"
            task_input_dir = input_root / task_id
            task_context_dir = task_input_dir / "context"
            task_context_dir.mkdir(parents=True, exist_ok=True)
            question_text = question_file.read_text(encoding="utf-8")

            (task_input_dir / "task.json").write_text(
                json.dumps(
                    {
                        "task_id": task_id,
                        "difficulty": "analysis",
                        "question": question_text,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            (task_context_dir / "question.txt").write_text(question_text, encoding="utf-8")
            metadata = {
                "benchmark": "DSBench",
                "challenge_id": challenge_id,
                "challenge_name": sample.get("name"),
                "question_name": question_name,
                "question_index_within_challenge": question_offset,
                "source_url": sample.get("url"),
                "source_data_dir": str(challenge_data_dir),
            }
            (task_context_dir / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _link_or_copy(
                challenge_data_dir,
                task_context_dir / "source_data",
                symlink_context=symlink_context,
            )

            answer_value = ""
            if question_offset < len(answers):
                answer_value = str(answers[question_offset])
            _write_csv(output_root / task_id / "gold.csv", ["answer"], [[answer_value]])
            manifest.append(
                {
                    "task_id": task_id,
                    "challenge_id": challenge_id,
                    "question_name": question_name,
                    "answer": answer_value,
                }
            )

    manifest_path = target_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return DSBenchPreparedDataset(
        input_root=input_root,
        output_root=output_root,
        manifest_path=manifest_path,
        task_count=task_index,
    )
