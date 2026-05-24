from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import traceback
from dataclasses import dataclass
from datetime import datetime
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import yaml

from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AgentConfig, AppConfig, DatasetConfig, RunConfig
from data_agent_baseline.profiling.context_profiler import profile_context
from data_agent_baseline.run.runner import create_run_output_dir, run_single_task

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_ROOT = PROJECT_ROOT / "demo"
STATIC_ROOT = DEMO_ROOT / "static"
WORKSPACE_ROOT = PROJECT_ROOT / "artifacts" / "demo"
UPLOAD_ROOT = WORKSPACE_ROOT / "uploads"
RUN_ROOT = WORKSPACE_ROOT / "runs"

MAX_UPLOAD_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DemoDataset:
    upload_id: str
    root_path: Path


@dataclass(frozen=True, slots=True)
class UploadedFile:
    filename: str
    content: bytes


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _safe_upload_id(raw_value: str) -> str:
    allowed = []
    for char in raw_value.strip():
        if char.isalnum() or char in {"-", "_"}:
            allowed.append(char)
    normalized = "".join(allowed)
    if not normalized:
        raise ValueError("upload_id is empty.")
    return normalized


def _safe_task_id(raw_value: str) -> str:
    normalized = raw_value.strip()
    if not normalized.startswith("task_"):
        raise ValueError("task_id must start with task_.")
    if any(char in normalized for char in ("/", "\\", "\x00")):
        raise ValueError("task_id must be a directory name, not a path.")
    return normalized


def _ensure_demo_dirs() -> None:
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)


def _write_json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _write_text_response(handler: BaseHTTPRequestHandler, status: int, text: str) -> None:
    body = text.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/plain; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _copy_tree_contents(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        destination = target / child.name
        if child.is_dir():
            shutil.copytree(child, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(child, destination)


def _has_task_json(path: Path) -> bool:
    return (path / "task.json").is_file() and (path / "context").is_dir()


def _task_dirs_under(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    return sorted(
        [child for child in path.iterdir() if child.is_dir() and child.name.startswith("task_") and _has_task_json(child)],
        key=lambda item: item.name,
    )


def _find_dataset_root(path: Path) -> Path:
    if _has_task_json(path):
        return path.parent
    if _task_dirs_under(path):
        return path

    input_dir = path / "data" / "public" / "input"
    if _task_dirs_under(input_dir):
        return input_dir

    public_input = path / "public" / "input"
    if _task_dirs_under(public_input):
        return public_input

    input_child = path / "input"
    if _task_dirs_under(input_child):
        return input_child

    candidates = []
    for child in path.rglob("task.json"):
        task_dir = child.parent
        if task_dir.name.startswith("task_") and (task_dir / "context").is_dir():
            candidates.append(task_dir.parent)
    if candidates:
        candidates.sort(key=lambda candidate: len(candidate.parts))
        return candidates[0]
    raise ValueError("No DABench task directory found. Expected task_<id>/task.json and task_<id>/context/.")


def _dataset_summary(dataset: DABenchPublicDataset, upload_id: str) -> dict[str, Any]:
    tasks = []
    for task in dataset.iter_tasks():
        profile = profile_context(
            task,
            max_csv_rows=2,
            max_doc_chars=500,
            max_json_chars=700,
            max_distinct_values=3,
        )
        tasks.append(
            {
                "task_id": task.task_id,
                "difficulty": task.difficulty,
                "question": task.question,
                "file_count": len(profile["files"]),
                "file_kind_counts": profile["file_kind_counts"],
                "primary_route": profile["primary_route"],
            }
        )
    return {
        "upload_id": upload_id,
        "root_path": str(dataset.root_dir),
        "task_count": len(tasks),
        "task_counts": dataset.task_counts(),
        "tasks": tasks,
    }


def _safe_upload_path(raw_filename: str) -> Path:
    parts = []
    for raw_part in Path(raw_filename).parts:
        if raw_part in {"", ".", ".."}:
            continue
        clean_part = "".join(
            char if char.isalnum() or char in {" ", ".", "-", "_"} else "_"
            for char in raw_part
        ).strip()
        if clean_part:
            parts.append(clean_part)
    if not parts:
        raise ValueError("Upload contains an empty filename.")
    return Path(*parts)


def _save_upload_file(upload_file: UploadedFile, target_root: Path) -> None:
    if not upload_file.filename:
        return
    if len(upload_file.content) > MAX_UPLOAD_BYTES:
        raise ValueError("One uploaded file exceeds 512 MB.")
    target_path = target_root / _safe_upload_path(upload_file.filename)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(upload_file.content)


def _normalize_dataset_root(source_root: Path, upload_id: str) -> dict[str, Any]:
    dataset_root = _find_dataset_root(source_root)
    normalized_root = UPLOAD_ROOT / upload_id / "input"
    if _has_task_json(dataset_root):
        normalized_task_dir = normalized_root / dataset_root.name
        shutil.copytree(dataset_root, normalized_task_dir)
    elif dataset_root == normalized_root:
        pass
    else:
        _copy_tree_contents(dataset_root, normalized_root)

    dataset = DABenchPublicDataset(normalized_root)
    if not dataset.list_task_ids():
        raise ValueError("Upload parsed successfully but no task_<id> directories were found.")
    return _dataset_summary(dataset, upload_id)


def _save_upload(upload_files: list[UploadedFile]) -> dict[str, Any]:
    if not upload_files:
        raise ValueError("Missing dataset files. Select the public/input directory or one task_<id> directory.")

    upload_id = uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / upload_id
    raw_dir = upload_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=False)

    for upload_file in upload_files:
        _save_upload_file(upload_file, raw_dir)
    return _normalize_dataset_root(raw_dir, upload_id)


def _parse_multipart_files(content_type: str, body: bytes) -> list[UploadedFile]:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    )
    if not message.is_multipart():
        raise ValueError("Expected multipart/form-data body.")

    files: list[UploadedFile] = []
    for part in message.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        field_name = part.get_param("name", header="content-disposition")
        if field_name not in {"dataset_files", "dataset"}:
            continue
        filename = part.get_filename()
        if not filename:
            continue
        files.append(UploadedFile(filename=filename, content=part.get_payload(decode=True) or b""))
    return files


def _load_project_public_dataset() -> dict[str, Any]:
    public_input = PROJECT_ROOT / "data" / "public" / "input"
    if not public_input.is_dir():
        raise FileNotFoundError(
            "Local public dataset is missing. Download the Phase 1 Demo Dataset and place it under data/public/input."
        )
    upload_id = "project_public"
    upload_dir = UPLOAD_ROOT / upload_id
    normalized_root = upload_dir / "input"
    if normalized_root.exists():
        shutil.rmtree(normalized_root)
    normalized_root.parent.mkdir(parents=True, exist_ok=True)
    _copy_tree_contents(public_input, normalized_root)
    dataset = DABenchPublicDataset(normalized_root)
    return _dataset_summary(dataset, upload_id)


def _demo_dataset(upload_id: str) -> DemoDataset:
    safe_id = _safe_upload_id(upload_id)
    root_path = UPLOAD_ROOT / safe_id / "input"
    if not root_path.is_dir():
        raise FileNotFoundError(f"Upload not found: {safe_id}")
    return DemoDataset(upload_id=safe_id, root_path=root_path)


def _task_profile(upload_id: str, task_id: str) -> dict[str, Any]:
    demo_dataset = _demo_dataset(upload_id)
    dataset = DABenchPublicDataset(demo_dataset.root_path)
    task = dataset.get_task(_safe_task_id(task_id))
    return profile_context(task)


def _load_demo_config(payload: dict[str, Any], dataset_root: Path, task_id: str) -> AppConfig:
    model = str(payload.get("model") or os.environ.get("MODEL_NAME") or "gpt-4.1-mini")
    api_base = str(payload.get("api_base") or os.environ.get("MODEL_API_URL") or "https://api.openai.com/v1")
    api_key = str(
        payload.get("api_key")
        or os.environ.get("MODEL_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )
    max_steps = int(payload.get("max_steps") or os.environ.get("DABENCH_MAX_STEPS") or 16)
    timeout_seconds = int(payload.get("timeout_seconds") or os.environ.get("DABENCH_TASK_TIMEOUT_SECONDS") or 600)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"demo_{_safe_task_id(task_id)}_{timestamp}_{uuid4().hex[:6]}"
    return AppConfig(
        dataset=DatasetConfig(root_path=dataset_root),
        agent=AgentConfig(
            model=model,
            api_base=api_base,
            api_key=api_key,
            max_steps=max_steps,
            temperature=float(payload.get("temperature") or 0.0),
        ),
        run=RunConfig(
            output_dir=RUN_ROOT,
            run_id=run_id,
            max_workers=1,
            task_timeout_seconds=timeout_seconds,
        ),
    )


def _read_csv_preview(path: Path, *, max_chars: int = 12000) -> str | None:
    if not path.exists():
        return None
    text = path.read_text(errors="replace")
    return text[:max_chars]


def _trace_summary(trace_path: Path) -> dict[str, Any] | None:
    if not trace_path.exists():
        return None
    payload = json.loads(trace_path.read_text())
    steps = payload.get("steps")
    compact_steps = []
    if isinstance(steps, list):
        for index, step in enumerate(steps[:40], start=1):
            if not isinstance(step, dict):
                continue
            compact_steps.append(
                {
                    "index": index,
                    "thought": step.get("thought"),
                    "action": step.get("action"),
                    "ok": step.get("ok"),
                    "action_input": step.get("action_input"),
                    "observation": step.get("observation"),
                }
            )
    return {
        "task_id": payload.get("task_id"),
        "succeeded": payload.get("succeeded"),
        "failure_reason": payload.get("failure_reason"),
        "failure_type": payload.get("failure_type"),
        "phase": payload.get("phase"),
        "answer": payload.get("answer"),
        "diagnostics": payload.get("diagnostics"),
        "steps": compact_steps,
        "e2e_elapsed_seconds": payload.get("e2e_elapsed_seconds"),
    }


def _run_task(upload_id: str, task_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    demo_dataset = _demo_dataset(upload_id)
    safe_task_id = _safe_task_id(task_id)
    config = _load_demo_config(payload, demo_dataset.root_path, safe_task_id)

    run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)
    artifact = run_single_task(task_id=safe_task_id, config=config, run_output_dir=run_output_dir)
    return {
        "run_id": run_id,
        "run_output_dir": str(run_output_dir),
        "task_output_dir": str(artifact.task_output_dir),
        "succeeded": artifact.succeeded,
        "failure_reason": artifact.failure_reason,
        "step_count": artifact.step_count,
        "prediction_csv": _read_csv_preview(artifact.prediction_csv_path) if artifact.prediction_csv_path else None,
        "trace": _trace_summary(artifact.trace_path),
    }


def _write_local_config(payload: dict[str, Any]) -> dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "react_baseline.local.yaml"
    current = {}
    if config_path.exists():
        current = yaml.safe_load(config_path.read_text()) or {}

    current.setdefault("dataset", {})["root_path"] = "data/public/input"
    current["agent"] = {
        "model": str(payload.get("model") or os.environ.get("MODEL_NAME") or "gpt-4.1-mini"),
        "api_base": str(payload.get("api_base") or os.environ.get("MODEL_API_URL") or "https://api.openai.com/v1"),
        "api_key": str(payload.get("api_key") or ""),
        "max_steps": int(payload.get("max_steps") or 16),
        "temperature": float(payload.get("temperature") or 0.0),
    }
    current["run"] = {
        "output_dir": "artifacts/runs",
        "run_id": None,
        "max_workers": 1,
        "task_timeout_seconds": int(payload.get("timeout_seconds") or 600),
    }
    config_path.write_text(yaml.safe_dump(current, sort_keys=False, allow_unicode=True))
    return {"config_path": str(config_path)}


class DemoRequestHandler(BaseHTTPRequestHandler):
    server_version = "DataAgentDemo/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[demo] {self.address_string()} - {format % args}")

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._serve_static(STATIC_ROOT / "index.html")
                return
            if parsed.path.startswith("/static/"):
                relative = parsed.path.removeprefix("/static/")
                self._serve_static((STATIC_ROOT / relative).resolve())
                return
            if parsed.path == "/api/health":
                _write_json_response(self, HTTPStatus.OK, {"ok": True, "project_root": str(PROJECT_ROOT)})
                return
            if parsed.path == "/api/project-public":
                _write_json_response(self, HTTPStatus.OK, {"dataset": _load_project_public_dataset()})
                return
            if parsed.path == "/api/profile":
                params = parse_qs(parsed.query)
                upload_id = params.get("upload_id", [""])[0]
                task_id = params.get("task_id", [""])[0]
                _write_json_response(self, HTTPStatus.OK, {"profile": _task_profile(upload_id, task_id)})
                return
            _write_text_response(self, HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:  # noqa: BLE001
            self._write_error(exc)

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/api/upload":
                self._handle_upload()
                return
            if parsed.path == "/api/run":
                payload = self._read_json_body()
                upload_id = str(payload.get("upload_id") or "")
                task_id = str(payload.get("task_id") or "")
                _write_json_response(self, HTTPStatus.OK, {"result": _run_task(upload_id, task_id, payload)})
                return
            if parsed.path == "/api/config":
                payload = self._read_json_body()
                _write_json_response(self, HTTPStatus.OK, _write_local_config(payload))
                return
            _write_text_response(self, HTTPStatus.NOT_FOUND, "Not found")
        except Exception as exc:  # noqa: BLE001
            self._write_error(exc)

    def _serve_static(self, path: Path) -> None:
        static_root = STATIC_ROOT.resolve()
        resolved = path.resolve()
        if not str(resolved).startswith(str(static_root)) or not resolved.is_file():
            _write_text_response(self, HTTPStatus.NOT_FOUND, "Not found")
            return
        content_type = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        body = resolved.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_upload(self) -> None:
        content_type = self.headers.get("Content-Type", "")
        if not content_type.startswith("multipart/form-data"):
            raise ValueError("Expected multipart/form-data upload.")
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)
        summary = _save_upload(_parse_multipart_files(content_type, body))
        _write_json_response(self, HTTPStatus.OK, {"dataset": summary})

    def _read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        if not raw_body:
            return {}
        payload = json.loads(raw_body.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Expected JSON object.")
        return payload

    def _write_error(self, exc: Exception) -> None:
        traceback.print_exc()
        _write_json_response(
            self,
            HTTPStatus.BAD_REQUEST,
            {
                "error": str(exc),
                "type": type(exc).__name__,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Data Agent browser demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    _ensure_demo_dirs()
    server = ThreadingHTTPServer((args.host, args.port), DemoRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Data Agent demo is running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
