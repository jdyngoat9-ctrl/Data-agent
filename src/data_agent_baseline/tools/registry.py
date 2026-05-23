from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from data_agent_baseline.agents.planner import validate_plan
from data_agent_baseline.agents.verifier import validate_answer_payload
from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.harness import HarnessConfig
from data_agent_baseline.profiling.context_profiler import profile_context
from data_agent_baseline.tools.duckdb_exec import execute_duckdb_query
from data_agent_baseline.tools.filesystem import (
    list_context_tree,
    read_csv_preview,
    read_doc_preview,
    read_json_preview,
    resolve_context_path,
    search_doc,
)
from data_agent_baseline.tools.medical_docs import count_abnormal_creatinine_under_age
from data_agent_baseline.tools.pandas_exec import execute_pandas_code
from data_agent_baseline.tools.python_exec import execute_python_code
from data_agent_baseline.tools.retrieval import retrieve_context_chunks
from data_agent_baseline.tools.sqlite import execute_read_only_sql, inspect_sqlite_schema
from data_agent_baseline.tools.table_query import execute_table_query

EXECUTE_PYTHON_TIMEOUT_SECONDS = int(os.environ.get("DABENCH_PYTHON_TOOL_TIMEOUT_SECONDS", "120"))


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ok: bool
    content: dict[str, Any]
    is_terminal: bool = False
    answer: AnswerTable | None = None


ToolHandler = Callable[[PublicTask, dict[str, Any]], ToolExecutionResult]


def _list_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_depth = int(action_input.get("max_depth", 4))
    return ToolExecutionResult(ok=True, content=list_context_tree(task, max_depth=max_depth))


def _profile_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_csv_rows = int(action_input.get("max_csv_rows", 5))
    max_doc_chars = int(action_input.get("max_doc_chars", 1200))
    return ToolExecutionResult(
        ok=True,
        content=profile_context(
            task,
            max_csv_rows=max_csv_rows,
            max_doc_chars=max_doc_chars,
        ),
    )


def _read_csv(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_rows = int(action_input.get("max_rows", 20))
    return ToolExecutionResult(ok=True, content=read_csv_preview(task, path, max_rows=max_rows))


def _read_json(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_json_preview(task, path, max_chars=max_chars))


def _read_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_doc_preview(task, path, max_chars=max_chars))


def _search_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    query = str(action_input["query"])
    context_chars = int(action_input.get("context_chars", 500))
    max_matches = int(action_input.get("max_matches", 10))
    return ToolExecutionResult(
        ok=True,
        content=search_doc(
            task,
            path,
            query=query,
            context_chars=context_chars,
            max_matches=max_matches,
        ),
    )


def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))


def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    try:
        content = execute_read_only_sql(path, sql, limit=limit)
    except Exception as exc:  # noqa: BLE001
        return ToolExecutionResult(
            ok=False,
            content={
                "error_type": "sql_execution_error",
                "error": str(exc),
                "path": str(path),
                "suggested_next_action": (
                    "Inspect the SQLite schema, use the exact table names that exist, "
                    "and retry with execute_context_sql."
                ),
            },
        )
    return ToolExecutionResult(ok=True, content=content)


def _execute_table_query(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    files = action_input.get("files")
    if not isinstance(files, list) or not all(isinstance(item, str) for item in files):
        raise ValueError("execute_table_query.files must be a list of relative file paths.")
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    try:
        content = execute_table_query(
            context_root=task.context_dir,
            files=list(files),
            sql=sql,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        return ToolExecutionResult(
            ok=False,
            content={
                "error_type": "table_query_error",
                "error": str(exc),
                "files": list(files),
                "suggested_next_action": (
                    "For SQLite files, switch to inspect_sqlite_schema and execute_context_sql. "
                    "For CSV/JSON files, confirm the registered table names from the file stems."
                ),
            },
        )
    return ToolExecutionResult(ok=True, content=content)


def _execute_duckdb(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    files = action_input.get("files")
    if not isinstance(files, list) or not all(isinstance(item, str) for item in files):
        raise ValueError("execute_duckdb.files must be a list of relative file paths.")
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    try:
        content = execute_duckdb_query(
            context_root=task.context_dir,
            files=list(files),
            sql=sql,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        return ToolExecutionResult(
            ok=False,
            content={
                "error_type": "duckdb_query_error",
                "error": str(exc),
                "files": list(files),
                "suggested_next_action": (
                    "If any target file is SQLite/DB, use inspect_sqlite_schema and "
                    "execute_context_sql instead. Otherwise verify the file stems and SQL table names."
                ),
            },
        )
    return ToolExecutionResult(ok=True, content=content)


def _analyze_medical_docs(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    age_limit = int(action_input.get("age_limit", 70))
    current_year = action_input.get("current_year")
    threshold = float(action_input.get("abnormal_creatinine_threshold", 1.2))
    return ToolExecutionResult(
        ok=True,
        content=count_abnormal_creatinine_under_age(
            context_root=task.context_dir,
            age_limit=age_limit,
            current_year=int(current_year) if current_year is not None else None,
            abnormal_threshold=threshold,
        ),
    )


def _execute_python(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    code = str(action_input["code"])
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


def _execute_pandas(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    code = str(action_input["code"])
    content = execute_pandas_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


def _retrieve_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    query = str(action_input["query"])
    max_chunks = int(action_input.get("max_chunks", 8))
    chunk_chars = int(action_input.get("chunk_chars", 2400))
    return ToolExecutionResult(
        ok=True,
        content=retrieve_context_chunks(
            context_root=task.context_dir,
            query=query,
            max_chunks=max_chunks,
            chunk_chars=chunk_chars,
        ),
    )


def _plan_analysis(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    check = validate_plan(task, action_input)
    return ToolExecutionResult(
        ok=check.ok,
        content={
            "status": "plan_recorded" if check.ok else "plan_needs_review",
            "plan": action_input,
            "warnings": check.warnings,
            "next": "Execute the plan with tools and validate the final answer before submitting.",
        },
    )


def json_like(payload: Any) -> str:
    return str(payload)


def _validate_answer(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    feedback = validate_answer_payload(task, action_input)
    return ToolExecutionResult(
        ok=feedback.ok,
        content={
            "status": "validated" if feedback.ok else "needs_review",
            "warnings": feedback.warnings,
            "failure_categories": feedback.categories,
            "evidence_rows_supplied": (
                len(action_input.get("evidence_rows", []))
                if isinstance(action_input.get("evidence_rows"), list)
                else 0
            ),
            "row_count": action_input.get("row_count"),
            "recommended_evidence_fields": [
                "evidence_rows",
                "source_query",
                "source_columns",
                "row_count",
                "selected_keys",
            ],
            "suggested_next_action": feedback.suggested_next_action,
            "missing_values": feedback.missing_values or [],
            "instruction": (
                "If warnings are present, avoid repeating the same query blindly. Strengthen the evidence package "
                "with evidence_rows, source_query, source_columns, row_count, and selected_keys before answer."
            ),
        },
    )


def _answer(_: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    columns = action_input.get("columns")
    rows = action_input.get("rows")
    if not isinstance(columns, list) or not columns or not all(isinstance(item, str) for item in columns):
        raise ValueError("answer.columns must be a non-empty list of strings.")
    if not isinstance(rows, list):
        raise ValueError("answer.rows must be a list.")

    normalized_rows: list[list[Any]] = []
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("Each answer row must be a list.")
        if len(row) != len(columns):
            raise ValueError("Each answer row must match the number of columns.")
        normalized_rows.append(list(row))

    answer = AnswerTable(columns=list(columns), rows=normalized_rows)
    return ToolExecutionResult(
        ok=True,
        content={
            "status": "submitted",
            "column_count": len(columns),
            "row_count": len(normalized_rows),
        },
        is_terminal=True,
        answer=answer,
    )


@dataclass(slots=True)
class ToolRegistry:
    specs: dict[str, ToolSpec]
    handlers: dict[str, ToolHandler]
    harness: HarnessConfig | None = None

    def describe_for_prompt(self) -> str:
        lines = []
        active_harness = self.harness or HarnessConfig()
        for name in sorted(self.specs):
            spec = self.specs[name]
            lines.append(f"- {spec.name}: {spec.description}")
            if active_harness.tool_use_harness:
                lines.append(f"  input_schema: {spec.input_schema}")
        return "\n".join(lines)

    def execute(self, task: PublicTask, action: str, action_input: dict[str, Any]) -> ToolExecutionResult:
        if action not in self.handlers:
            raise KeyError(f"Unknown tool: {action}")
        return self.handlers[action](task, action_input)


def create_default_tool_registry(harness: HarnessConfig | None = None) -> ToolRegistry:
    active_harness = harness or HarnessConfig()
    specs = {
        "answer": ToolSpec(
            name="answer",
            description="Submit the final answer table. This is the only valid terminating action.",
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
            },
        ),
        "analyze_medical_docs": ToolSpec(
            name="analyze_medical_docs",
            description=(
                "Extract structured patient birthday and laboratory creatinine records from "
                "Patient.md and Laboratory.md, then count patients with abnormal creatinine "
                "above a threshold and age below a limit. Use for doc-only medical cohort tasks."
            ),
            input_schema={
                "age_limit": 70,
                "current_year": 2026,
                "abnormal_creatinine_threshold": 1.2,
            },
        ),
        "execute_context_sql": ToolSpec(
            name="execute_context_sql",
            description="Run a read-only SQL query against a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_python": ToolSpec(
            name="execute_python",
            description=(
                "Execute arbitrary Python code with the task context directory as the "
                "working directory. The tool returns the code's captured stdout as `output`. "
                f"The execution timeout is fixed at {EXECUTE_PYTHON_TIMEOUT_SECONDS} seconds."
            ),
            input_schema={
                "code": "import os\nprint(sorted(os.listdir('.')))",
            },
        ),
        "execute_table_query": ToolSpec(
            name="execute_table_query",
            description=(
                "Run a read-only SQL query over CSV or JSON files in context. "
                "For CSV/JSON files, each file is automatically registered as a DuckDB table "
                "named after the file stem, e.g. csv/results.csv -> table `results`. "
                "Prefer execute_context_sql when querying SQLite/DB files."
            ),
            input_schema={
                "files": ["csv/results.csv", "json/races.json"],
                "sql": "SELECT r.time FROM results r WHERE r.raceId = 34 AND r.rank = 2",
                "limit": 200,
            },
        ),
        "execute_duckdb": ToolSpec(
            name="execute_duckdb",
            description=(
                "Run a read-only DuckDB query over CSV or JSON files in context. "
                "Use this for joins, aggregation, sorting, and multi-table data analysis."
            ),
            input_schema={
                "files": ["csv/results.csv", "json/races.json"],
                "sql": "SELECT ...",
                "limit": 200,
            },
        ),
        "execute_pandas": ToolSpec(
            name="execute_pandas",
            description=(
                "Execute pandas/numpy analysis code in the task context. Prefer this for complex "
                "data cleaning, date parsing, Excel handling, reshaping, or calculations that are "
                "awkward in SQL."
            ),
            input_schema={
                "code": "df = pd.read_csv('csv/data.csv')\nprint(df.head())",
            },
        ),
        "plan_analysis": ToolSpec(
            name="plan_analysis",
            description=(
                "Record a structured analysis plan before detailed execution. Use this after reading "
                "the question and context profile, before computing the answer."
            ),
            input_schema={
                "task_type": "csv_lookup|json_lookup|sqlite_query|multi_file_join|document_lookup|mixed",
                "route": "sqlite_query|pandas|document_lookup|multi_file_join|table_query|mixed|retrieval_then_compute|sql",
                "target_files": ["relative/path.csv"],
                "filters": ["year == 2008", "rank == 2"],
                "output_columns": ["time"],
                "joins": [],
                "aggregation": "none",
                "method": "Brief description of how to compute the answer.",
                "verification_plan": ["Check the selected row matches the filter."],
            },
        ),
        "validate_answer": ToolSpec(
            name="validate_answer",
            description=(
                "Validate the final table against evidence before calling answer. The evidence should "
                "quote the executed SQL/Python output or rows that directly support the answer. Prefer "
                "structured fields such as evidence_rows, source_query, source_columns, row_count, and selected_keys."
            ),
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
                "evidence": "Observed row/query output supporting the answer.",
            },
        ),
        "inspect_sqlite_schema": ToolSpec(
            name="inspect_sqlite_schema",
            description="Inspect tables and columns in a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite"},
        ),
        "list_context": ToolSpec(
            name="list_context",
            description="List files and directories available under context.",
            input_schema={"max_depth": 4},
        ),
        "profile_context": ToolSpec(
            name="profile_context",
            description=(
                "Inspect all context files at once and return a compact profile: file tree, "
                "CSV columns/sample values, JSON shape, sqlite table schemas, and text previews."
            ),
            input_schema={"max_csv_rows": 5, "max_doc_chars": 1200},
        ),
        "retrieve_context": ToolSpec(
            name="retrieve_context",
            description=(
                "Search all markdown/text context documents and knowledge.md with chunked keyword "
                "ranking. Use this first for hard/extreme document-heavy tasks or when the relevant "
                "file is unknown."
            ),
            input_schema={
                "query": "domain keywords entity id metric",
                "max_chunks": 8,
                "chunk_chars": 2400,
            },
        ),
        "read_csv": ToolSpec(
            name="read_csv",
            description="Read a preview of a CSV file inside context.",
            input_schema={"path": "relative/path/to/file.csv", "max_rows": 20},
        ),
        "read_doc": ToolSpec(
            name="read_doc",
            description="Read a text-like document inside context.",
            input_schema={"path": "relative/path/to/file.md", "max_chars": 4000},
        ),
        "read_json": ToolSpec(
            name="read_json",
            description="Read a preview of a JSON file inside context.",
            input_schema={"path": "relative/path/to/file.json", "max_chars": 4000},
        ),
        "search_doc": ToolSpec(
            name="search_doc",
            description=(
                "Search a long text or markdown document for keywords and return matched snippets "
                "with surrounding context. Prefer this over read_doc for large documents."
            ),
            input_schema={
                "path": "doc/Patient.md",
                "query": "creatinine abnormal",
                "context_chars": 500,
                "max_matches": 10,
            },
        ),
    }
    handlers = {
        "analyze_medical_docs": _analyze_medical_docs,
        "answer": _answer,
        "execute_context_sql": _execute_context_sql,
        "execute_duckdb": _execute_duckdb,
        "execute_pandas": _execute_pandas,
        "execute_python": _execute_python,
        "execute_table_query": _execute_table_query,
        "inspect_sqlite_schema": _inspect_sqlite_schema,
        "list_context": _list_context,
        "plan_analysis": _plan_analysis,
        "profile_context": _profile_context,
        "read_csv": _read_csv,
        "read_doc": _read_doc,
        "read_json": _read_json,
        "retrieve_context": _retrieve_context,
        "search_doc": _search_doc,
        "validate_answer": _validate_answer,
    }
    return ToolRegistry(specs=specs, handlers=handlers, harness=active_harness)
