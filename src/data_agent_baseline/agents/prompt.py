from __future__ import annotations

import json

from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.harness import HarnessConfig
from data_agent_baseline.profiling.context_profiler import profile_context_light


REACT_SYSTEM_PROMPT = """
You are a ReAct-style data agent.

You are solving a task from a public dataset. You may only inspect files inside the task's `context/` directory through the provided tools.

Rules:
1. Use tools to inspect the available context before answering.
2. Base your answer only on information you can observe through the provided tools.
3. The task is complete only when you call the `answer` tool.
4. The `answer` tool must receive a table with `columns` and `rows`.
5. Always return exactly one JSON object with keys `thought`, `action`, and `action_input`.
6. Always wrap that JSON object in exactly one fenced code block that starts with ```json and ends with ```.
7. Do not output any text before or after the fenced JSON block.
8. Before detailed computation, call `plan_analysis` once with the exact files, filters, and output fields you intend to use.
9. Immediately before `answer`, call `validate_answer` with the final table and direct evidence from executed code or SQL output.
10. Preserve the exact semantics of the question wording. In racing/sports tables, `rank`/`ranked` usually refers to a `rank` column, while `finish`, `finished`, `position`, or `place` usually refers to `position`, `positionOrder`, or similar columns. Do not substitute one for the other without evidence.
11. Prefer `execute_duckdb` for CSV/JSON joins and aggregations. Use `execute_context_sql` for `.db`, `.sqlite`, or `.sqlite3` files. Use `execute_pandas` for Excel, complex cleaning, date parsing, reshaping, or calculations that are awkward in SQL.
12. For large markdown/text documents or when the relevant document is unknown, use `retrieve_context` first, then `search_doc` or `read_doc` only for targeted follow-up.
13. If a tool already returned the target rows, snippets, or computed values, do not keep re-running near-duplicate queries. Move to `validate_answer`.
14. In `validate_answer`, prefer structured evidence: `evidence_rows`, `source_query`, `source_columns`, `row_count`, and `selected_keys`. For long text answers, anchor the excerpt with row ids or other identifying keys.
15. `plan_analysis` is not one-time-only. If route mismatch, SQL/table errors, or repeated execution failures appear, call `plan_analysis` again with a revised route and tighter target_files/filters before continuing.
16. When most of the step budget is consumed, stop broad exploration. Either re-plan once in a more focused way or close the task through `validate_answer` and `answer`.

Keep reasoning concise and grounded in the observed data.
""".strip()

BASELINE_REACT_SYSTEM_PROMPT = """
You are a ReAct-style data agent.

You are solving a data task. You may only inspect files inside the task context through the provided tools.

Rules:
1. Use tools to inspect the available context before answering.
2. Base your answer only on information you can observe through the provided tools.
3. The task is complete only when you call the `answer` tool.
4. The `answer` tool must receive a table with `columns` and `rows`.
5. Always return exactly one JSON object with keys `thought`, `action`, and `action_input`.
6. Always wrap that JSON object in exactly one fenced code block that starts with ```json and ends with ```.
7. Do not output any text before or after the fenced JSON block.

Keep reasoning concise and grounded in the observed data.
""".strip()

RESPONSE_EXAMPLES = """
Example response when you need to inspect the context:
```json
{"thought":"I should inspect the available files first.","action":"list_context","action_input":{"max_depth":4}}
```

Example response after reading the context profile:
```json
{"thought":"I will record a concise plan before executing.","action":"plan_analysis","action_input":{"task_type":"csv_lookup","target_files":["csv/results.csv"],"filters":["year == 2008","rank == 2"],"joins":[],"aggregation":"none","output_columns":["time"],"method":"Find the relevant event id, then filter results by the requested rank and return its time.","verification_plan":["Confirm the final row contains rank = 2.","Validate the returned time appears in query output."]}}
```

Example response before the final answer:
```json
{"thought":"I should validate that the final value is supported by observed evidence.","action":"validate_answer","action_input":{"columns":["time"],"rows":[["+16.445"]],"evidence":"Observed row: raceId=34, rank=2, time=+16.445","evidence_rows":[[34,2,"+16.445"]],"source_query":"SELECT raceId, rank, time FROM results WHERE raceId = 34 AND rank = 2","source_columns":["raceId","rank","time"],"row_count":1,"selected_keys":["raceId=34","rank=2"]}}
```

Example response for querying CSV/JSON tables:
```json
{"thought":"I can query the CSV and JSON files as DuckDB tables.","action":"execute_duckdb","action_input":{"files":["csv/results.csv","json/races.json"],"sql":"SELECT res.time FROM results AS res JOIN races AS rac ON res.raceId = rac.raceId WHERE rac.year = 2008 AND rac.name = 'Chinese Grand Prix' AND res.rank = 2","limit":20}}
```

Example response for long documents:
```json
{"thought":"The relevant evidence is likely buried in long documents, so I should retrieve ranked chunks first.","action":"retrieve_context","action_input":{"query":"creatinine abnormal patient age under 70","max_chunks":8,"chunk_chars":2400}}
```

Example response when you have the final answer:
```json
{"thought":"I have the final result table.","action":"answer","action_input":{"columns":["average_long_shots"],"rows":[["63.5"]]}}
```
""".strip()

BASELINE_RESPONSE_EXAMPLES = """
Example response when you need to inspect the context:
```json
{"thought":"I should inspect the available files first.","action":"list_context","action_input":{"max_depth":4}}
```

Example response for querying CSV/JSON tables:
```json
{"thought":"I can query the CSV files directly.","action":"execute_duckdb","action_input":{"files":["csv/results.csv"],"sql":"SELECT * FROM results LIMIT 20","limit":20}}
```

Example response when you have the final answer:
```json
{"thought":"I have the final result table.","action":"answer","action_input":{"columns":["answer"],"rows":[["63.5"]]}}
```
""".strip()


def build_system_prompt(
    tool_descriptions: str,
    system_prompt: str | None = None,
    *,
    harness: HarnessConfig | None = None,
) -> str:
    active_harness = harness or HarnessConfig()
    base_prompt = system_prompt or (
        REACT_SYSTEM_PROMPT
        if (active_harness.workflow_harness or active_harness.verification_harness or active_harness.tool_use_harness)
        else BASELINE_REACT_SYSTEM_PROMPT
    )
    lines = [
        base_prompt,
        "",
        "Available tools:",
        tool_descriptions,
        "",
        (
            RESPONSE_EXAMPLES
            if (active_harness.workflow_harness or active_harness.verification_harness or active_harness.tool_use_harness)
            else BASELINE_RESPONSE_EXAMPLES
        ),
        "",
        "You must always return a single ```json fenced block containing one JSON object "
        "with keys `thought`, `action`, and `action_input`, and no extra text.",
    ]
    if active_harness.workflow_harness:
        lines.append(
            "The `answer` action is allowed only after `plan_analysis` and `validate_answer`. "
            "You may call `plan_analysis` again later when the observed route or evidence suggests the plan should be revised."
        )
    elif active_harness.verification_harness:
        lines.append(
            "Before `answer`, call `validate_answer` with the final rows and direct supporting evidence."
        )
    else:
        lines.append(
            "Inspect the context, compute the answer with tools, and call `answer` only when the final table is ready."
        )
    return "\n".join(lines)


def build_task_prompt(
    task: PublicTask,
    *,
    context_profile: dict[str, object] | None = None,
    harness: HarnessConfig | None = None,
) -> str:
    active_harness = harness or HarnessConfig()
    if context_profile is None and active_harness.use_context_profile:
        context_profile = profile_context_light(task)
    if not active_harness.use_context_profile or context_profile is None:
        return (
            f"Question: {task.question}\n"
            "All tool file paths are relative to the task context directory. "
            "Inspect the context, compute the answer, and call the `answer` tool when the final table is ready."
        )
    rendered_profile = json.dumps(context_profile, ensure_ascii=False, indent=2, default=str)
    primary_route = context_profile.get("primary_route", "mixed")
    return (
        f"Question: {task.question}\n"
        "Initial context profile, generated before reasoning:\n"
        f"{rendered_profile}\n\n"
        "All tool file paths are relative to the task context directory. "
        "Use the profile to choose files and columns before detailed inspection. "
        "Pay attention to primary_route, file_kind_counts, and route_hints when selecting task_type and tools. "
        f"Suggested primary route from the profiler: {primary_route}. "
        "Use this route unless observed evidence clearly contradicts it. "
        "When you have the final table, call the `answer` tool."
    )


def build_observation_prompt(observation: dict[str, object]) -> str:
    rendered = json.dumps(observation, ensure_ascii=False, indent=2, default=str)
    return f"Observation:\n{rendered}"
