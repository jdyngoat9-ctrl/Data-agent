from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from data_agent_baseline.benchmark.schema import AnswerTable


@dataclass(frozen=True, slots=True)
class StepRecord:
    step_index: int
    thought: str
    action: str
    action_input: dict[str, Any]
    raw_response: str
    observation: dict[str, Any]
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentRuntimeState:
    steps: list[StepRecord] = field(default_factory=list)
    answer: AnswerTable | None = None
    failure_reason: str | None = None
    failure_type: str | None = None
    failure_origin: str | None = None
    initial_task_prompt: str | None = None
    context_profile: dict[str, Any] | None = None
    best_evidence: dict[str, Any] | None = None
    candidate_answers: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    phase: str = "initialized"
    last_action: str | None = None
    last_step_index: int = 0
    status_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "answer": self.answer.to_dict() if self.answer is not None else None,
            "failure_reason": self.failure_reason,
            "failure_type": self.failure_type,
            "failure_origin": self.failure_origin,
            "initial_task_prompt": self.initial_task_prompt,
            "context_profile": self.context_profile,
            "best_evidence": self.best_evidence,
            "candidate_answers": self.candidate_answers,
            "diagnostics": self.diagnostics,
            "phase": self.phase,
            "last_action": self.last_action,
            "last_step_index": self.last_step_index,
            "status_path": self.status_path,
        }


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    task_id: str
    answer: AnswerTable | None
    steps: list[StepRecord]
    failure_reason: str | None
    failure_type: str | None = None
    failure_origin: str | None = None
    diagnostics: dict[str, Any] | None = None
    phase: str = "completed"
    last_action: str | None = None
    last_step_index: int = 0
    status_path: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.answer is not None and self.failure_reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "answer": self.answer.to_dict() if self.answer is not None else None,
            "steps": [step.to_dict() for step in self.steps],
            "failure_reason": self.failure_reason,
            "failure_type": self.failure_type,
            "failure_origin": self.failure_origin,
            "diagnostics": self.diagnostics or {},
            "succeeded": self.succeeded,
            "phase": self.phase,
            "last_action": self.last_action,
            "last_step_index": self.last_step_index,
            "status_path": self.status_path,
        }
