from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "AgentRunResult": "data_agent_baseline.agents.runtime",
    "AgentRuntimeState": "data_agent_baseline.agents.runtime",
    "ModelAdapter": "data_agent_baseline.agents.model",
    "ModelMessage": "data_agent_baseline.agents.model",
    "ModelStep": "data_agent_baseline.agents.model",
    "OpenAIModelAdapter": "data_agent_baseline.agents.model",
    "REACT_SYSTEM_PROMPT": "data_agent_baseline.agents.prompt",
    "ReActAgent": "data_agent_baseline.agents.react",
    "ReActAgentConfig": "data_agent_baseline.agents.react",
    "StepRecord": "data_agent_baseline.agents.runtime",
    "build_observation_prompt": "data_agent_baseline.agents.prompt",
    "build_system_prompt": "data_agent_baseline.agents.prompt",
    "build_task_prompt": "data_agent_baseline.agents.prompt",
    "parse_model_step": "data_agent_baseline.agents.react",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(name)
    module = import_module(_EXPORTS[name])
    value = getattr(module, name)
    globals()[name] = value
    return value
