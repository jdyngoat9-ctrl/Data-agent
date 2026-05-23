from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from data_agent_baseline.harness import HARNESS_PROFILES


SUPPORTED_BENCHMARKS = {"dabench", "dsbench"}


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    benchmark: str
    harness_profile: str
    output_suffix: str


def normalize_benchmark_name(name: str) -> str:
    normalized = name.strip().lower()
    if normalized not in SUPPORTED_BENCHMARKS:
        allowed = ", ".join(sorted(SUPPORTED_BENCHMARKS))
        raise ValueError(f"Unsupported benchmark `{name}`. Expected one of: {allowed}.")
    return normalized


def normalize_harness_profile(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    if normalized not in HARNESS_PROFILES:
        allowed = ", ".join(sorted(HARNESS_PROFILES))
        raise ValueError(f"Unsupported harness profile `{name}`. Expected one of: {allowed}.")
    return normalized


def experiment_run_id(benchmark: str, harness_profile: str, base_run_id: str | None = None) -> str:
    normalized_benchmark = normalize_benchmark_name(benchmark)
    normalized_profile = normalize_harness_profile(harness_profile)
    if base_run_id:
        return f"{base_run_id}_{normalized_benchmark}_{normalized_profile}"
    return f"{normalized_benchmark}_{normalized_profile}"


def ensure_benchmark_root(path: Path) -> Path:
    return path.expanduser().resolve()
