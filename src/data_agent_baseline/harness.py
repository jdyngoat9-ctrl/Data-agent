from __future__ import annotations

from dataclasses import dataclass


HARNESS_PROFILES = {
    "baseline",
    "workflow",
    "tool_use",
    "verification",
    "observability",
    "full",
}


@dataclass(frozen=True, slots=True)
class HarnessConfig:
    profile: str = "full"
    workflow_harness: bool = True
    tool_use_harness: bool = True
    verification_harness: bool = True
    observability_harness: bool = True
    max_response_format_retries: int = 2
    replan_error_streak: int = 2
    budget_warning_fraction: float = 0.7

    @property
    def use_context_profile(self) -> bool:
        return self.workflow_harness

    @property
    def use_route_guards(self) -> bool:
        return self.workflow_harness

    @property
    def use_finalization_guards(self) -> bool:
        return self.workflow_harness

    @property
    def use_replan_guard(self) -> bool:
        return self.workflow_harness

    @property
    def use_budget_guidance(self) -> bool:
        return self.workflow_harness

    @property
    def use_answer_gate(self) -> bool:
        return self.workflow_harness or self.verification_harness

    @property
    def use_validation_stall_guard(self) -> bool:
        return self.workflow_harness or self.verification_harness

    @property
    def use_convergence_guards(self) -> bool:
        return self.workflow_harness

    @property
    def use_repeat_loop_guards(self) -> bool:
        return self.workflow_harness


def harness_profile_defaults(profile: str) -> HarnessConfig:
    normalized = profile.strip().lower().replace("-", "_")
    if normalized not in HARNESS_PROFILES:
        allowed = ", ".join(sorted(HARNESS_PROFILES))
        raise ValueError(f"Unsupported harness profile `{profile}`. Expected one of: {allowed}.")
    if normalized == "baseline":
        return HarnessConfig(
            profile=normalized,
            workflow_harness=False,
            tool_use_harness=False,
            verification_harness=False,
            observability_harness=False,
        )
    if normalized == "workflow":
        return HarnessConfig(
            profile=normalized,
            workflow_harness=True,
            tool_use_harness=False,
            verification_harness=True,
            observability_harness=False,
        )
    if normalized == "tool_use":
        return HarnessConfig(
            profile=normalized,
            workflow_harness=False,
            tool_use_harness=True,
            verification_harness=False,
            observability_harness=False,
        )
    if normalized == "verification":
        return HarnessConfig(
            profile=normalized,
            workflow_harness=False,
            tool_use_harness=False,
            verification_harness=True,
            observability_harness=False,
        )
    if normalized == "observability":
        return HarnessConfig(
            profile=normalized,
            workflow_harness=False,
            tool_use_harness=False,
            verification_harness=False,
            observability_harness=True,
        )
    return HarnessConfig(profile="full")


def resolve_harness_config(
    *,
    profile: str | None = None,
    workflow_harness: bool | None = None,
    tool_use_harness: bool | None = None,
    verification_harness: bool | None = None,
    observability_harness: bool | None = None,
    max_response_format_retries: int = 2,
    replan_error_streak: int = 2,
    budget_warning_fraction: float = 0.7,
) -> HarnessConfig:
    base = harness_profile_defaults(profile or "full")
    return HarnessConfig(
        profile=base.profile,
        workflow_harness=base.workflow_harness if workflow_harness is None else workflow_harness,
        tool_use_harness=base.tool_use_harness if tool_use_harness is None else tool_use_harness,
        verification_harness=base.verification_harness if verification_harness is None else verification_harness,
        observability_harness=(
            base.observability_harness if observability_harness is None else observability_harness
        ),
        max_response_format_retries=max_response_format_retries,
        replan_error_streak=replan_error_streak,
        budget_warning_fraction=budget_warning_fraction,
    )
