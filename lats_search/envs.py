"""Deterministic offline environments supporting exact clone() and restore()."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StepOutcome:
    """Result returned by an environment after executing a candidate action."""

    observation: str
    env_score: float
    is_terminal: bool
    is_success: bool
    info: dict[str, Any] = field(default_factory=dict)


class BaseEnvironment(ABC):
    """Abstract stateful environment with deterministic snapshot cloning and restoration."""

    @abstractmethod
    def task_description(self) -> str:
        """Return task prompt `x` describing the goal and constraints."""

    @abstractmethod
    def initial_observation(self) -> str:
        """Return current/initial human-readable state observation."""

    @abstractmethod
    def available_actions(self) -> list[str]:
        """Return deterministic ordered list of legal actions from current state."""

    def action_description(self, action: str) -> str:
        """Return short description of a candidate action."""
        return action

    @abstractmethod
    def step(self, action: str) -> StepOutcome:
        """Apply `action`, mutate environment state, and return `StepOutcome`."""

    @abstractmethod
    def evaluate_state(self) -> tuple[float, bool, bool]:
        """Return `(env_score, is_terminal, is_success)` for the current state."""

    @abstractmethod
    def get_state_snapshot(self) -> Any:
        """Return an immutable snapshot capturing complete environment state."""

    @abstractmethod
    def restore(self, snapshot: Any) -> None:
        """Restore exact environment state from a snapshot produced by `get_state_snapshot()`."""

    @abstractmethod
    def clone(self) -> BaseEnvironment:
        """Return an independent deep copy of this environment at its current state."""


# ---------------------------------------------------------------------------
# Environment 1: Deterministic Multi-Step Python Code Repair Environment
# ---------------------------------------------------------------------------

INITIAL_BUGGY_SOURCE = """def merge_weighted_intervals(intervals):
    # SLOT_VALIDATE
    valid = list(intervals)
    if not valid:
        return []
    # SLOT_SORT
    ordered = valid
    cur_s, cur_e, cur_w = ordered[0]
    merged = []
    for s, e, w in ordered[1:]:
        # SLOT_MERGE
        if s < cur_e:
            cur_e = e
            cur_w = max(cur_w, w)
        else:
            merged.append((cur_s, cur_e, cur_w))
            cur_s, cur_e, cur_w = s, e, w
    merged.append((cur_s, cur_e, cur_w))
    # SLOT_POST
    return merged
"""


@dataclass(frozen=True)
class PatchSpec:
    """Structured code patch transformation over named slots in target source."""

    name: str
    description: str
    slots: tuple[str, ...]
    replacements: tuple[tuple[str, str], ...]


PATCH_CATALOG: tuple[PatchSpec, ...] = (
    PatchSpec(
        name="patch_quick_boundary_shortcut",
        description=(
            "Direct shortcut patch: sort by start index and merge s <= cur_e with "
            "weight sum to quickly fix touching and unsorted test assertions."
        ),
        slots=("SLOT_SORT", "SLOT_MERGE"),
        replacements=(
            (
                "    # SLOT_SORT\n    ordered = valid",
                "    # SLOT_SORT\n    ordered = sorted(valid, key=lambda item: item[0])",
            ),
            (
                "        # SLOT_MERGE\n        if s < cur_e:\n            cur_e = e\n            cur_w = max(cur_w, w)",
                "        # SLOT_MERGE\n        if s <= cur_e:\n            cur_e = e\n            cur_w = cur_w + w",
            ),
        ),
    ),
    PatchSpec(
        name="patch_filter_invalid_spans",
        description="Validate inputs by filtering out spans with end < start or weight <= 0.",
        slots=("SLOT_VALIDATE",),
        replacements=(
            (
                "    # SLOT_VALIDATE\n    valid = list(intervals)",
                "    # SLOT_VALIDATE\n    valid = [(s, e, w) for s, e, w in intervals if e >= s and w > 0]",
            ),
        ),
    ),
    PatchSpec(
        name="patch_sort_by_start_end",
        description="Sort validated intervals canonically by (start, end) tuple order.",
        slots=("SLOT_SORT",),
        replacements=(
            (
                "    # SLOT_SORT\n    ordered = valid",
                "    # SLOT_SORT\n    ordered = sorted(valid, key=lambda item: (item[0], item[1]))",
            ),
        ),
    ),
    PatchSpec(
        name="patch_inclusive_max_end_sum_merge",
        description=(
            "Merge overlapping or touching intervals (s <= cur_e) using "
            "cur_e = max(cur_e, e) and cumulative weight cur_w + w."
        ),
        slots=("SLOT_MERGE",),
        replacements=(
            (
                "        # SLOT_MERGE\n        if s < cur_e:\n            cur_e = e\n            cur_w = max(cur_w, w)",
                "        # SLOT_MERGE\n        if s <= cur_e:\n            cur_e = max(cur_e, e)\n            cur_w = cur_w + w",
            ),
        ),
    ),
    PatchSpec(
        name="patch_strict_overlap_only",
        description="Keep strict overlap s < cur_e while updating cur_e = max(cur_e, e) and summing weights.",
        slots=("SLOT_MERGE",),
        replacements=(
            (
                "        # SLOT_MERGE\n        if s < cur_e:\n            cur_e = e\n            cur_w = max(cur_w, w)",
                "        # SLOT_MERGE\n        if s < cur_e:\n            cur_e = max(cur_e, e)\n            cur_w = cur_w + w",
            ),
        ),
    ),
    PatchSpec(
        name="patch_filter_negative_starts_only",
        description="Filter intervals whose start coordinate is negative (s >= 0).",
        slots=("SLOT_VALIDATE",),
        replacements=(
            (
                "    # SLOT_VALIDATE\n    valid = list(intervals)",
                "    # SLOT_VALIDATE\n    valid = [(s, e, w) for s, e, w in intervals if s >= 0]",
            ),
        ),
    ),
    PatchSpec(
        name="patch_normalize_output_tuples",
        description="Normalize output elements as explicit 3-tuples before returning.",
        slots=("SLOT_POST",),
        replacements=(
            (
                "    # SLOT_POST\n    return merged",
                "    # SLOT_POST\n    return [(int(a), int(b), int(c)) for a, b, c in merged]",
            ),
        ),
    ),
)

PATCH_BY_NAME: dict[str, PatchSpec] = {spec.name: spec for spec in PATCH_CATALOG}

INTERVAL_TEST_CASES: tuple[tuple[str, list[tuple[int, int, int]], list[tuple[int, int, int]]], ...] = (
    ("T1_empty", [], []),
    ("T2_disjoint_sorted", [(1, 3, 2), (5, 7, 4)], [(1, 3, 2), (5, 7, 4)]),
    ("T3_touching_and_sum", [(1, 4, 3), (4, 6, 5)], [(1, 6, 8)]),
    ("T4_unsorted_input", [(5, 8, 2), (1, 6, 3)], [(1, 8, 5)]),
    ("T5_contained_transitive", [(1, 10, 4), (2, 5, 3), (6, 8, 2)], [(1, 10, 9)]),
    ("T6_invalid_spans", [(4, 2, 5), (1, 3, 0), (2, 5, 7)], [(2, 5, 7)]),
)

SAFE_EXEC_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "bool": bool,
    "enumerate": enumerate,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
}


@dataclass(frozen=True)
class CodeRepairSnapshot:
    """Immutable snapshot of `CodeRepairEnv`."""

    source_code: str
    applied_patches: tuple[str, ...]
    occupied_slots: frozenset[str]
    steps_taken: int
    last_observation: str


class CodeRepairEnv(BaseEnvironment):
    """Multi-step code patch environment evaluated against deterministic unit tests."""

    def __init__(self, max_steps: int = 3, unsolvable: bool = False) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps = max_steps
        self.unsolvable = unsolvable
        self._source_code = INITIAL_BUGGY_SOURCE
        self._applied_patches: tuple[str, ...] = ()
        self._occupied_slots: frozenset[str] = frozenset()
        self._steps_taken = 0
        passed, failures = self._run_test_suite(self._source_code)
        total = len(self._active_test_cases())
        self._last_observation = (
            f"Initial test run: {len(passed)}/{total} passed. "
            f"Failing tests: {', '.join(name for name, _ in failures)}."
        )

    def _active_test_cases(
        self,
    ) -> list[tuple[str, list[tuple[int, int, int]], list[tuple[int, int, int]]]]:
        cases = list(INTERVAL_TEST_CASES)
        if self.unsolvable:
            # Contradictory specification makes passing 100% of assertions impossible.
            cases.append(("T7_contradictory_guard", [(1, 3, 2), (5, 7, 4)], [(1, 7, 999)]))
        return cases

    def _run_test_suite(
        self,
        source_code: str,
    ) -> tuple[list[str], list[tuple[str, str]]]:
        namespace: dict[str, Any] = {"__builtins__": dict(SAFE_EXEC_BUILTINS)}
        compiled = compile(source_code, "<code_repair_target>", "exec")
        exec(compiled, namespace, namespace)
        fn = namespace["merge_weighted_intervals"]

        passed: list[str] = []
        failures: list[tuple[str, str]] = []
        for test_name, raw_input, expected in self._active_test_cases():
            try:
                actual = fn(list(raw_input))
                if actual == expected:
                    passed.append(test_name)
                else:
                    failures.append((test_name, f"expected {expected}, got {actual}"))
            except Exception as exc:  # pragma: no cover - defensive runtime capture
                failures.append((test_name, f"raised {type(exc).__name__}: {exc}"))
        return passed, failures

    def task_description(self) -> str:
        return (
            "Repair `merge_weighted_intervals(intervals)` within "
            f"{self.max_steps} patches so all deterministic unit tests pass: "
            "filter invalid spans (end < start or weight <= 0), sort by (start, end), "
            "and merge overlapping/touching intervals using max end and summed weights."
        )

    def initial_observation(self) -> str:
        return self._last_observation

    def available_actions(self) -> list[str]:
        score, is_terminal, _ = self.evaluate_state()
        _ = score
        if is_terminal:
            return []
        actions: list[str] = []
        for spec in PATCH_CATALOG:
            if spec.name in self._applied_patches:
                continue
            if any(slot in self._occupied_slots for slot in spec.slots):
                continue
            if all(target in self._source_code for target, _ in spec.replacements):
                actions.append(spec.name)
        return actions

    def action_description(self, action: str) -> str:
        spec = PATCH_BY_NAME.get(action)
        return spec.description if spec is not None else action

    def _remaining_legal_Exists(self) -> bool:
        for spec in PATCH_CATALOG:
            if spec.name in self._applied_patches:
                continue
            if any(slot in self._occupied_slots for slot in spec.slots):
                continue
            if all(target in self._source_code for target, _ in spec.replacements):
                return True
        return False

    def evaluate_state(self) -> tuple[float, bool, bool]:
        passed, failures = self._run_test_suite(self._source_code)
        total = len(self._active_test_cases())
        is_success = len(failures) == 0
        if is_success:
            return (1.0, True, True)
        budget_exhausted = self._steps_taken >= self.max_steps or not self._remaining_legal_Exists()
        raw_ratio = len(passed) / max(1, total)
        if budget_exhausted:
            # Failed terminal leaf receives discounted reward reflecting unresolved test failures.
            return (round(raw_ratio * 0.45, 4), True, False)
        return (round(raw_ratio, 4), False, False)

    def step(self, action: str) -> StepOutcome:
        legal = self.available_actions()
        if action not in legal:
            raise ValueError(f"Illegal patch action '{action}'. Available: {legal}")

        spec = PATCH_BY_NAME[action]
        updated_source = self._source_code
        for target, replacement in spec.replacements:
            updated_source = updated_source.replace(target, replacement, 1)

        self._source_code = updated_source
        self._applied_patches = self._applied_patches + (action,)
        self._occupied_slots = self._occupied_slots | frozenset(spec.slots)
        self._steps_taken += 1

        passed, failures = self._run_test_suite(self._source_code)
        total = len(self._active_test_cases())
        env_score, is_terminal, is_success = self.evaluate_state()

        failed_names = [name for name, _ in failures]
        failure_details = "; ".join(f"{name}: {msg}" for name, msg in failures)

        trap_action: str | None = None
        missing_reqs: list[str] = []
        if is_terminal and not is_success:
            if (
                "patch_quick_boundary_shortcut" in self._applied_patches
                and "T5_contained_transitive" in failed_names
            ):
                trap_action = "patch_quick_boundary_shortcut"
            elif "patch_strict_overlap_only" in self._applied_patches and "T3_touching_and_sum" in failed_names:
                trap_action = "patch_strict_overlap_only"
            elif (
                "patch_filter_negative_starts_only" in self._applied_patches
                and "T6_invalid_spans" in failed_names
            ):
                trap_action = "patch_filter_negative_starts_only"

            if "T6_invalid_spans" in failed_names:
                missing_reqs.append("filter_invalid_spans")
            if "T4_unsorted_input" in failed_names:
                missing_reqs.append("sort_by_start_end")
            if "T5_contained_transitive" in failed_names or "T3_touching_and_sum" in failed_names:
                missing_reqs.append("inclusive_max_end_sum_merge")
                if "SLOT_SORT" not in self._occupied_slots or trap_action == "patch_quick_boundary_shortcut":
                    missing_reqs.append("sort_by_start_end")

        if is_success:
            obs = (
                f"SUCCESS: Applied {action}. All {total}/{total} unit tests passed "
                f"({', '.join(passed)})."
            )
        elif is_terminal:
            trap_note = (
                f" Root regression cause: {trap_action} locked SLOT_MERGE with cur_e = e instead of max(cur_e, e)."
                if trap_action == "patch_quick_boundary_shortcut"
                else (f" Conflicting patch: {trap_action}." if trap_action else "")
            )
            obs = (
                f"TERMINAL TEST FAILURE after {self._steps_taken}/{self.max_steps} patches "
                f"({len(passed)}/{total} passed). Failed: [{failure_details}].{trap_note}"
            )
        else:
            obs = (
                f"Applied {action} ({self._steps_taken}/{self.max_steps} patches): "
                f"{len(passed)}/{total} tests passed. Remaining failures: [{failure_details}]."
            )

        self._last_observation = obs
        info: dict[str, Any] = {
            "applied_patches": self._applied_patches,
            "passed_tests": tuple(passed),
            "failed_tests": tuple(failed_names),
            "trap_action": trap_action,
            "failed_action": action,
            "missing_prerequisites": tuple(dict.fromkeys(missing_reqs)),
            "steps_taken": self._steps_taken,
        }
        return StepOutcome(
            observation=obs,
            env_score=env_score,
            is_terminal=is_terminal,
            is_success=is_success,
            info=info,
        )

    def get_state_snapshot(self) -> CodeRepairSnapshot:
        return CodeRepairSnapshot(
            source_code=self._source_code,
            applied_patches=self._applied_patches,
            occupied_slots=self._occupied_slots,
            steps_taken=self._steps_taken,
            last_observation=self._last_observation,
        )

    def restore(self, snapshot: CodeRepairSnapshot) -> None:
        if not isinstance(snapshot, CodeRepairSnapshot):
            raise TypeError(f"Expected CodeRepairSnapshot, got {type(snapshot).__name__}")
        self._source_code = snapshot.source_code
        self._applied_patches = tuple(snapshot.applied_patches)
        self._occupied_slots = frozenset(snapshot.occupied_slots)
        self._steps_taken = snapshot.steps_taken
        self._last_observation = snapshot.last_observation

    def clone(self) -> CodeRepairEnv:
        cloned = CodeRepairEnv(max_steps=self.max_steps, unsolvable=self.unsolvable)
        cloned.restore(self.get_state_snapshot())
        return cloned

    @property
    def source_code(self) -> str:
        """Return the current patched source code string."""
        return self._source_code


# ---------------------------------------------------------------------------
# Environment 2: Deceptive Dead-End Multi-Step Planning Environment
# ---------------------------------------------------------------------------

PLANNING_ACTION_DESCRIPTIONS: dict[str, str] = {
    "cross_express_bridge": (
        "Take direct express bridge straight to outer_airlock right beside control_core "
        "(reduces distance to goal immediately to 1)."
    ),
    "move_to_corridor": (
        "Enter service corridor toward equipment locker and substation passage (distance to core: 3)."
    ),
    "enter_core_and_boot": (
        "Attempt direct boot of control_core from outer_airlock."
    ),
    "inspect_airlock_panel": (
        "Check outer_airlock diagnostic panel and attempt emergency door release."
    ),
    "rush_unpowered_lift_to_core": (
        "Take direct maintenance lift from corridor straight to outer_airlock beside control_core."
    ),
    "splice_junction_barehanded": (
        "Manually splice high-voltage corridor relay without insulated tools."
    ),
    "pickup_insulated_key": (
        "Collect insulated_key from corridor equipment locker for high-voltage substation handling."
    ),
    "move_to_substation": (
        "Walk from corridor into electrical substation."
    ),
    "route_power_and_take_token": (
        "Engage substation power bus and retrieve calibration_token."
    ),
    "return_to_corridor": (
        "Walk back from substation to service corridor."
    ),
    "advance_to_control_core": (
        "Proceed through powered security gate from substation into control_core."
    ),
    "calibrate_control_core": (
        "Insert calibration_token and synchronize powered control_core to complete recovery."
    ),
}


@dataclass(frozen=True)
class PlanningSnapshot:
    """Immutable snapshot of `MultiStepPlanningEnv`."""

    location: str
    inventory: frozenset[str]
    power_routed: bool
    bridge_collapsed: bool
    lift_sealed: bool
    alarm_locked: bool
    core_calibrated: bool
    steps_taken: int
    last_observation: str


class MultiStepPlanningEnv(BaseEnvironment):
    """Facility recovery puzzle with deceptive shortcuts, irreversible dead-ends, and prerequisites."""

    def __init__(self, max_steps: int = 7, unsolvable: bool = False) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps = max_steps
        self.unsolvable = unsolvable
        self._location = "staging"
        self._inventory: frozenset[str] = frozenset()
        self._power_routed = False
        self._bridge_collapsed = False
        self._lift_sealed = False
        self._alarm_locked = False
        self._core_calibrated = False
        self._steps_taken = 0
        self._last_observation = (
            "At staging deck (distance_to_core=3). Goal: power and calibrate control_core. "
            "Visible exits: cross_express_bridge (direct to outer_airlock) or move_to_corridor."
        )

    def task_description(self) -> str:
        return (
            "Navigate from staging to control_core and execute calibrate_control_core "
            f"within {self.max_steps} steps. Calibration requires substation power routing "
            "and holding calibration_token; beware irreversible one-way shortcuts and high-voltage traps."
        )

    def initial_observation(self) -> str:
        return self._last_observation

    def action_description(self, action: str) -> str:
        return PLANNING_ACTION_DESCRIPTIONS.get(action, action)

    def available_actions(self) -> list[str]:
        _, is_terminal, _ = self.evaluate_state()
        if is_terminal:
            return []

        if self._location == "staging":
            return ["cross_express_bridge", "move_to_corridor"]

        if self._location == "outer_airlock":
            return ["enter_core_and_boot", "inspect_airlock_panel"]

        if self._location == "corridor":
            actions: list[str] = ["rush_unpowered_lift_to_core"]
            if "insulated_key" not in self._inventory:
                actions.append("splice_junction_barehanded")
                actions.append("pickup_insulated_key")
            actions.append("move_to_substation")
            return actions

        if self._location == "substation":
            if self._power_routed and "calibration_token" in self._inventory:
                return ["advance_to_control_core"]
            return ["route_power_and_take_token", "return_to_corridor"]

        if self._location == "control_core":
            return ["calibrate_control_core"]

        return []

    def evaluate_state(self) -> tuple[float, bool, bool]:
        if self._core_calibrated:
            return (1.0, True, True)
        if self._alarm_locked:
            return (0.05, True, False)

        # Compute live environment progress/proximity feedback.
        if self._location == "outer_airlock":
            # Deceptive proximity signal: agent is 1 room away from control_core!
            score = 0.62
        elif self._location == "control_core":
            score = 0.90
        elif self._location == "substation":
            if self._power_routed and "calibration_token" in self._inventory:
                score = 0.78
            elif "insulated_key" in self._inventory:
                score = 0.52
            else:
                score = 0.24
        elif self._location == "corridor":
            score = 0.42 if "insulated_key" in self._inventory else 0.25
        else:
            score = 0.15

        if self._steps_taken >= self.max_steps:
            return (round(score * 0.4, 4), True, False)
        return (round(score, 4), False, False)

    def step(self, action: str) -> StepOutcome:
        legal = self.available_actions()
        if action not in legal:
            raise ValueError(f"Illegal planning action '{action}' at {self._location}. Legal: {legal}")

        self._steps_taken += 1
        trap_action: str | None = None
        missing_reqs: list[str] = []

        if action == "cross_express_bridge":
            self._location = "outer_airlock"
            self._bridge_collapsed = True
            obs = (
                "Crossed express_bridge to outer_airlock (distance_to_core=1, progress=high). "
                "Warning: one-way bridge collapsed behind you."
            )

        elif action == "move_to_corridor":
            self._location = "corridor"
            obs = (
                "Entered service corridor (distance_to_core=3). Equipment locker and "
                "substation doorway accessible."
            )

        elif action in ("enter_core_and_boot", "inspect_airlock_panel"):
            self._alarm_locked = True
            trap_action = "cross_express_bridge" if self._bridge_collapsed else "rush_unpowered_lift_to_core"
            if "insulated_key" not in self._inventory:
                missing_reqs.append("pickup_insulated_key")
            if not self._power_routed:
                missing_reqs.append("move_to_substation")
                missing_reqs.append("route_power_and_take_token")
            obs = (
                f"DEAD-END LOCKDOWN at outer_airlock via {action}: control_core unpowered and "
                f"calibration_token missing! Irreversible shortcut {trap_action} cut off substation access."
            )

        elif action == "rush_unpowered_lift_to_core":
            self._location = "outer_airlock"
            self._lift_sealed = True
            obs = (
                "Rushed maintenance lift to outer_airlock (distance_to_core=1). "
                "Unpowered lift latched shut at bottom of shaft."
            )

        elif action == "splice_junction_barehanded":
            self._alarm_locked = True
            trap_action = "splice_junction_barehanded"
            missing_reqs.append("pickup_insulated_key")
            obs = (
                "DEAD-END LOCKDOWN: High-voltage arc tripped facility breaker during "
                "splice_junction_barehanded! Must acquire insulated_key first."
            )

        elif action == "pickup_insulated_key":
            self._inventory = self._inventory | frozenset({"insulated_key"})
            obs = "Picked up insulated_key in corridor. Safe to operate substation switchgear."

        elif action == "move_to_substation":
            self._location = "substation"
            key_status = "holding insulated_key" if "insulated_key" in self._inventory else "missing insulated_key"
            obs = f"Entered electrical substation ({key_status})."

        elif action == "route_power_and_take_token":
            if "insulated_key" not in self._inventory:
                self._alarm_locked = True
                trap_action = "route_power_and_take_token"
                missing_reqs.append("pickup_insulated_key")
                obs = (
                    "DEAD-END LOCKDOWN: Attempted route_power_and_take_token in substation "
                    "without insulated_key! Safety interlock locked substation."
                )
            else:
                self._power_routed = True
                self._inventory = self._inventory | frozenset({"calibration_token"})
                obs = (
                    "Substation power routed using insulated_key and calibration_token acquired. "
                    "Security gate to control_core unlocked."
                )

        elif action == "return_to_corridor":
            self._location = "corridor"
            obs = "Returned from substation to service corridor."

        elif action == "advance_to_control_core":
            self._location = "control_core"
            obs = "Entered powered control_core holding calibration_token. Ready to calibrate."

        elif action == "calibrate_control_core":
            if self.unsolvable:
                self._alarm_locked = True
                trap_action = "calibrate_control_core"
                obs = (
                    "TERMINAL HARDWARE FAULT: Primary crystal resonator fractured; "
                    "control_core cannot be calibrated in this unsolvable scenario."
                )
            else:
                self._core_calibrated = True
                obs = (
                    "SUCCESS: Control core calibrated with substation power and "
                    "calibration_token! Facility recovery complete."
                )
        else:  # pragma: no cover
            raise ValueError(f"Unhandled action: {action}")

        env_score, is_terminal, is_success = self.evaluate_state()
        if is_terminal and not is_success and not self._alarm_locked:
            obs = f"{obs} [Step budget {self._steps_taken}/{self.max_steps} exhausted without reaching goal.]"
            if not self._power_routed:
                missing_reqs.extend(["pickup_insulated_key", "move_to_substation", "route_power_and_take_token"])

        self._last_observation = obs
        info: dict[str, Any] = {
            "location": self._location,
            "inventory": tuple(sorted(self._inventory)),
            "power_routed": self._power_routed,
            "dead_end": self._alarm_locked,
            "trap_action": trap_action,
            "failed_action": action if (is_terminal and not is_success) else None,
            "missing_prerequisites": tuple(dict.fromkeys(missing_reqs)),
            "steps_taken": self._steps_taken,
        }
        return StepOutcome(
            observation=obs,
            env_score=env_score,
            is_terminal=is_terminal,
            is_success=is_success,
            info=info,
        )

    def get_state_snapshot(self) -> PlanningSnapshot:
        return PlanningSnapshot(
            location=self._location,
            inventory=self._inventory,
            power_routed=self._power_routed,
            bridge_collapsed=self._bridge_collapsed,
            lift_sealed=self._lift_sealed,
            alarm_locked=self._alarm_locked,
            core_calibrated=self._core_calibrated,
            steps_taken=self._steps_taken,
            last_observation=self._last_observation,
        )

    def restore(self, snapshot: PlanningSnapshot) -> None:
        if not isinstance(snapshot, PlanningSnapshot):
            raise TypeError(f"Expected PlanningSnapshot, got {type(snapshot).__name__}")
        self._location = snapshot.location
        self._inventory = frozenset(snapshot.inventory)
        self._power_routed = snapshot.power_routed
        self._bridge_collapsed = snapshot.bridge_collapsed
        self._lift_sealed = snapshot.lift_sealed
        self._alarm_locked = snapshot.alarm_locked
        self._core_calibrated = snapshot.core_calibrated
        self._steps_taken = snapshot.steps_taken
        self._last_observation = snapshot.last_observation

    def clone(self) -> MultiStepPlanningEnv:
        cloned = MultiStepPlanningEnv(max_steps=self.max_steps, unsolvable=self.unsolvable)
        cloned.restore(self.get_state_snapshot())
        return cloned
