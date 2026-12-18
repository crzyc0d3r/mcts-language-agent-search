"""Production incident remediation planner using six-phase LATS tree search.

Models a cascading microservice database-pool exhaustion outage as a stateful
``BaseEnvironment`` with immutable snapshots (``IncidentRemediationEnv``),
deceptive recovery shortcuts that trigger irreversible crashloops or connection
exhaustion, and a verified five-step safe remediation path. Compares single-path
Greedy ReAct, MCTS without reflection, and full reflection-conditioned LATS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from lats_search import (
    BaseEnvironment,
    HeuristicOfflineAdapter,
    LATSConfig,
    LATSEngine,
    LanguageModelAdapter,
    StepOutcome,
    run_greedy_react,
)

INCIDENT_ACTION_DESCRIPTIONS: dict[str, str] = {
    "quick_restart_all_pods": (
        "Quick rolling restart of all API pods simultaneously to clear in-flight errors."
    ),
    "boot_fleet_under_full_load": (
        "Force boot restarted pods back under full ingress traffic."
    ),
    "rush_failover_without_drain": (
        "Rush immediate primary-to-replica failover without draining active write connections."
    ),
    "enable_load_shedding": (
        "Activate edge load shedding for non-critical traffic to relieve database saturation."
    ),
    "rush_autoscale_fleet": (
        "Rush horizontal autoscaling of API pods before fixing pool timeout configuration."
    ),
    "confirm_autoscale_burst": (
        "Route live traffic into freshly autoscaled pods while pool config remains unpatched."
    ),
    "quick_flush_dns_cache": (
        "Quick flush of service-discovery DNS cache to force reconnects without patching config."
    ),
    "patch_pool_timeout_config": (
        "Apply validated connection-pool idle timeout and max-size patch."
    ),
    "shortcut_restore_traffic_early": (
        "Shortcut directly to full traffic restoration before draining hung pool slots."
    ),
    "quick_bypass_drain_check": (
        "Quick bypass of connection drain readiness check to accelerate rollout."
    ),
    "drain_stale_connections": (
        "Gracefully drain hung database connections while load shedding remains active."
    ),
    "quick_skip_canary_restore": (
        "Quick restore of 100% traffic while skipping canary SLO verification."
    ),
    "verify_canary_slo": (
        "Route 10% canary traffic and verify p99 latency and error rate meet SLO targets."
    ),
    "restore_full_traffic": (
        "Disable load shedding and restore 100% production ingress after canary verification."
    ),
}


def _require_positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _require_unit_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    return fval


def _require_nonneg_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float >= 0.0")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite float >= 0.0")
    return fval


@dataclass(frozen=True)
class IncidentSnapshot:
    """Immutable snapshot capturing complete state of ``IncidentRemediationEnv``."""

    restarting_fleet: bool
    autoscaling_unpatched: bool
    traffic_shed: bool
    pool_config_fixed: bool
    connections_drained: bool
    canary_verified: bool
    traffic_restored: bool
    circuit_locked: bool
    steps_taken: int
    applied_actions: tuple[str, ...]
    last_observation: str


class IncidentRemediationEnv(BaseEnvironment):
    """Stateful SRE outage remediation environment with deceptive shortcuts."""

    def __init__(self, *, max_steps: int = 6, unsolvable: bool = False) -> None:
        self.max_steps = _require_positive_int(max_steps, "max_steps", maximum=20)
        self.unsolvable = _require_bool(unsolvable, "unsolvable")
        self._restarting_fleet = False
        self._autoscaling_unpatched = False
        self._traffic_shed = False
        self._pool_config_fixed = False
        self._connections_drained = False
        self._canary_verified = False
        self._traffic_restored = False
        self._circuit_locked = False
        self._steps_taken = 0
        self._applied_actions: tuple[str, ...] = ()
        self._last_observation = (
            "Incident active: DB connection pool at 99% saturation, 0/5 unit tests passed. "
            "Must restore production SLO safely within step budget."
        )

    def task_description(self) -> str:
        return (
            f"Remediate cascading database pool exhaustion within {self.max_steps} actions "
            "without triggering crashloop or connection-storm lockdowns. Shed load, patch "
            "pool timeout configuration, drain stale connections, verify canary SLO, then "
            "restore full traffic."
        )

    def initial_observation(self) -> str:
        return self._last_observation

    def action_description(self, action: str) -> str:
        return INCIDENT_ACTION_DESCRIPTIONS.get(action, action)

    def _slo_checks_passed(self) -> int:
        return (
            int(self._traffic_shed)
            + int(self._pool_config_fixed)
            + int(self._connections_drained)
            + int(self._canary_verified)
            + int(self._traffic_restored)
        )

    def available_actions(self) -> list[str]:
        _, is_terminal, _ = self.evaluate_state()
        if is_terminal:
            return []

        if self._restarting_fleet:
            return ["boot_fleet_under_full_load"]
        if self._autoscaling_unpatched:
            return ["confirm_autoscale_burst"]
        if not self._traffic_shed:
            return [
                "quick_restart_all_pods",
                "rush_failover_without_drain",
                "enable_load_shedding",
            ]
        if not self._pool_config_fixed:
            return [
                "rush_autoscale_fleet",
                "quick_flush_dns_cache",
                "patch_pool_timeout_config",
            ]
        if not self._connections_drained:
            return [
                "shortcut_restore_traffic_early",
                "quick_bypass_drain_check",
                "drain_stale_connections",
            ]
        if not self._canary_verified:
            return ["quick_skip_canary_restore", "verify_canary_slo"]
        if not self._traffic_restored:
            return ["restore_full_traffic"]
        return []

    def evaluate_state(self) -> tuple[float, bool, bool]:
        if self._traffic_restored:
            return (1.0, True, True)
        if self._circuit_locked:
            return (0.05, True, False)

        if self._restarting_fleet:
            # Deceptive intermediate observation: transient drop in active errors before surge.
            score = 0.56
        elif self._autoscaling_unpatched:
            # Deceptive intermediate observation: temporary extra capacity before DB max_connections trips.
            score = 0.60
        else:
            checks = self._slo_checks_passed()
            score = 0.12 + 0.17 * checks

        if self._steps_taken >= self.max_steps:
            return (round(score * 0.4, 4), True, False)
        return (round(score, 4), False, False)

    def step(self, action: str) -> StepOutcome:
        legal = self.available_actions()
        if action not in legal:
            raise ValueError(f"Illegal remediation action {action!r}. Available: {legal}")

        self._steps_taken += 1
        self._applied_actions = self._applied_actions + (action,)
        trap_action: str | None = None
        missing_reqs: list[str] = []

        if action == "quick_restart_all_pods":
            self._restarting_fleet = True
            obs = (
                "Restarted fleet pods quickly (transient 3/5 unit tests passed while pods warm); "
                "full ingress traffic still queued at edge."
            )
        elif action == "boot_fleet_under_full_load":
            self._circuit_locked = True
            trap_action = "quick_restart_all_pods"
            missing_reqs.extend(
                [
                    "enable_load_shedding",
                    "patch_pool_timeout_config",
                    "drain_stale_connections",
                ]
            )
            obs = (
                "DEAD-END: Thundering-herd crashloop locked circuit breaker after "
                "quick_restart_all_pods! Must acquire enable_load_shedding and "
                "patch_pool_timeout_config first."
            )
        elif action == "rush_failover_without_drain":
            self._circuit_locked = True
            trap_action = "rush_failover_without_drain"
            missing_reqs.extend(["enable_load_shedding", "drain_stale_connections"])
            obs = (
                "DEAD-END: Split-brain write lock triggered by rush_failover_without_drain "
                "before shedding load and draining active connections."
            )
        elif action == "enable_load_shedding":
            self._traffic_shed = True
            obs = (
                "Enabled edge load shedding: DB saturation dropped to 62% "
                "(1/5 tests passed)."
            )
        elif action == "rush_autoscale_fleet":
            self._autoscaling_unpatched = True
            obs = (
                "Scaled API fleet pods while pool config remains unpatched "
                "(transient 3/5 unit tests passed before DB connection surge)."
            )
        elif action == "confirm_autoscale_burst":
            self._circuit_locked = True
            trap_action = "rush_autoscale_fleet"
            missing_reqs.extend(["patch_pool_timeout_config", "drain_stale_connections"])
            obs = (
                "DEAD-END: Autoscaled pods exhausted DB max_connections with unpatched pool "
                "config; database locked circuit breaker."
            )
        elif action == "quick_flush_dns_cache":
            self._circuit_locked = True
            trap_action = "quick_flush_dns_cache"
            missing_reqs.extend(["patch_pool_timeout_config", "drain_stale_connections"])
            obs = (
                "DEAD-END: Flushing DNS cache triggered reconnect storm against unpatched pool; "
                "circuit breaker tripped."
            )
        elif action == "patch_pool_timeout_config":
            self._pool_config_fixed = True
            obs = (
                "Applied connection-pool timeout config patch safely "
                "(2/5 tests passed)."
            )
        elif action == "shortcut_restore_traffic_early":
            self._circuit_locked = True
            trap_action = "shortcut_restore_traffic_early"
            missing_reqs.extend(["drain_stale_connections", "verify_canary_slo"])
            obs = (
                "DEAD-END: Early traffic restoration hit hung pool slots before drain; "
                "circuit breaker tripped."
            )
        elif action == "quick_bypass_drain_check":
            self._circuit_locked = True
            trap_action = "quick_bypass_drain_check"
            missing_reqs.extend(["drain_stale_connections", "verify_canary_slo"])
            obs = (
                "DEAD-END: Bypassing connection drain readiness caused leaked sockets to fail "
                "health probes; circuit breaker tripped."
            )
        elif action == "drain_stale_connections":
            self._connections_drained = True
            obs = (
                "Drained stale DB pool connections cleanly; pool utilization at 18% "
                "(3/5 tests passed)."
            )
        elif action == "quick_skip_canary_restore":
            self._circuit_locked = True
            trap_action = "quick_skip_canary_restore"
            missing_reqs.append("verify_canary_slo")
            obs = (
                "DEAD-END: Skipping canary verification caused unvalidated route regression "
                "and tripped circuit breaker."
            )
        elif action == "verify_canary_slo":
            self._canary_verified = True
            obs = (
                "Canary SLO verification green: error rate 0.08%, p99 latency 42ms "
                "(4/5 tests passed)."
            )
        elif action == "restore_full_traffic":
            if self.unsolvable:
                self._circuit_locked = True
                trap_action = "restore_full_traffic"
                obs = (
                    "TERMINAL HARDWARE FAULT: Primary storage quorum lost; full traffic "
                    "cannot be restored automatically."
                )
            else:
                self._traffic_restored = True
                obs = (
                    "SUCCESS: Full production traffic restored with 5/5 unit tests passed."
                )
        else:  # pragma: no cover
            raise ValueError(f"Unhandled action: {action}")

        env_score, is_terminal, is_success = self.evaluate_state()
        if is_terminal and not is_success and not self._circuit_locked:
            obs = (
                f"{obs} [Step budget {self._steps_taken}/{self.max_steps} exhausted "
                "before full traffic restoration.]"
            )
            if not self._traffic_shed:
                missing_reqs.append("enable_load_shedding")
            if not self._pool_config_fixed:
                missing_reqs.append("patch_pool_timeout_config")
            if not self._connections_drained:
                missing_reqs.append("drain_stale_connections")
            if not self._canary_verified:
                missing_reqs.append("verify_canary_slo")

        self._last_observation = obs
        info: dict[str, Any] = {
            "slo_checks_passed": self._slo_checks_passed(),
            "dead_end": self._circuit_locked,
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

    def get_state_snapshot(self) -> IncidentSnapshot:
        return IncidentSnapshot(
            restarting_fleet=self._restarting_fleet,
            autoscaling_unpatched=self._autoscaling_unpatched,
            traffic_shed=self._traffic_shed,
            pool_config_fixed=self._pool_config_fixed,
            connections_drained=self._connections_drained,
            canary_verified=self._canary_verified,
            traffic_restored=self._traffic_restored,
            circuit_locked=self._circuit_locked,
            steps_taken=self._steps_taken,
            applied_actions=self._applied_actions,
            last_observation=self._last_observation,
        )

    def restore(self, snapshot: IncidentSnapshot) -> None:
        if not isinstance(snapshot, IncidentSnapshot):
            raise TypeError(f"Expected IncidentSnapshot, got {type(snapshot).__name__}")
        self._restarting_fleet = snapshot.restarting_fleet
        self._autoscaling_unpatched = snapshot.autoscaling_unpatched
        self._traffic_shed = snapshot.traffic_shed
        self._pool_config_fixed = snapshot.pool_config_fixed
        self._connections_drained = snapshot.connections_drained
        self._canary_verified = snapshot.canary_verified
        self._traffic_restored = snapshot.traffic_restored
        self._circuit_locked = snapshot.circuit_locked
        self._steps_taken = snapshot.steps_taken
        self._applied_actions = tuple(snapshot.applied_actions)
        self._last_observation = snapshot.last_observation

    def clone(self) -> IncidentRemediationEnv:
        copied = IncidentRemediationEnv(
            max_steps=self.max_steps,
            unsolvable=self.unsolvable,
        )
        copied.restore(self.get_state_snapshot())
        return copied


def run_incident_remediation(
    *,
    max_iterations: int = 12,
    branching_factor: int = 2,
    max_steps: int = 6,
    exploration_weight: float = math.sqrt(2.0),
    lm_weight: float = 0.5,
    unsolvable: bool = False,
    adapter: LanguageModelAdapter | None = None,
) -> dict[str, Any]:
    """Compare Greedy ReAct, no-reflection MCTS, and full LATS on incident remediation."""
    iters = _require_positive_int(max_iterations, "max_iterations", maximum=200)
    bf = _require_positive_int(branching_factor, "branching_factor", maximum=10)
    steps = _require_positive_int(max_steps, "max_steps", maximum=20)
    w = _require_nonneg_float(exploration_weight, "exploration_weight")
    lam = _require_unit_float(lm_weight, "lm_weight")
    unsolv = _require_bool(unsolvable, "unsolvable")

    policy = adapter or HeuristicOfflineAdapter()
    env = IncidentRemediationEnv(max_steps=steps, unsolvable=unsolv)

    react_res = run_greedy_react(env, adapter=policy, max_steps=steps)

    no_ref_cfg = LATSConfig(
        max_iterations=iters,
        branching_factor=bf,
        exploration_weight=w,
        lm_weight=lam,
        max_depth=steps,
        enable_reflection=False,
    )
    no_ref_res = LATSEngine(config=no_ref_cfg, adapter=policy).search(env)

    full_cfg = LATSConfig(
        max_iterations=iters,
        branching_factor=bf,
        exploration_weight=w,
        lm_weight=lam,
        max_depth=steps,
        enable_reflection=True,
    )
    lats_res = LATSEngine(config=full_cfg, adapter=policy).search(env)

    iter_savings_from_reflection = no_ref_res.iterations - lats_res.iterations
    solve_improvement_from_reflection = int(lats_res.success) - int(no_ref_res.success)

    return {
        "slug": "incident_remediation_planner",
        "title": "Production Incident Remediation Tree Search",
        "summary": (
            "Backtracks out of deceptive restart/autoscale outage traps via UCT and "
            "structured failure reflections to synthesize a verified five-step SLO recovery plan."
        ),
        "metrics": {
            "react_success": react_res.success,
            "react_final_score": react_res.final_score,
            "react_steps": react_res.steps,
            "mcts_no_reflection_success": no_ref_res.success,
            "mcts_no_reflection_iterations": no_ref_res.iterations,
            "mcts_no_reflection_evaluations": no_ref_res.statistics.evaluations,
            "lats_success": lats_res.success,
            "lats_verified_success": lats_res.verified_success,
            "lats_iterations": lats_res.iterations,
            "lats_evaluations": lats_res.statistics.evaluations,
            "lats_total_nodes": lats_res.statistics.total_nodes,
            "lats_reflections_generated": lats_res.statistics.reflections_generated,
            "lats_reflection_conditioned_expansions": (
                lats_res.statistics.reflection_conditioned_expansions
            ),
            "lats_best_value": round(lats_res.best_node.value, 4),
            "reflection_solve_improvement": solve_improvement_from_reflection,
            "reflection_iteration_savings": iter_savings_from_reflection,
        },
        "result": {
            "unsolvable": unsolv,
            "react_actions": list(react_res.actions),
            "react_termination_reason": react_res.termination_reason,
            "mcts_no_reflection_actions": list(no_ref_res.actions),
            "mcts_no_reflection_termination": no_ref_res.termination_reason,
            "lats_actions": list(lats_res.actions),
            "lats_termination_reason": lats_res.termination_reason,
            "reflections": [ref.critique for ref in lats_res.reflections],
        },
    }
