"""LATS policy hyperparameter & reflection sensitivity tuner under noisy LM scoring.

Evaluates a structured grid of ``LATSConfig`` profiles across operational
environments using a deterministic, ``PYTHONHASHSEED``-independent noisy LM
adapter (``CalibratedNoiseAdapter``). Quantifies how environment value grounding
(``lm_weight``), expansion width (``branching_factor``), and Phase-6 reflection
(``enable_reflection``) affect solve rate, UCT exploration bonus, and evaluation
budgets under miscalibrated LM heuristics.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from lats_search import (
    BaseEnvironment,
    FailureReflection,
    HeuristicOfflineAdapter,
    LATSConfig,
    LATSEngine,
    LanguageModelAdapter,
    compute_uct,
    iter_tree_nodes,
)

from .incident_remediation_planner import IncidentRemediationEnv
from .sql_migration_verifier import SQLMigrationEnv


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def _require_positive_int(value: Any, name: str, *, maximum: int | None = None) -> int:
    val = _require_int(value, name)
    if val < 1:
        raise ValueError(f"{name} must be >= 1")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return val


def _require_bounded_float(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}]")
    fval = float(value)
    if not math.isfinite(fval) or not (lo <= fval <= hi):
        raise ValueError(f"{name} must be a finite number in [{lo}, {hi}]")
    return fval


class CalibratedNoiseAdapter(LanguageModelAdapter):
    """Deterministic noisy/optimistic LM wrapper for sensitivity & calibration tuning.

    Uses SHA-256 keyed on ``(seed, trajectory_actions, observation)`` so score
    perturbations are 100% independent of ``PYTHONHASHSEED`` and execution order.
    When ``trap_optimism_bias > 0`` and no reflections warn against a shortcut
    action, simulates an overconfident LM over-scoring deceptive shortcut states.
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        noise_scale: float = 0.12,
        trap_optimism_bias: float = 0.30,
        base_adapter: LanguageModelAdapter | None = None,
    ) -> None:
        self.seed = _require_int(seed, "seed")
        self.noise_scale = _require_bounded_float(noise_scale, "noise_scale", 0.0, 0.5)
        self.trap_optimism_bias = _require_bounded_float(
            trap_optimism_bias, "trap_optimism_bias", 0.0, 0.5
        )
        self._base = base_adapter or HeuristicOfflineAdapter()

    def _deterministic_noise(self, trajectory: list[tuple[str, str]], observation: str) -> float:
        if self.noise_scale == 0.0:
            return 0.0
        path_key = "|".join(act for act, _ in trajectory)
        payload = f"{self.seed}:{path_key}:{observation}".encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        # Map first 8 bytes deterministically into [-1.0, 1.0]
        unit = int.from_bytes(digest[:8], "big") / float((1 << 64) - 1)
        return (2.0 * unit - 1.0) * self.noise_scale

    def propose_actions(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        available_actions: list[str],
        reflections: list[FailureReflection],
        k: int,
        excluded_actions: set[str] | None = None,
        action_descriptions: dict[str, str] | None = None,
    ) -> list[str]:
        return self._base.propose_actions(
            task=task,
            trajectory=trajectory,
            available_actions=available_actions,
            reflections=reflections,
            k=k,
            excluded_actions=excluded_actions,
            action_descriptions=action_descriptions,
        )

    def score_state(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        observation: str,
        reflections: list[FailureReflection],
    ) -> float:
        base_score = self._base.score_state(task, trajectory, observation, reflections)
        obs_lower = observation.lower()
        if obs_lower.startswith("success:"):
            return 1.0

        bias = 0.0
        is_terminal_failure = (
            "dead-end" in obs_lower
            or "terminal test failure" in obs_lower
            or "terminal hardware fault" in obs_lower
        )
        if self.trap_optimism_bias > 0.0 and not is_terminal_failure and trajectory:
            avoided = {act for ref in reflections for act in ref.avoid_actions}
            last_action = trajectory[-1][0]
            if last_action not in avoided and any(
                tok in last_action.lower() for tok in ("quick", "rush", "shortcut", "express")
            ):
                bias = self.trap_optimism_bias

        perturbed = base_score + bias + self._deterministic_noise(trajectory, observation)
        return round(min(1.0, max(0.0, perturbed)), 4)

    def reflect_on_failure(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        final_observation: str,
        info: dict[str, Any] | None = None,
    ) -> FailureReflection:
        return self._base.reflect_on_failure(task, trajectory, final_observation, info)


@dataclass(frozen=True)
class PolicyProfile:
    """Named ``LATSConfig`` candidate evaluated during policy tuning."""

    name: str
    config: LATSConfig


def default_policy_profiles(*, max_iterations: int = 8) -> tuple[PolicyProfile, ...]:
    """Return five contrasting LATS hyperparameter profiles for ablation tuning."""
    iters = _require_positive_int(max_iterations, "max_iterations", maximum=100)
    return (
        PolicyProfile(
            name="miscalibrated_lm_heavy_no_reflect",
            config=LATSConfig(
                max_iterations=iters,
                branching_factor=2,
                exploration_weight=math.sqrt(2.0),
                lm_weight=0.95,
                max_depth=6,
                enable_reflection=False,
            ),
        ),
        PolicyProfile(
            name="balanced_no_reflect",
            config=LATSConfig(
                max_iterations=iters,
                branching_factor=2,
                exploration_weight=math.sqrt(2.0),
                lm_weight=0.50,
                max_depth=6,
                enable_reflection=False,
            ),
        ),
        PolicyProfile(
            name="wide_uct_with_reflect",
            config=LATSConfig(
                max_iterations=iters,
                branching_factor=3,
                exploration_weight=math.sqrt(2.0),
                lm_weight=0.50,
                max_depth=6,
                enable_reflection=True,
            ),
        ),
        PolicyProfile(
            name="balanced_uct_with_reflect",
            config=LATSConfig(
                max_iterations=iters,
                branching_factor=2,
                exploration_weight=math.sqrt(2.0),
                lm_weight=0.50,
                max_depth=6,
                enable_reflection=True,
            ),
        ),
        PolicyProfile(
            name="progressive_widen_with_reflect",
            config=LATSConfig(
                max_iterations=iters,
                branching_factor=1,
                exploration_weight=math.sqrt(2.0),
                lm_weight=0.50,
                max_depth=6,
                enable_reflection=True,
            ),
        ),
    )


def evaluate_policy_profile(
    profile: PolicyProfile,
    envs: list[tuple[str, BaseEnvironment]],
    adapter: LanguageModelAdapter,
) -> dict[str, Any]:
    """Evaluate a single ``PolicyProfile`` across a suite of cloned environments."""
    if not envs:
        raise ValueError("envs must contain at least one (name, BaseEnvironment) pair")

    env_outcomes: list[dict[str, Any]] = []
    solved_count = 0
    total_iterations = 0
    total_evaluations = 0
    total_nodes = 0
    total_reflections = 0
    total_ref_expansions = 0
    best_values: list[float] = []
    root_uct_spreads: list[float] = []
    root_uct_bonuses: list[float] = []

    for env_name, env in envs:
        engine = LATSEngine(config=profile.config, adapter=adapter)
        res = engine.search(env)
        solved_count += int(res.success and res.verified_success)
        total_iterations += res.iterations
        total_evaluations += res.statistics.evaluations
        total_nodes += len(iter_tree_nodes(res.root))
        total_reflections += res.statistics.reflections_generated
        total_ref_expansions += res.statistics.reflection_conditioned_expansions
        best_values.append(res.best_node.value)

        visited_children = [child for child in res.root.children if child.visits > 0]
        finite_child_ucts = [
            compute_uct(child, exploration_weight=profile.config.exploration_weight)
            for child in visited_children
        ]
        child_bonuses = [
            uct - child.value
            for child, uct in zip(visited_children, finite_child_ucts, strict=True)
        ]
        uct_spread = (
            round(max(finite_child_ucts) - min(finite_child_ucts), 4)
            if len(finite_child_ucts) >= 2
            else 0.0
        )
        mean_uct_bonus = (
            round(sum(child_bonuses) / len(child_bonuses), 4)
            if child_bonuses
            else 0.0
        )
        root_uct_spreads.append(uct_spread)
        root_uct_bonuses.append(mean_uct_bonus)

        env_outcomes.append(
            {
                "environment": env_name,
                "success": res.success,
                "verified_success": res.verified_success,
                "iterations": res.iterations,
                "evaluations": res.statistics.evaluations,
                "nodes": res.statistics.total_nodes,
                "reflections": res.statistics.reflections_generated,
                "best_value": round(res.best_node.value, 4),
                "root_uct_spread": uct_spread,
                "root_uct_bonus": mean_uct_bonus,
                "termination_reason": res.termination_reason,
            }
        )

    n_envs = len(envs)
    solve_rate = round(solved_count / n_envs, 4)
    return {
        "profile": profile.name,
        "lm_weight": profile.config.lm_weight,
        "exploration_weight": round(profile.config.exploration_weight, 4),
        "branching_factor": profile.config.branching_factor,
        "enable_reflection": profile.config.enable_reflection,
        "solved_count": solved_count,
        "total_envs": n_envs,
        "solve_rate": solve_rate,
        "total_iterations": total_iterations,
        "total_evaluations": total_evaluations,
        "total_nodes": total_nodes,
        "total_reflections": total_reflections,
        "reflection_conditioned_expansions": total_ref_expansions,
        "mean_best_value": round(sum(best_values) / n_envs, 4),
        "mean_root_uct_spread": round(sum(root_uct_spreads) / n_envs, 4),
        "mean_root_uct_bonus": round(sum(root_uct_bonuses) / n_envs, 4),
        "env_outcomes": env_outcomes,
    }


def run_search_policy_tuner(
    *,
    seed: int = 42,
    max_iterations: int = 8,
    noise_scale: float = 0.12,
    trap_optimism_bias: float = 0.30,
) -> dict[str, Any]:
    """Tune LATS policy hyperparameters across incident and SQL migration environments."""
    clean_seed = _require_int(seed, "seed")
    iters = _require_positive_int(max_iterations, "max_iterations", maximum=100)
    noise = _require_bounded_float(noise_scale, "noise_scale", 0.0, 0.5)
    bias = _require_bounded_float(trap_optimism_bias, "trap_optimism_bias", 0.0, 0.5)

    adapter = CalibratedNoiseAdapter(
        seed=clean_seed,
        noise_scale=noise,
        trap_optimism_bias=bias,
    )
    envs: list[tuple[str, BaseEnvironment]] = [
        ("incident_remediation", IncidentRemediationEnv(max_steps=6)),
        ("sql_migration", SQLMigrationEnv(num_orders=25, max_steps=6)),
    ]
    profiles = default_policy_profiles(max_iterations=iters)
    reports = [evaluate_policy_profile(profile, envs, adapter) for profile in profiles]

    ranked = sorted(
        reports,
        key=lambda r: (
            -r["solve_rate"],
            r["total_evaluations"],
            r["total_iterations"],
            r["profile"],
        ),
    )
    recommended = ranked[0]
    by_name = {r["profile"]: r for r in reports}
    baseline = by_name["miscalibrated_lm_heavy_no_reflect"]
    bal_no_ref = by_name["balanced_no_reflect"]
    bal_with_ref = by_name["balanced_uct_with_reflect"]
    wide_with_ref = by_name["wide_uct_with_reflect"]

    reflection_iteration_savings = (
        bal_no_ref["total_iterations"] - bal_with_ref["total_iterations"]
    )
    reflection_solve_rate_gain = round(
        bal_with_ref["solve_rate"] - bal_no_ref["solve_rate"], 4
    )
    eval_savings_vs_balanced_uct = (
        bal_with_ref["total_evaluations"] - recommended["total_evaluations"]
    )
    eval_savings_vs_wide_uct = (
        wide_with_ref["total_evaluations"] - recommended["total_evaluations"]
    )
    lm_weight_value_distortion = round(
        baseline["mean_best_value"] - bal_no_ref["mean_best_value"], 4
    )
    recommended_iteration_savings_vs_baseline = (
        baseline["total_iterations"] - recommended["total_iterations"]
    )
    recommended_solve_rate_gain_vs_baseline = round(
        recommended["solve_rate"] - baseline["solve_rate"], 4
    )

    return {
        "slug": "search_policy_tuner",
        "title": "LATS Policy & Reflection Calibration Tuner",
        "summary": (
            "Evaluates five LATSConfig profiles under noisy, shortcut-biased LM scoring "
            "to quantify reflection/branching gains and select the lowest-cost verified policy."
        ),
        "metrics": {
            "seed": clean_seed,
            "max_iterations": iters,
            "profiles_evaluated": len(reports),
            "baseline_solve_rate": baseline["solve_rate"],
            "baseline_total_evaluations": baseline["total_evaluations"],
            "baseline_total_iterations": baseline["total_iterations"],
            "baseline_mean_best_value": baseline["mean_best_value"],
            "balanced_no_reflect_solve_rate": bal_no_ref["solve_rate"],
            "balanced_no_reflect_evaluations": bal_no_ref["total_evaluations"],
            "balanced_no_reflect_iterations": bal_no_ref["total_iterations"],
            "balanced_no_reflect_mean_best_value": bal_no_ref["mean_best_value"],
            "lm_weight_value_distortion": lm_weight_value_distortion,
            "balanced_with_reflect_solve_rate": bal_with_ref["solve_rate"],
            "balanced_with_reflect_evaluations": bal_with_ref["total_evaluations"],
            "balanced_with_reflect_iterations": bal_with_ref["total_iterations"],
            "wide_with_reflect_evaluations": wide_with_ref["total_evaluations"],
            "recommended_profile": recommended["profile"],
            "recommended_solve_rate": recommended["solve_rate"],
            "recommended_total_evaluations": recommended["total_evaluations"],
            "recommended_total_iterations": recommended["total_iterations"],
            "recommended_mean_root_uct_bonus": recommended["mean_root_uct_bonus"],
            "reflection_iteration_savings": reflection_iteration_savings,
            "reflection_solve_rate_gain": reflection_solve_rate_gain,
            "eval_savings_vs_balanced_uct": eval_savings_vs_balanced_uct,
            "eval_savings_vs_wide_uct": eval_savings_vs_wide_uct,
            "recommended_iteration_savings_vs_baseline": recommended_iteration_savings_vs_baseline,
            "recommended_solve_rate_gain_vs_baseline": recommended_solve_rate_gain_vs_baseline,
        },
        "result": {
            "noise_scale": noise,
            "trap_optimism_bias": bias,
            "ranking": [r["profile"] for r in ranked],
            "profiles": reports,
        },
    }
