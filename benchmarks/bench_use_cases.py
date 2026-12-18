"""Offline benchmarks for LATS practical use cases.

Measures real wall-clock latency (``time.perf_counter``) and peak Python memory
allocation (``tracemalloc`` measured outside timed loops) across all three
practical use cases, with matched baseline-vs-LATS timing breakdowns, live
SQLite scaling curves, and deterministic seeded policy-tuning comparisons.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import time
import tracemalloc
from collections.abc import Callable, Sequence
from typing import Any

from lats_search import (
    HeuristicOfflineAdapter,
    LATSConfig,
    LATSEngine,
    run_greedy_react,
)
from use_cases.incident_remediation_planner import (
    IncidentRemediationEnv,
    run_incident_remediation,
)
from use_cases.search_policy_tuner import (
    CalibratedNoiseAdapter,
    default_policy_profiles,
    evaluate_policy_profile,
    run_search_policy_tuner,
)
from use_cases.sql_migration_verifier import (
    SQLMigrationEnv,
    run_sql_migration_planner,
)


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a non-empty ascending list."""
    if not sorted_values:
        raise ValueError("sorted_values must be non-empty")
    if not (0.0 <= pct <= 100.0):
        raise ValueError("pct must be between 0 and 100")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_values[lo])
    weight = rank - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def _measure_callable(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int | None = None,
) -> tuple[dict[str, float | int], Any]:
    """Time ``fn`` over ``runs`` iterations and measure peak memory separately."""
    n_runs = _require_positive_int(runs, "runs")
    n_warmup = min(3, n_runs) if warmup is None else max(0, warmup)
    last_result: Any = None
    for _ in range(n_warmup):
        last_result = fn()

    samples_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        last_result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(elapsed_ms, 1e-6))

    samples_ms.sort()
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = percentile(samples_ms, 50.0)
    p95_ms = percentile(samples_ms, 95.0)
    ops_per_sec = 1000.0 / mean_ms

    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        last_result = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    stats: dict[str, float | int] = {
        "runs": n_runs,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
    }
    return stats, last_result


def _compact_timing(stats: dict[str, float | int]) -> dict[str, float | int]:
    return {
        "runs": stats["runs"],
        "mean_ms": stats["mean_ms"],
        "p50_ms": stats["p50_ms"],
        "p95_ms": stats["p95_ms"],
        "peak_memory_kb": stats["peak_memory_kb"],
    }


def _benchmark_incident_remediation(runs: int) -> dict[str, Any]:
    stats, canonical = _measure_callable(run_incident_remediation, runs=runs)

    # Matched scope breakdown on the same pre-initialized environment and adapter
    env = IncidentRemediationEnv(max_steps=6)
    adapter = HeuristicOfflineAdapter()
    sub_runs = min(runs, 15)
    no_ref_cfg = LATSConfig(
        max_iterations=12,
        branching_factor=2,
        exploration_weight=math.sqrt(2.0),
        lm_weight=0.5,
        max_depth=6,
        enable_reflection=False,
    )
    full_cfg = LATSConfig(
        max_iterations=12,
        branching_factor=2,
        exploration_weight=math.sqrt(2.0),
        lm_weight=0.5,
        max_depth=6,
        enable_reflection=True,
    )
    react_stats, _ = _measure_callable(
        lambda: run_greedy_react(env, adapter=adapter, max_steps=6),
        runs=sub_runs,
        warmup=2,
    )
    no_ref_stats, _ = _measure_callable(
        lambda: LATSEngine(config=no_ref_cfg, adapter=adapter).search(env),
        runs=sub_runs,
        warmup=2,
    )
    lats_stats, _ = _measure_callable(
        lambda: LATSEngine(config=full_cfg, adapter=adapter).search(env),
        runs=sub_runs,
        warmup=2,
    )

    cm = canonical["metrics"]
    return {
        "slug": "incident_remediation_planner",
        **stats,
        "timing_breakdown": {
            "greedy_react": _compact_timing(react_stats),
            "mcts_no_reflection": _compact_timing(no_ref_stats),
            "lats_with_reflection": _compact_timing(lats_stats),
        },
        "quality_metrics": {
            "react_success": cm["react_success"],
            "mcts_no_reflection_success": cm["mcts_no_reflection_success"],
            "mcts_no_reflection_iterations": cm["mcts_no_reflection_iterations"],
            "mcts_no_reflection_evaluations": cm["mcts_no_reflection_evaluations"],
            "lats_success": cm["lats_success"],
            "lats_verified_success": cm["lats_verified_success"],
            "lats_iterations": cm["lats_iterations"],
            "lats_evaluations": cm["lats_evaluations"],
            "lats_reflections_generated": cm["lats_reflections_generated"],
            "lats_reflection_conditioned_expansions": cm[
                "lats_reflection_conditioned_expansions"
            ],
            "reflection_solve_improvement": cm["reflection_solve_improvement"],
            "reflection_iteration_savings": cm["reflection_iteration_savings"],
        },
    }


def _benchmark_sql_migration(runs: int) -> dict[str, Any]:
    stats, canonical = _measure_callable(
        lambda: run_sql_migration_planner(num_orders=25),
        runs=runs,
    )

    env = SQLMigrationEnv(num_orders=25, max_steps=6)
    adapter = HeuristicOfflineAdapter()
    no_ref_cfg = LATSConfig(
        max_iterations=12,
        branching_factor=2,
        exploration_weight=math.sqrt(2.0),
        lm_weight=0.5,
        max_depth=6,
        enable_reflection=False,
    )
    full_cfg = LATSConfig(
        max_iterations=12,
        branching_factor=2,
        exploration_weight=math.sqrt(2.0),
        lm_weight=0.5,
        max_depth=6,
        enable_reflection=True,
    )
    sub_runs = min(runs, 15)
    react_stats, _ = _measure_callable(
        lambda: run_greedy_react(env, adapter=adapter, max_steps=6),
        runs=sub_runs,
        warmup=2,
    )
    no_ref_stats, no_ref_res = _measure_callable(
        lambda: LATSEngine(config=no_ref_cfg, adapter=adapter).search(env),
        runs=sub_runs,
        warmup=2,
    )
    lats_stats, _ = _measure_callable(
        lambda: LATSEngine(config=full_cfg, adapter=adapter).search(env),
        runs=sub_runs,
        warmup=2,
    )

    # Matched-scope isolated LATSEngine.search(env) scaling curve across 10..300 rows
    scale_runs = min(runs, 8)
    scaling_profile: list[dict[str, Any]] = []
    scaling_timings: list[dict[str, Any]] = []
    for n_orders in (10, 25, 100, 300):
        s_env = SQLMigrationEnv(num_orders=n_orders, max_steps=6)
        s_stats, s_res = _measure_callable(
            lambda target_env=s_env: LATSEngine(config=full_cfg, adapter=adapter).search(
                target_env
            ),
            runs=scale_runs,
            warmup=1,
        )
        replay = s_env.clone()
        replay.restore(s_res.best_node.env_snapshot)
        inv = replay.inspect_live_invariants()
        scaling_profile.append(
            {
                "seed_orders": n_orders,
                "expected_customers": s_env.expected_customers,
                "expected_revenue_cents": s_env.expected_revenue_cents,
                "live_rows_preserved": inv["live_rows"],
                "live_revenue_preserved_cents": inv["live_revenue_cents"],
                "live_fk_violations": inv["fk_violations"],
                "lats_verified_success": s_res.verified_success,
                "lats_iterations": s_res.iterations,
                "lats_evaluations": s_res.statistics.evaluations,
            }
        )
        scaling_timings.append(
            {
                "seed_orders": n_orders,
                **_compact_timing(s_stats),
            }
        )

    cm = canonical["metrics"]
    return {
        "slug": "sql_migration_verifier",
        **stats,
        "timing_breakdown": {
            "greedy_react": _compact_timing(react_stats),
            "mcts_no_reflection": _compact_timing(no_ref_stats),
            "lats_with_reflection": _compact_timing(lats_stats),
            "scaling_lats_search": scaling_timings,
        },
        "quality_metrics": {
            "seed_orders": cm["seed_orders"],
            "expected_customers": cm["expected_customers"],
            "expected_revenue_cents": cm["expected_revenue_cents"],
            "react_success": cm["react_success"],
            "mcts_no_reflection_success": no_ref_res.success,
            "mcts_no_reflection_iterations": no_ref_res.iterations,
            "mcts_no_reflection_evaluations": no_ref_res.statistics.evaluations,
            "lats_success": cm["lats_success"],
            "lats_verified_success": cm["lats_verified_success"],
            "lats_iterations": cm["lats_iterations"],
            "lats_evaluations": cm["lats_evaluations"],
            "reflection_iteration_savings": no_ref_res.iterations - cm["lats_iterations"],
            "reflection_evaluation_savings": (
                no_ref_res.statistics.evaluations - cm["lats_evaluations"]
            ),
            "live_rows_preserved": cm["live_rows_preserved"],
            "live_revenue_preserved_cents": cm["live_revenue_preserved_cents"],
            "live_fk_violations": cm["live_fk_violations"],
            "live_checks_passed": cm["live_checks_passed"],
            "live_checks_total": cm["live_checks_total"],
            "scaling_profile": scaling_profile,
        },
    }


def _benchmark_policy_tuner(runs: int, seed: int) -> dict[str, Any]:
    stats, tuned = _measure_callable(
        lambda: run_search_policy_tuner(seed=seed),
        runs=runs,
    )

    # Matched single-profile timing breakdown on identical (envs, adapter)
    adapter = CalibratedNoiseAdapter(seed=seed, noise_scale=0.12, trap_optimism_bias=0.30)
    envs = [
        ("incident_remediation", IncidentRemediationEnv(max_steps=6)),
        ("sql_migration", SQLMigrationEnv(num_orders=25, max_steps=6)),
    ]
    profiles = {p.name: p for p in default_policy_profiles(max_iterations=8)}
    baseline_profile = profiles["miscalibrated_lm_heavy_no_reflect"]
    wide_profile = profiles["wide_uct_with_reflect"]
    rec_name = tuned["metrics"]["recommended_profile"]
    rec_profile = profiles[rec_name]

    sub_runs = min(runs, 10)
    baseline_stats, _ = _measure_callable(
        lambda: evaluate_policy_profile(baseline_profile, envs, adapter),
        runs=sub_runs,
        warmup=1,
    )
    wide_stats, _ = _measure_callable(
        lambda: evaluate_policy_profile(wide_profile, envs, adapter),
        runs=sub_runs,
        warmup=1,
    )
    rec_stats, _ = _measure_callable(
        lambda: evaluate_policy_profile(rec_profile, envs, adapter),
        runs=sub_runs,
        warmup=1,
    )

    tm = tuned["metrics"]
    return {
        "slug": "search_policy_tuner",
        **stats,
        "timing_breakdown": {
            "baseline_profile": _compact_timing(baseline_stats),
            "wide_uct_profile": _compact_timing(wide_stats),
            "recommended_profile": _compact_timing(rec_stats),
        },
        "quality_metrics": {
            "seed": tm["seed"],
            "profiles_evaluated": tm["profiles_evaluated"],
            "baseline_solve_rate": tm["baseline_solve_rate"],
            "baseline_total_iterations": tm["baseline_total_iterations"],
            "baseline_total_evaluations": tm["baseline_total_evaluations"],
            "baseline_mean_best_value": tm["baseline_mean_best_value"],
            "balanced_no_reflect_solve_rate": tm["balanced_no_reflect_solve_rate"],
            "balanced_no_reflect_mean_best_value": tm["balanced_no_reflect_mean_best_value"],
            "lm_weight_value_distortion": tm["lm_weight_value_distortion"],
            "balanced_with_reflect_solve_rate": tm["balanced_with_reflect_solve_rate"],
            "balanced_with_reflect_evaluations": tm["balanced_with_reflect_evaluations"],
            "wide_with_reflect_evaluations": tm["wide_with_reflect_evaluations"],
            "recommended_profile": tm["recommended_profile"],
            "recommended_solve_rate": tm["recommended_solve_rate"],
            "recommended_total_iterations": tm["recommended_total_iterations"],
            "recommended_total_evaluations": tm["recommended_total_evaluations"],
            "recommended_mean_root_uct_bonus": tm["recommended_mean_root_uct_bonus"],
            "reflection_solve_rate_gain": tm["reflection_solve_rate_gain"],
            "reflection_iteration_savings": tm["reflection_iteration_savings"],
            "eval_savings_vs_balanced_uct": tm["eval_savings_vs_balanced_uct"],
            "eval_savings_vs_wide_uct": tm["eval_savings_vs_wide_uct"],
            "recommended_iteration_savings_vs_baseline": tm[
                "recommended_iteration_savings_vs_baseline"
            ],
            "ranking": tuned["result"]["ranking"],
        },
    }


def run_benchmarks(*, runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Execute all practical use-case benchmarks and return structured metrics."""
    n_runs = _require_positive_int(runs, "runs")
    n_seed = _require_int(seed, "seed")
    return {
        "runs": n_runs,
        "seed": n_seed,
        "benchmarks": [
            _benchmark_incident_remediation(n_runs),
            _benchmark_sql_migration(n_runs),
            _benchmark_policy_tuner(n_runs, n_seed),
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="number of timed iterations per use-case benchmark (default: 20)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="deterministic RNG seed for calibrated noise policy tuning (default: 42)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON benchmark report",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    report = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"Benchmarks (runs={report['runs']}, seed={report['seed']}):")
        for entry in report["benchmarks"]:
            print(
                f"  {entry['slug']}: mean={entry['mean_ms']:.3f}ms "
                f"p50={entry['p50_ms']:.3f}ms p95={entry['p95_ms']:.3f}ms "
                f"ops/s={entry['ops_per_sec']:.2f} peak_mem={entry['peak_memory_kb']:.2f}KB"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
