"""Command-line benchmark comparing single-path Greedy ReAct against six-phase LATS."""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

from .engine import LATSConfig, LATSEngine, run_greedy_react
from .envs import BaseEnvironment, CodeRepairEnv, MultiStepPlanningEnv
from .llm_adapter import LanguageModelAdapter, build_default_adapter


def _run_single_benchmark(
    name: str,
    env: BaseEnvironment,
    config: LATSConfig,
    adapter: LanguageModelAdapter,
) -> dict[str, Any]:
    react_res = run_greedy_react(env, adapter=adapter, max_steps=config.max_depth)
    engine = LATSEngine(config=config, adapter=adapter)
    lats_res = engine.search(env)

    return {
        "environment": name,
        "react": {
            "success": react_res.success,
            "steps": react_res.steps,
            "final_score": react_res.final_score,
            "termination_reason": react_res.termination_reason,
            "actions": react_res.actions,
            "final_observation": react_res.final_observation,
        },
        "lats": {
            "success": lats_res.success,
            "verified_success": lats_res.verified_success,
            "iterations": lats_res.iterations,
            "termination_reason": lats_res.termination_reason,
            "best_value": round(lats_res.best_node.value, 4),
            "actions": lats_res.actions,
            "reflections_count": len(lats_res.reflections),
            "reflections": [ref.critique for ref in lats_res.reflections],
            "statistics": {
                "total_nodes": lats_res.statistics.total_nodes,
                "uct_selections": lats_res.statistics.uct_selections,
                "expansions": lats_res.statistics.expansions,
                "reflection_conditioned_expansions": (
                    lats_res.statistics.reflection_conditioned_expansions
                ),
                "evaluations": lats_res.statistics.evaluations,
                "simulation_steps": lats_res.statistics.simulation_steps,
                "backpropagations": lats_res.statistics.backpropagations,
                "terminal_failures": lats_res.statistics.terminal_failures,
                "reflections_generated": lats_res.statistics.reflections_generated,
                "max_depth_reached": lats_res.statistics.max_depth_reached,
            },
        },
    }


def _print_report(results: list[dict[str, Any]], config: LATSConfig, adapter_name: str) -> None:
    print("=" * 78)
    print("LATS: Unified Monte Carlo Tree Search and Reflection Agent Benchmark")
    print("=" * 78)
    print(
        f"Policy Adapter: {adapter_name} | max_iterations={config.max_iterations} | "
        f"n={config.branching_factor} | w={config.exploration_weight:.3f} | "
        f"lambda={config.lm_weight:.2f}"
    )
    print("-" * 78)

    for item in results:
        env_name = item["environment"]
        react = item["react"]
        lats = item["lats"]
        stats = lats["statistics"]

        print(f"\nEnvironment: {env_name}")
        print(
            f"  [Greedy ReAct] status={'PASS' if react['success'] else 'FAIL'} "
            f"| steps={react['steps']} | env_score={react['final_score']:.3f} "
            f"| reason={react['termination_reason']}"
        )
        print(f"    Actions: {' -> '.join(react['actions']) or '(none)'}")
        print(
            f"  [Six-Phase LATS] status={'PASS' if lats['success'] else 'FAIL'} "
            f"| verified={lats['verified_success']} | iterations={lats['iterations']} "
            f"| best_V={lats['best_value']:.3f} | reason={lats['termination_reason']}"
        )
        print(f"    Winning Trajectory: {' -> '.join(lats['actions']) or '(none)'}")
        print(
            f"    Tree Audit: nodes={stats['total_nodes']}, uct_selects={stats['uct_selections']}, "
            f"expansions={stats['expansions']} "
            f"(reflection_conditioned={stats['reflection_conditioned_expansions']}), "
            f"evals={stats['evaluations']}, sim_steps={stats['simulation_steps']}, "
            f"reflections={stats['reflections_generated']}"
        )
        if lats["reflections"]:
            print(f"    Sample Reflection: {lats['reflections'][0]}")

    print("\n" + "=" * 78)
    react_wins = sum(1 for item in results if item["react"]["success"])
    lats_wins = sum(1 for item in results if item["lats"]["success"])
    print(
        f"Summary: Greedy ReAct solved {react_wins}/{len(results)} | "
        f"Six-Phase LATS solved {lats_wins}/{len(results)}"
    )
    print("=" * 78)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lats_search",
        description="Benchmark single-path Greedy ReAct vs six-phase LATS tree search.",
    )
    parser.add_argument(
        "--env",
        choices=("all", "code_repair", "planning"),
        default="all",
        help="Offline environment(s) to evaluate (default: all).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="Maximum LATS MCTS iterations per task (default: 20).",
    )
    parser.add_argument(
        "--branching-factor",
        type=int,
        default=2,
        help="Number of distinct candidate actions expanded per node (default: 2).",
    )
    parser.add_argument(
        "--exploration-weight",
        type=float,
        default=math.sqrt(2.0),
        help="UCT exploration constant w (default: sqrt(2)).",
    )
    parser.add_argument(
        "--lm-weight",
        type=float,
        default=0.5,
        help="Convex weight lambda balancing LM_score and env_score (default: 0.5).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline heuristic/reflection adapter even if API keys exist.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output instead of formatted table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = LATSConfig(
        max_iterations=args.max_iterations,
        branching_factor=args.branching_factor,
        exploration_weight=args.exploration_weight,
        lm_weight=args.lm_weight,
        max_depth=8,
    )
    adapter = build_default_adapter(prefer_offline=args.offline)

    suite: list[tuple[str, BaseEnvironment]] = []
    if args.env in ("all", "code_repair"):
        suite.append(("CodeRepairEnv (Multi-Step Python Interval Patching)", CodeRepairEnv()))
    if args.env in ("all", "planning"):
        suite.append(("MultiStepPlanningEnv (Deceptive Dead-End Facility Recovery)", MultiStepPlanningEnv()))

    results = [_run_single_benchmark(name, env, config, adapter) for name, env in suite]

    if args.json:
        print(json.dumps({"adapter": type(adapter).__name__, "results": results}, indent=2))
    else:
        _print_report(results, config, type(adapter).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
