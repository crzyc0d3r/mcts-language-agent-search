"""Unit, invariant, edge-case, CLI, and benchmark tests for LATS practical use cases."""

from __future__ import annotations

import copy
import io
import json
import math
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout

from benchmarks.bench_use_cases import (
    main as bench_main,
    percentile,
    run_benchmarks,
)
from lats_search import FailureReflection, HeuristicOfflineAdapter, LATSConfig
from use_cases import (
    CalibratedNoiseAdapter,
    IncidentRemediationEnv,
    PolicyProfile,
    SQLMigrationEnv,
    default_policy_profiles,
    evaluate_policy_profile,
    generate_seed_orders,
    run_all_use_cases,
    run_incident_remediation,
    run_search_policy_tuner,
    run_sql_migration_planner,
)
from use_cases.__main__ import main as use_cases_main


class TestIncidentRemediationPlanner(unittest.TestCase):
    def test_canonical_remediation_beats_react_and_no_reflection_mcts(self) -> None:
        out = run_incident_remediation()
        self.assertEqual(out["slug"], "incident_remediation_planner")
        m = out["metrics"]
        r = out["result"]

        self.assertFalse(m["react_success"])
        self.assertEqual(r["react_actions"], ["quick_restart_all_pods", "boot_fleet_under_full_load"])
        self.assertEqual(r["react_termination_reason"], "terminal_failure")

        self.assertFalse(m["mcts_no_reflection_success"])
        self.assertEqual(m["mcts_no_reflection_iterations"], 12)

        self.assertTrue(m["lats_success"])
        self.assertTrue(m["lats_verified_success"])
        self.assertEqual(m["lats_iterations"], 5)
        self.assertEqual(m["reflection_solve_improvement"], 1)
        self.assertEqual(m["reflection_iteration_savings"], 7)
        self.assertGreaterEqual(m["lats_reflections_generated"], 2)
        self.assertGreaterEqual(m["lats_reflection_conditioned_expansions"], 1)
        self.assertAlmostEqual(m["lats_best_value"], 1.0, places=4)

        expected_plan = [
            "enable_load_shedding",
            "patch_pool_timeout_config",
            "drain_stale_connections",
            "verify_canary_slo",
            "restore_full_traffic",
        ]
        self.assertEqual(r["lats_actions"], expected_plan)
        self.assertEqual(r["lats_termination_reason"], "terminal_success")

        # Independently replay the winning plan and assert monotonic SLO & Heuristic LM progression.
        adapter = HeuristicOfflineAdapter()
        replay = IncidentRemediationEnv(max_steps=6)
        lm_scores: list[float] = []
        traj: list[tuple[str, str]] = []
        for idx, act in enumerate(expected_plan, start=1):
            outcome = replay.step(act)
            traj.append((act, outcome.observation))
            lm_scores.append(
                adapter.score_state(replay.task_description(), traj, outcome.observation, [])
            )
            self.assertEqual(outcome.info["slo_checks_passed"], idx)
            if idx < len(expected_plan):
                self.assertFalse(outcome.is_terminal)
                self.assertFalse(outcome.is_success)
            else:
                self.assertTrue(outcome.is_terminal)
                self.assertTrue(outcome.is_success)
                self.assertEqual(outcome.env_score, 1.0)

        # Verify HeuristicOfflineAdapter parses intermediate progress ratios (never flat 0.35).
        self.assertEqual(lm_scores, [0.34, 0.48, 0.62, 0.76, 1.0])

        # Verify deceptive shortcut receives higher transient LM score than step 1 of safe path.
        trap_env = IncidentRemediationEnv(max_steps=6)
        trap_obs = trap_env.step("quick_restart_all_pods").observation
        trap_lm = adapter.score_state(
            trap_env.task_description(),
            [("quick_restart_all_pods", trap_obs)],
            trap_obs,
            [],
        )
        self.assertGreater(trap_lm, lm_scores[0])

    def test_all_deceptive_traps_budget_exhaustion_unsolvable_and_snapshots(self) -> None:
        base = IncidentRemediationEnv(max_steps=6)
        snap0 = base.get_state_snapshot()

        # Trap 1: rush_failover_without_drain
        c1 = base.clone()
        o1 = c1.step("rush_failover_without_drain")
        self.assertTrue(o1.is_terminal and not o1.is_success)
        self.assertTrue(o1.info["dead_end"])
        self.assertEqual(o1.info["trap_action"], "rush_failover_without_drain")
        self.assertIn("enable_load_shedding", o1.info["missing_prerequisites"])

        # Trap 2: 2-step autoscale burst after load shedding
        c2 = base.clone()
        c2.step("enable_load_shedding")
        mid = c2.step("rush_autoscale_fleet")
        self.assertFalse(mid.is_terminal)
        self.assertGreater(mid.env_score, 0.5)
        end2 = c2.step("confirm_autoscale_burst")
        self.assertTrue(end2.is_terminal and not end2.is_success)
        self.assertEqual(end2.info["trap_action"], "rush_autoscale_fleet")

        # Trap 3: quick_flush_dns_cache
        c3 = base.clone()
        c3.step("enable_load_shedding")
        end3 = c3.step("quick_flush_dns_cache")
        self.assertTrue(end3.is_terminal and not end3.is_success)
        self.assertEqual(end3.info["trap_action"], "quick_flush_dns_cache")

        # Traps 4 & 5: early restore & bypass drain after pool patch
        for trap in ("shortcut_restore_traffic_early", "quick_bypass_drain_check"):
            c4 = base.clone()
            c4.step("enable_load_shedding")
            c4.step("patch_pool_timeout_config")
            end4 = c4.step(trap)
            self.assertTrue(end4.is_terminal and not end4.is_success)
            self.assertEqual(end4.info["trap_action"], trap)

        # Trap 6: quick_skip_canary_restore
        c6 = base.clone()
        c6.step("enable_load_shedding")
        c6.step("patch_pool_timeout_config")
        c6.step("drain_stale_connections")
        end6 = c6.step("quick_skip_canary_restore")
        self.assertTrue(end6.is_terminal and not end6.is_success)
        self.assertEqual(end6.info["trap_action"], "quick_skip_canary_restore")

        # Original env unaffected by clones and restores cleanly
        self.assertEqual(base.get_state_snapshot(), snap0)
        base.step("enable_load_shedding")
        base.restore(snap0)
        self.assertEqual(base.get_state_snapshot(), snap0)
        with self.assertRaises(TypeError):
            base.restore("not_a_snapshot")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            base.step("restore_full_traffic")

        # Budget exhaustion without circuit lock
        tight = IncidentRemediationEnv(max_steps=2)
        tight.step("enable_load_shedding")
        out_tight = tight.step("patch_pool_timeout_config")
        self.assertTrue(out_tight.is_terminal and not out_tight.is_success)
        self.assertFalse(out_tight.info["dead_end"])
        self.assertIn("drain_stale_connections", out_tight.info["missing_prerequisites"])

        # Unsolvable outage terminates cleanly at max_iterations
        unsolv = run_incident_remediation(max_iterations=6, unsolvable=True)
        self.assertFalse(unsolv["metrics"]["lats_success"])
        self.assertFalse(unsolv["metrics"]["lats_verified_success"])
        self.assertEqual(unsolv["metrics"]["lats_iterations"], 6)
        self.assertEqual(unsolv["result"]["lats_termination_reason"], "max_iterations_reached")
        self.assertGreaterEqual(unsolv["metrics"]["lats_reflections_generated"], 1)
        self.assertGreater(len(unsolv["result"]["lats_actions"]), 0)
        self.assertTrue(0.0 < unsolv["metrics"]["lats_best_value"] <= 1.0)

    def test_invalid_arguments_rejected(self) -> None:
        for kwargs in (
            {"max_iterations": 0},
            {"max_iterations": True},
            {"branching_factor": 0},
            {"max_steps": 0},
            {"max_steps": 21},
            {"exploration_weight": -0.1},
            {"exploration_weight": float("nan")},
            {"lm_weight": -0.01},
            {"lm_weight": 1.01},
            {"lm_weight": True},
            {"unsolvable": "no"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_incident_remediation(**kwargs)  # type: ignore[arg-type]


class TestSQLMigrationVerifier(unittest.TestCase):
    def test_canonical_live_sqlite_migration_conserves_rows_revenue_and_fks(self) -> None:
        out = run_sql_migration_planner(num_orders=25)
        self.assertEqual(out["slug"], "sql_migration_verifier")
        m = out["metrics"]
        r = out["result"]

        self.assertFalse(m["react_success"])
        self.assertEqual(r["react_actions"], ["quick_drop_legacy_orders_table"])
        self.assertTrue(m["lats_success"])
        self.assertTrue(m["lats_verified_success"])
        self.assertEqual(m["lats_iterations"], 3)
        self.assertEqual(m["live_rows_preserved"], 25)
        self.assertEqual(m["live_revenue_preserved_cents"], m["expected_revenue_cents"])
        self.assertEqual(m["live_revenue_preserved_cents"], 139725)
        self.assertEqual(m["live_fk_violations"], 0)
        self.assertEqual(m["live_checks_passed"], 5)
        self.assertEqual(m["live_checks_total"], 5)
        self.assertIn("customers", r["final_tables"])
        self.assertIn("orders", r["final_tables"])
        self.assertNotIn("orders_v2", r["final_tables"])
        self.assertTrue(all(r["final_checks"].values()))

        expected_steps = [
            "create_customers_table",
            "backfill_customers_from_orders",
            "create_orders_v2_table",
            "migrate_orders_to_v2_with_fk",
            "validate_and_swap_legacy_table",
        ]
        self.assertEqual(r["lats_actions"], expected_steps)

        # Replay on a different dataset size (12 orders) and verify live SQLite invariants
        env12 = SQLMigrationEnv(num_orders=12, max_steps=6)
        for step_name in expected_steps:
            env12.step(step_name)
        inv = env12.inspect_live_invariants()
        self.assertIsNone(inv["sql_error"])
        self.assertEqual(inv["passed_count"], 5)
        self.assertEqual(inv["live_rows"], 12)
        self.assertEqual(inv["live_revenue_cents"], env12.expected_revenue_cents)
        self.assertEqual(inv["fk_violations"], 0)

    def test_live_sqlite_error_and_fk_trap_branches_and_unsolvable_and_snapshots(self) -> None:
        base = SQLMigrationEnv(num_orders=10, max_steps=6)
        snap0 = base.get_state_snapshot()

        def _assert_trap_consistency(outcome) -> None:
            # Pure ASCII guarantees legacy Windows cp437 compatibility.
            outcome.observation.encode("ascii")
            match = re.search(r"\((\d+)/(\d+)\s+tests\s+passed\)", outcome.observation)
            self.assertIsNotNone(match, f"Missing ratio in {outcome.observation!r}")
            assert match is not None
            self.assertEqual(int(match.group(1)), outcome.info["passed_checks"])
            self.assertEqual(int(match.group(2)), outcome.info["total_checks"])

        # Trap 0: quick_drop_legacy_orders_table
        c0 = base.clone()
        o0 = c0.step("quick_drop_legacy_orders_table")
        self.assertTrue(o0.is_terminal and not o0.is_success)
        self.assertEqual(o0.info["passed_checks"], 0)
        _assert_trap_consistency(o0)

        # Trap 1: rush_create_orders_v2_before_customers triggers real sqlite3 error and 0/5 checks
        c1 = base.clone()
        o1 = c1.step("rush_create_orders_v2_before_customers")
        self.assertTrue(o1.is_terminal and not o1.is_success)
        self.assertIsNotNone(o1.info["sql_error"])
        self.assertEqual(o1.info["passed_checks"], 0)
        self.assertFalse(c1.inspect_live_invariants()["checks"]["v2_schema_ready"])
        _assert_trap_consistency(o1)

        # Trap 2: rush_migrate_orders_before_customer_backfill triggers real IntegrityError and 0/5 checks
        c2 = base.clone()
        c2.step("create_customers_table")
        o2 = c2.step("rush_migrate_orders_before_customer_backfill")
        self.assertTrue(o2.is_terminal and not o2.is_success)
        self.assertIsNotNone(o2.info["sql_error"])
        self.assertEqual(o2.info["passed_checks"], 0)
        _assert_trap_consistency(o2)

        # Trap 3: quick_disable_fk_checks_migrate causes 10 real PRAGMA foreign_key_check violations
        c3 = base.clone()
        c3.step("create_customers_table")
        o3 = c3.step("quick_disable_fk_checks_migrate")
        self.assertTrue(o3.is_terminal and not o3.is_success)
        inv3 = c3.inspect_live_invariants()
        self.assertEqual(inv3["fk_violations"], 10)
        self.assertFalse(inv3["checks"]["rows_and_revenue_conserved"])
        self.assertEqual(o3.info["passed_checks"], 1)  # only v2_schema_ready holds
        _assert_trap_consistency(o3)

        # Traps 4 & 5: alter without FK and copy without currency column
        for trap in ("shortcut_alter_orders_without_fk", "rush_copy_without_currency_column"):
            c4 = base.clone()
            c4.step("create_customers_table")
            c4.step("backfill_customers_from_orders")
            o4 = c4.step(trap)
            self.assertTrue(o4.is_terminal and not o4.is_success)
            self.assertEqual(o4.info["trap_action"], trap)
            _assert_trap_consistency(o4)

        # Trap 6: quick_swap_empty_orders_v2 drops all rows
        c6 = base.clone()
        c6.step("create_customers_table")
        c6.step("backfill_customers_from_orders")
        c6.step("create_orders_v2_table")
        o6 = c6.step("quick_swap_empty_orders_v2")
        self.assertTrue(o6.is_terminal and not o6.is_success)
        self.assertEqual(c6.inspect_live_invariants()["live_rows"], 0)
        _assert_trap_consistency(o6)

        # Snapshot restore and illegal step checks
        self.assertEqual(base.get_state_snapshot(), snap0)
        base.step("create_customers_table")
        base.restore(snap0)
        self.assertEqual(base.get_state_snapshot(), snap0)
        with self.assertRaises(TypeError):
            base.restore(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            base.step("validate_and_swap_legacy_table")

        # Tight step budget exhaustion
        tight = SQLMigrationEnv(num_orders=5, max_steps=2)
        tight.step("create_customers_table")
        o_tight = tight.step("backfill_customers_from_orders")
        self.assertTrue(o_tight.is_terminal and not o_tight.is_success)
        self.assertFalse(o_tight.info["dead_end"])

        # Unsolvable write-lock mode terminates cleanly at budget
        unsolv = run_sql_migration_planner(num_orders=10, max_iterations=6, unsolvable=True)
        self.assertFalse(unsolv["metrics"]["lats_success"])
        self.assertFalse(unsolv["metrics"]["lats_verified_success"])
        self.assertEqual(unsolv["result"]["lats_termination_reason"], "max_iterations_reached")

        # Single-order boundary dataset works cleanly
        single = generate_seed_orders(1)
        self.assertEqual(len(single), 1)
        out1 = run_sql_migration_planner(num_orders=1)
        self.assertTrue(out1["metrics"]["lats_verified_success"])
        self.assertEqual(out1["metrics"]["live_rows_preserved"], 1)

    def test_invalid_sql_migration_arguments_rejected(self) -> None:
        for bad_n in (0, -1, 1001, True, "10"):
            with self.subTest(num_orders=bad_n), self.assertRaises(ValueError):
                generate_seed_orders(bad_n)  # type: ignore[arg-type]
        for kwargs in (
            {"num_orders": 0},
            {"max_iterations": 0},
            {"branching_factor": 0},
            {"max_steps": 0},
            {"unsolvable": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_sql_migration_planner(**kwargs)  # type: ignore[arg-type]


class TestSearchPolicyTuner(unittest.TestCase):
    def test_policy_tuner_ranking_lm_weight_grounding_and_uct_bonus(self) -> None:
        out = run_search_policy_tuner(seed=42, max_iterations=8)
        self.assertEqual(out["slug"], "search_policy_tuner")
        m = out["metrics"]
        r = out["result"]

        self.assertEqual(m["profiles_evaluated"], 5)
        self.assertEqual(m["baseline_solve_rate"], 0.0)
        self.assertEqual(m["balanced_no_reflect_solve_rate"], 0.0)
        self.assertEqual(m["balanced_with_reflect_solve_rate"], 1.0)
        self.assertEqual(m["recommended_profile"], "progressive_widen_with_reflect")
        self.assertEqual(m["recommended_solve_rate"], 1.0)
        self.assertEqual(m["recommended_total_iterations"], 8)
        self.assertEqual(m["recommended_total_evaluations"], 24)
        self.assertEqual(m["reflection_solve_rate_gain"], 1.0)
        self.assertEqual(m["reflection_iteration_savings"], 7)
        self.assertEqual(m["recommended_iteration_savings_vs_baseline"], 8)
        self.assertEqual(m["eval_savings_vs_balanced_uct"], 2)
        self.assertEqual(m["eval_savings_vs_wide_uct"], 4)
        self.assertEqual(
            r["ranking"],
            [
                "progressive_widen_with_reflect",
                "balanced_uct_with_reflect",
                "wide_uct_with_reflect",
                "balanced_no_reflect",
                "miscalibrated_lm_heavy_no_reflect",
            ],
        )

        # Regression test killing lm_weight-ignoring mutants in evaluate_combined_value:
        # lm_weight=0.95 strictly inflates noisy ungrounded values above lm_weight=0.50.
        self.assertGreater(
            m["baseline_mean_best_value"], m["balanced_no_reflect_mean_best_value"]
        )
        self.assertGreater(m["lm_weight_value_distortion"], 0.01)
        self.assertAlmostEqual(
            m["lm_weight_value_distortion"],
            round(m["baseline_mean_best_value"] - m["balanced_no_reflect_mean_best_value"], 4),
            places=4,
        )

        # Regression test killing compute_uct bypass mutants:
        # mean_root_uct_bonus does NOT cancel when root children have equal visits,
        # and balanced_no_reflect UCT spread includes non-zero exploration contribution.
        by_name = {p["profile"]: p for p in r["profiles"]}
        self.assertGreater(m["recommended_mean_root_uct_bonus"], 0.5)
        for profile in r["profiles"]:
            self.assertGreater(profile["mean_root_uct_bonus"], 0.5)
        self.assertGreater(by_name["balanced_no_reflect"]["mean_root_uct_spread"], 0.10)
        self.assertGreater(by_name["balanced_uct_with_reflect"]["mean_root_uct_spread"], 0.5)
        self.assertGreater(
            by_name["progressive_widen_with_reflect"]["mean_root_uct_spread"], 0.5
        )

        # Direct lm_weight sensitivity check comparing lm_weight=0.0 vs lm_weight=1.0
        noisy = CalibratedNoiseAdapter(seed=42, noise_scale=0.12, trap_optimism_bias=0.30)
        envs = [("incident", IncidentRemediationEnv(max_steps=6))]
        p_env = evaluate_policy_profile(
            PolicyProfile(
                "env_only",
                LATSConfig(max_iterations=4, branching_factor=2, lm_weight=0.0, enable_reflection=False),
            ),
            envs,
            noisy,
        )
        p_lm = evaluate_policy_profile(
            PolicyProfile(
                "lm_only",
                LATSConfig(max_iterations=4, branching_factor=2, lm_weight=1.0, enable_reflection=False),
            ),
            envs,
            noisy,
        )
        self.assertNotAlmostEqual(p_env["mean_best_value"], p_lm["mean_best_value"], places=4)

    def test_calibrated_noise_adapter_determinism_bias_and_validation(self) -> None:
        base = HeuristicOfflineAdapter()
        zero = CalibratedNoiseAdapter(seed=42, noise_scale=0.0, trap_optimism_bias=0.0)
        traj = [("quick_restart_all_pods", "obs")]
        obs = "Restarted fleet pods quickly (transient 3/5 unit tests passed)."
        self.assertEqual(
            zero.score_state("t", traj, obs, []),
            base.score_state("t", traj, obs, []),
        )
        self.assertEqual(zero.score_state("t", traj, "SUCCESS: done", []), 1.0)

        # Optimism bias applies when action is NOT avoided, stays active despite unrelated
        # reflections, is suppressed once the specific action is avoided, and never inflates DEAD-END.
        biased = CalibratedNoiseAdapter(seed=42, noise_scale=0.0, trap_optimism_bias=0.30)
        unreflected = biased.score_state("t", traj, obs, [])
        unrelated_ref = FailureReflection(
            failed_action="rush_failover_without_drain",
            critique="other failed",
            avoid_actions=("rush_failover_without_drain",),
        )
        still_biased = biased.score_state("t", traj, obs, [unrelated_ref])
        self.assertEqual(unreflected, still_biased)
        self.assertGreater(unreflected, base.score_state("t", traj, obs, []))

        targeted_ref = FailureReflection(
            failed_action="quick_restart_all_pods",
            critique="failed",
            avoid_actions=("quick_restart_all_pods",),
        )
        suppressed = biased.score_state("t", traj, obs, [targeted_ref])
        self.assertLess(suppressed, unreflected)

        dead_end_score = biased.score_state(
            "t",
            [("rush_failover_without_drain", "DEAD-END: split-brain")],
            "DEAD-END: split-brain lock",
            [],
        )
        self.assertEqual(dead_end_score, 0.05)

        # Noise is deterministic for a fixed seed and changes across different seeds
        n1 = CalibratedNoiseAdapter(seed=7, noise_scale=0.20, trap_optimism_bias=0.0)
        n2 = CalibratedNoiseAdapter(seed=7, noise_scale=0.20, trap_optimism_bias=0.0)
        n3 = CalibratedNoiseAdapter(seed=99, noise_scale=0.20, trap_optimism_bias=0.0)
        s1 = n1.score_state("t", [("enable_load_shedding", "ok")], "1/5 tests passed", [])
        s2 = n2.score_state("t", [("enable_load_shedding", "ok")], "1/5 tests passed", [])
        s3 = n3.score_state("t", [("enable_load_shedding", "ok")], "1/5 tests passed", [])
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertTrue(0.0 <= s1 <= 1.0 and 0.0 <= s3 <= 1.0)

        # Empty envs list rejected
        profile = PolicyProfile("p", LATSConfig(max_iterations=3))
        with self.assertRaises(ValueError):
            evaluate_policy_profile(profile, [], zero)

        for kwargs in (
            {"seed": True},
            {"max_iterations": 0},
            {"noise_scale": -0.1},
            {"noise_scale": 0.6},
            {"noise_scale": float("nan")},
            {"trap_optimism_bias": -0.1},
            {"trap_optimism_bias": 0.6},
            {"trap_optimism_bias": float("inf")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_search_policy_tuner(**kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            default_policy_profiles(max_iterations=0)


class TestDeterminismCliAndBenchmarks(unittest.TestCase):
    def test_repeatability_and_defensive_isolation(self) -> None:
        first = run_all_use_cases()
        mutated = copy.deepcopy(first)
        mutated["use_cases"][0]["metrics"]["lats_iterations"] = -1
        mutated["use_cases"][1]["result"]["lats_actions"].clear()
        second = run_all_use_cases()
        self.assertEqual(first, second)

    def test_use_cases_cli_json_and_text(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = use_cases_main(["--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        slugs = [entry["slug"] for entry in payload["use_cases"]]
        self.assertEqual(
            slugs,
            [
                "incident_remediation_planner",
                "sql_migration_verifier",
                "search_policy_tuner",
            ],
        )

        buf_one = io.StringIO()
        with redirect_stdout(buf_one):
            self.assertEqual(
                use_cases_main(["--case", "sql_migration_verifier", "--json"]), 0
            )
        one = json.loads(buf_one.getvalue())
        self.assertEqual(len(one["use_cases"]), 1)
        self.assertEqual(one["use_cases"][0]["slug"], "sql_migration_verifier")

        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            self.assertEqual(use_cases_main([]), 0)
        for slug in slugs:
            self.assertIn(slug, buf_txt.getvalue())

    def test_benchmarks_schema_timings_and_determinism(self) -> None:
        self.assertEqual(percentile([7.5], 95.0), 7.5)
        self.assertAlmostEqual(percentile([1.0, 2.0, 3.0, 4.0], 50.0), 2.5, places=6)
        with self.assertRaises(ValueError):
            percentile([], 50.0)
        with self.assertRaises(ValueError):
            percentile([1.0], -1.0)

        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            code = bench_main(["--json", "--runs", "3", "--seed", "17"])
        self.assertEqual(code, 0)
        b1 = json.loads(buf1.getvalue())
        b2 = run_benchmarks(runs=3, seed=17)

        self.assertEqual(b1["runs"], 3)
        self.assertEqual(b1["seed"], 17)
        self.assertEqual(
            [e["slug"] for e in b1["benchmarks"]],
            [
                "incident_remediation_planner",
                "sql_migration_verifier",
                "search_policy_tuner",
            ],
        )
        for e1, e2 in zip(b1["benchmarks"], b2["benchmarks"], strict=True):
            self.assertGreater(e1["mean_ms"], 0.0)
            self.assertGreater(e1["p50_ms"], 0.0)
            self.assertGreaterEqual(e1["p95_ms"], e1["p50_ms"])
            self.assertTrue(math.isfinite(e1["ops_per_sec"]) and e1["ops_per_sec"] > 0.0)
            self.assertTrue(math.isfinite(e1["peak_memory_kb"]) and e1["peak_memory_kb"] > 0.0)
            self.assertIn("timing_breakdown", e1)
            self.assertEqual(e1["quality_metrics"], e2["quality_metrics"])

        # Assert SQL reflection solving-vs-solving ablation and per-scale memory metrics
        sql_entry = b1["benchmarks"][1]
        self.assertTrue(sql_entry["quality_metrics"]["mcts_no_reflection_success"])
        self.assertEqual(sql_entry["quality_metrics"]["reflection_iteration_savings"], 7)
        self.assertEqual(sql_entry["quality_metrics"]["reflection_evaluation_savings"], 4)
        for row in sql_entry["timing_breakdown"]["scaling_lats_search"]:
            self.assertGreater(row["peak_memory_kb"], 0.0)
            self.assertGreaterEqual(row["p95_ms"], row["p50_ms"])

        # Assert tuner benchmark captures solving-vs-solving savings & lm_weight distortion
        tuner_entry = b1["benchmarks"][2]
        self.assertGreaterEqual(tuner_entry["quality_metrics"]["eval_savings_vs_balanced_uct"], 1)
        self.assertGreaterEqual(tuner_entry["quality_metrics"]["eval_savings_vs_wide_uct"], 2)
        self.assertGreater(tuner_entry["quality_metrics"]["recommended_mean_root_uct_bonus"], 0.5)

        buf_txt = io.StringIO()
        with redirect_stdout(buf_txt):
            self.assertEqual(bench_main(["--runs", "1", "--seed", "5"]), 0)
        self.assertIn("sql_migration_verifier", buf_txt.getvalue())

        err_buf = io.StringIO()
        with redirect_stderr(err_buf), self.assertRaises(SystemExit) as ctx:
            bench_main(["--runs", "0"])
        self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
