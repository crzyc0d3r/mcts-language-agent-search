"""Unit tests for LATS tree search, reflection-conditioned expansion, and environments."""

from __future__ import annotations

import io
import json
import math
import os
from typing import Any
import unittest
from unittest.mock import patch

from lats_search.cli import main as cli_main
from lats_search.engine import (
    LATSConfig,
    LATSEngine,
    evaluate_combined_value,
    run_greedy_react,
)
from lats_search.envs import (
    BaseEnvironment,
    CodeRepairEnv,
    MultiStepPlanningEnv,
    StepOutcome,
)
from lats_search.llm_adapter import (
    AnthropicAdapter,
    HeuristicOfflineAdapter,
    LanguageModelAdapter,
    OpenAIAdapter,
    build_default_adapter,
)
from lats_search.tree import (
    FailureReflection,
    SearchNode,
    backpropagate,
    collect_context_reflections,
    compute_uct,
    extract_best_node,
    iter_tree_nodes,
    select_best_child,
)


class _DeceptiveBranchToyEnv(BaseEnvironment):
    """Minimal deterministic puzzle isolating dead-end reflection and sibling/parent backtracking."""

    def __init__(self) -> None:
        self._state = "start"
        self._obs = "At junction: trap_route looks fast; prep_route prepares key."

    def task_description(self) -> str:
        return "Reach goal_chamber safely without triggering trap lockdown."

    def initial_observation(self) -> str:
        return self._obs

    def available_actions(self) -> list[str]:
        if self._state == "start":
            return ["take_trap_shortcut", "enter_prep_hall", "wait_idle"]
        if self._state == "trap_corridor":
            return ["open_locked_goal"]
        if self._state == "prep_hall":
            return ["repeat_shortcut_mistake", "acquire_master_key"]
        if self._state == "holding_key":
            return ["unlock_goal_chamber"]
        return []

    def evaluate_state(self) -> tuple[float, bool, bool]:
        if self._state == "goal":
            return (1.0, True, True)
        if self._state == "dead_end":
            return (0.05, True, False)
        if self._state == "trap_corridor":
            return (0.70, False, False)
        if self._state == "holding_key":
            return (0.85, False, False)
        if self._state == "prep_hall":
            return (0.35, False, False)
        return (0.10, False, False)

    def step(self, action: str) -> StepOutcome:
        if action not in self.available_actions():
            raise ValueError(f"Illegal action {action}")
        info: dict[str, Any] = {}
        if action == "take_trap_shortcut":
            self._state = "trap_corridor"
            self._obs = "Inside trap_corridor right next to locked goal."
        elif action == "open_locked_goal":
            self._state = "dead_end"
            self._obs = "DEAD-END: Goal sealed! Shortcut lacked master_key."
            info = {
                "trap_action": "take_trap_shortcut",
                "failed_action": "open_locked_goal",
                "missing_prerequisites": ("acquire_master_key",),
            }
        elif action == "enter_prep_hall":
            self._state = "prep_hall"
            self._obs = "Inside prep_hall with master_key rack and shortcut chute."
        elif action == "repeat_shortcut_mistake":
            self._state = "dead_end"
            self._obs = "DEAD-END: Shortcut chute dropped into sealed chamber without master_key."
            info = {
                "trap_action": "repeat_shortcut_mistake",
                "failed_action": "repeat_shortcut_mistake",
                "missing_prerequisites": ("acquire_master_key",),
            }
        elif action == "acquire_master_key":
            self._state = "holding_key"
            self._obs = "Acquired master_key in prep_hall."
        elif action == "unlock_goal_chamber":
            self._state = "goal"
            self._obs = "SUCCESS: Goal chamber unlocked with master_key."
        elif action == "wait_idle":
            self._state = "dead_end"
            self._obs = "DEAD-END: Timed out waiting idle."
            info = {"trap_action": "wait_idle", "failed_action": "wait_idle"}

        score, term, succ = self.evaluate_state()
        return StepOutcome(
            observation=self._obs,
            env_score=score,
            is_terminal=term,
            is_success=succ,
            info=info,
        )

    def get_state_snapshot(self) -> tuple[str, str]:
        return (self._state, self._obs)

    def restore(self, snapshot: tuple[str, str]) -> None:
        self._state, self._obs = snapshot

    def clone(self) -> _DeceptiveBranchToyEnv:
        copied = _DeceptiveBranchToyEnv()
        copied.restore(self.get_state_snapshot())
        return copied


class _RecordingReflectionAdapter(LanguageModelAdapter):
    """Spy adapter recording reflections passed to each expansion call."""

    def __init__(self) -> None:
        self.expansion_calls: list[tuple[tuple[str, ...], list[FailureReflection]]] = []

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
        _ = (task, action_descriptions)
        excluded = excluded_actions or set()
        candidates = [a for a in available_actions if a not in excluded]
        path = tuple(act for act, _ in trajectory)
        self.expansion_calls.append((path, list(reflections)))

        avoided = {item for ref in reflections for item in ref.avoid_actions}
        focused = {item for ref in reflections for item in ref.recommended_focus}

        def _rank(action: str) -> float:
            # Without reflections, prefer deceptive shortcuts first.
            base = 0.9 if "shortcut" in action else (0.5 if "prep" in action else 0.3)
            if action in avoided:
                base -= 2.0
            if reflections and "shortcut" in action:
                base -= 1.5
            if action in focused:
                base += 2.0
            return base

        ranked = sorted(candidates, key=_rank, reverse=True)
        return ranked[:k]

    def score_state(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        observation: str,
        reflections: list[FailureReflection],
    ) -> float:
        _ = (task, trajectory, reflections)
        if observation.startswith("SUCCESS:"):
            return 1.0
        if "DEAD-END" in observation:
            return 0.05
        if "trap_corridor" in observation:
            return 0.75
        if "master_key" in observation:
            return 0.85
        return 0.40

    def reflect_on_failure(
        self,
        task: str,
        trajectory: list[tuple[str, str]],
        final_observation: str,
        info: dict[str, Any] | None = None,
    ) -> FailureReflection:
        _ = task
        meta = info or {}
        actions = tuple(act for act, _ in trajectory)
        leaf_act = actions[-1] if actions else "root"
        trap = str(meta.get("trap_action") or leaf_act)
        prereqs = tuple(str(x) for x in meta.get("missing_prerequisites", ()))
        return FailureReflection(
            failed_action=leaf_act,
            critique=f"Failed at {leaf_act} ({final_observation}); avoid {trap}.",
            avoid_actions=(trap, leaf_act),
            recommended_focus=prereqs,
            root_cause_action=trap,
            trajectory_actions=actions,
        )


class TestUCTAndSearchTree(unittest.TestCase):
    """Test 1: UCT exploration-exploitation balance, state representation, and backpropagation."""

    def test_state_sequence_and_trajectory_tracking(self) -> None:
        root = SearchNode(task="solve_x", observation="obs_0")
        c1 = SearchNode(task="solve_x", action="a1", observation="obs_1", parent=root, depth=1)
        c2 = SearchNode(task="solve_x", action="a2", observation="obs_2", parent=c1, depth=2)
        root.children.append(c1)
        c1.children.append(c2)

        task, traj = c2.state_sequence()
        self.assertEqual(task, "solve_x")
        self.assertEqual(traj, [("a1", "obs_1"), ("a2", "obs_2")])

    def test_uct_prioritizes_unvisited_and_low_visit_nodes(self) -> None:
        root = SearchNode(task="demo", observation="init", visits=12, cumulative_value=7.2)
        visited_high = SearchNode(
            task="demo",
            action="act_high",
            observation="o1",
            parent=root,
            depth=1,
            visits=11,
            cumulative_value=11 * 0.65,
            evaluated_value=0.65,
        )
        unvisited_a = SearchNode(
            task="demo",
            action="act_unvisited_low",
            observation="o2",
            parent=root,
            depth=1,
            visits=0,
            evaluated_value=0.30,
        )
        unvisited_b = SearchNode(
            task="demo",
            action="act_unvisited_best",
            observation="o3",
            parent=root,
            depth=1,
            visits=0,
            evaluated_value=0.55,
        )
        root.children.extend([visited_high, unvisited_a, unvisited_b])

        self.assertTrue(math.isinf(compute_uct(unvisited_a)))
        self.assertTrue(math.isinf(compute_uct(unvisited_b)))
        # Unvisited children strictly preempt visited children, breaking ties by evaluated_value.
        chosen = select_best_child(root, exploration_weight=1.414)
        self.assertIs(chosen, unvisited_b)

        # Once visited once with moderate value, low-visit child receives larger exploration bonus.
        root.children = [visited_high, unvisited_b]
        backpropagate(unvisited_b, 0.58)
        uct_heavy = compute_uct(visited_high, exploration_weight=1.414)
        uct_low_visit = compute_uct(unvisited_b, exploration_weight=1.414)
        self.assertGreater(uct_low_visit, uct_heavy)
        self.assertIs(select_best_child(root, exploration_weight=1.414), unvisited_b)

    def test_higher_value_path_dominates_after_backpropagation(self) -> None:
        root = SearchNode(task="demo", observation="init")
        branch_bad = SearchNode(
            task="demo",
            action="bad",
            observation="o_bad",
            parent=root,
            depth=1,
            evaluated_value=0.70,
        )
        branch_good = SearchNode(
            task="demo",
            action="good",
            observation="o_good",
            parent=root,
            depth=1,
            evaluated_value=0.40,
        )
        root.children.extend([branch_bad, branch_good])

        # Simulate repeated poor outcomes on branch_bad and strong outcomes on branch_good.
        for _ in range(4):
            backpropagate(branch_bad, 0.10)
            backpropagate(branch_good, 0.92)

        self.assertEqual(root.visits, 8)
        self.assertAlmostEqual(branch_bad.value, 0.10, places=5)
        self.assertAlmostEqual(branch_good.value, 0.92, places=5)
        self.assertGreater(
            compute_uct(branch_good, exploration_weight=1.0),
            compute_uct(branch_bad, exploration_weight=1.0),
        )
        self.assertIs(select_best_child(root, exploration_weight=1.0), branch_good)
        self.assertIs(extract_best_node(root), branch_good)

    def test_combined_value_function(self) -> None:
        self.assertAlmostEqual(evaluate_combined_value(0.8, 0.2, lm_weight=0.5), 0.5)
        self.assertAlmostEqual(evaluate_combined_value(0.8, 0.2, lm_weight=0.0), 0.2)
        self.assertAlmostEqual(evaluate_combined_value(0.8, 0.2, lm_weight=1.0), 0.8)
        with self.assertRaises(ValueError):
            evaluate_combined_value(0.5, 0.5, lm_weight=1.2)


class TestDeadEndBacktrackingAndReflection(unittest.TestCase):
    """Test 2: Dead-end reflection generation and sibling/parent reflection-conditioned expansion."""

    def test_sibling_expansion_receives_dead_end_reflection_and_avoids_shortcut(self) -> None:
        env = _DeceptiveBranchToyEnv()
        spy_adapter = _RecordingReflectionAdapter()
        config = LATSConfig(
            max_iterations=10,
            branching_factor=2,
            rollout_candidates=1,
            max_depth=5,
        )
        engine = LATSEngine(config=config, adapter=spy_adapter)
        result = engine.search(env)

        self.assertTrue(result.success)
        self.assertTrue(result.verified_success)
        self.assertEqual(
            result.actions,
            ["enter_prep_hall", "acquire_master_key", "unlock_goal_chamber"],
        )
        self.assertGreaterEqual(len(result.reflections), 1)
        self.assertIn("take_trap_shortcut", result.reflections[0].avoid_actions)

        # Verify that when sibling 'enter_prep_hall' was expanded, it received the reflection
        # from the failed 'take_trap_shortcut -> open_locked_goal' branch and chose 'acquire_master_key'
        # over 'repeat_shortcut_mistake'.
        prep_calls = [refs for path, refs in spy_adapter.expansion_calls if path == ("enter_prep_hall",)]
        self.assertTrue(prep_calls, "Expected expansion call on sibling ('enter_prep_hall',)")
        self.assertTrue(
            any("take_trap_shortcut" in r.avoid_actions for r in prep_calls[0]),
            "Sibling expansion did not receive failure reflection from dead-end branch.",
        )

    def test_parent_reexpansion_with_reflection_when_branching_factor_is_one(self) -> None:
        env = _DeceptiveBranchToyEnv()
        spy_adapter = _RecordingReflectionAdapter()
        config = LATSConfig(
            max_iterations=10,
            branching_factor=1,
            rollout_candidates=1,
            max_depth=5,
        )
        engine = LATSEngine(config=config, adapter=spy_adapter)
        result = engine.search(env)

        # With branching_factor=1, root initially expands ONLY 'take_trap_shortcut'.
        # After dead-end reflection, root must re-expand conditioned on the failure reflection
        # and pivot to 'enter_prep_hall'.
        self.assertTrue(result.success)
        self.assertEqual(
            result.actions,
            ["enter_prep_hall", "acquire_master_key", "unlock_goal_chamber"],
        )
        root_calls = [refs for path, refs in spy_adapter.expansion_calls if path == ()]
        self.assertGreaterEqual(len(root_calls), 2)
        self.assertEqual(len(root_calls[0]), 0)
        self.assertGreaterEqual(len(root_calls[1]), 1)
        self.assertIn("take_trap_shortcut", root_calls[1][0].avoid_actions)

    def test_lats_outperforms_greedy_react_on_code_repair_and_planning(self) -> None:
        adapter = HeuristicOfflineAdapter()
        config = LATSConfig(max_iterations=20, branching_factor=2, max_depth=8)

        for env in (CodeRepairEnv(), MultiStepPlanningEnv()):
            react_result = run_greedy_react(env, adapter=adapter, max_steps=8)
            self.assertFalse(react_result.success)

            lats_result = LATSEngine(config=config, adapter=adapter).search(env)
            self.assertTrue(lats_result.success)
            self.assertTrue(lats_result.verified_success)
            self.assertLess(lats_result.iterations, config.max_iterations)
            self.assertGreaterEqual(lats_result.statistics.reflections_generated, 1)
            self.assertGreaterEqual(lats_result.statistics.reflection_conditioned_expansions, 1)

    def test_collect_context_reflections_aggregates_sibling_and_ancestor_critiques(self) -> None:
        root = SearchNode(task="t", observation="o0")
        failed_sibling = SearchNode(
            task="t",
            action="bad_step",
            observation="DEAD-END",
            parent=root,
            depth=1,
            is_terminal=True,
            is_success=False,
        )
        critique = FailureReflection(
            failed_action="bad_step",
            critique="bad_step triggered trap",
            avoid_actions=("bad_step",),
            trajectory_actions=("bad_step",),
        )
        failed_sibling.reflections.append(critique)
        active_sibling = SearchNode(
            task="t",
            action="alt_step",
            observation="progress",
            parent=root,
            depth=1,
        )
        root.children.extend([failed_sibling, active_sibling])

        gathered = collect_context_reflections(active_sibling)
        self.assertEqual(gathered, [critique])


class TestBudgetTerminationAndEnvironmentSnapshots(unittest.TestCase):
    """Test 3: Clean budget termination on unsolvable tasks + snapshot isolation."""

    def test_unsolvable_planning_puzzle_terminates_within_budget_and_returns_best_node(self) -> None:
        unsolvable_env = MultiStepPlanningEnv(unsolvable=True)
        config = LATSConfig(max_iterations=7, branching_factor=2, max_depth=7)
        engine = LATSEngine(config=config, adapter=HeuristicOfflineAdapter())

        result = engine.search(unsolvable_env)

        self.assertFalse(result.success)
        self.assertFalse(result.verified_success)
        self.assertEqual(result.iterations, 7)
        self.assertEqual(result.termination_reason, "max_iterations_reached")
        self.assertEqual(result.statistics.iterations_run, 7)
        self.assertEqual(result.statistics.backpropagations, 7)
        self.assertGreater(result.statistics.total_nodes, 1)
        self.assertGreaterEqual(result.statistics.terminal_failures, 1)
        self.assertGreaterEqual(result.statistics.reflections_generated, 1)

        non_root_nodes = [n for n in iter_tree_nodes(result.root) if n.depth > 0]
        self.assertTrue(non_root_nodes)
        highest_value = max(n.value for n in non_root_nodes)
        self.assertAlmostEqual(result.best_node.value, highest_value, places=6)
        self.assertGreater(len(result.actions), 0)

    def test_unsolvable_code_repair_terminates_within_budget(self) -> None:
        unsolvable_code = CodeRepairEnv(unsolvable=True)
        config = LATSConfig(max_iterations=6, branching_factor=2, max_depth=4)
        result = LATSEngine(config=config, adapter=HeuristicOfflineAdapter()).search(unsolvable_code)

        self.assertFalse(result.success)
        self.assertEqual(result.iterations, 6)
        self.assertEqual(result.termination_reason, "max_iterations_reached")
        non_root = [n for n in iter_tree_nodes(result.root) if n.depth > 0]
        self.assertAlmostEqual(result.best_node.value, max(n.value for n in non_root), places=6)

    def test_environment_clone_and_restore_isolation(self) -> None:
        code_env = CodeRepairEnv()
        snap0 = code_env.get_state_snapshot()
        clone_a = code_env.clone()
        clone_a.step("patch_quick_boundary_shortcut")
        self.assertNotEqual(code_env.source_code, clone_a.source_code)

        code_env.step("patch_filter_invalid_spans")
        code_env.restore(snap0)
        self.assertEqual(code_env.get_state_snapshot(), snap0)

        plan_env = MultiStepPlanningEnv()
        plan_snap = plan_env.get_state_snapshot()
        plan_clone = plan_env.clone()
        plan_clone.step("cross_express_bridge")
        self.assertNotEqual(plan_env.get_state_snapshot(), plan_clone.get_state_snapshot())

        plan_env.step("move_to_corridor")
        plan_env.restore(plan_snap)
        self.assertEqual(plan_env.get_state_snapshot(), plan_snap)


class TestHTTPAdaptersAndCLI(unittest.TestCase):
    """Offline tests for stdlib urllib LLM adapters and CLI JSON execution."""

    def test_openai_and_anthropic_adapters_parse_mocked_responses(self) -> None:
        class _FakeHTTPResponse:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._raw = json.dumps(payload).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> _FakeHTTPResponse:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        openai_payloads = [
            {"choices": [{"message": {"content": '{"actions": ["act_b", "act_a"]}'}}]},
            {"choices": [{"message": {"content": '{"score": 0.82}'}}]},
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "critique": "act_x hit dead-end",
                                    "avoid_actions": ["act_x"],
                                    "recommended_focus": ["act_b"],
                                    "root_cause_action": "act_x",
                                }
                            )
                        }
                    }
                ]
            },
        ]
        with patch("urllib.request.urlopen", side_effect=[_FakeHTTPResponse(p) for p in openai_payloads]):
            oa = OpenAIAdapter(api_key="test-key", model="gpt-4o-mini")
            acts = oa.propose_actions("task", [], ["act_a", "act_b"], [], k=2)
            self.assertEqual(acts, ["act_b", "act_a"])
            self.assertAlmostEqual(oa.score_state("task", [], "obs", []), 0.82)
            ref = oa.reflect_on_failure("task", [("act_x", "fail")], "fail")
            self.assertEqual(ref.avoid_actions, ("act_x",))

        anthropic_payloads = [
            {"content": [{"type": "text", "text": '{"actions": ["act_a"]}'}]},
            {"content": [{"type": "text", "text": '{"score": 0.64}'}]},
        ]
        with patch(
            "urllib.request.urlopen",
            side_effect=[_FakeHTTPResponse(p) for p in anthropic_payloads],
        ):
            aa = AnthropicAdapter(api_key="test-key", model="messages-v1")
            self.assertEqual(aa.propose_actions("task", [], ["act_a", "act_b"], [], k=1), ["act_a"])
            self.assertAlmostEqual(aa.score_state("task", [], "obs", []), 0.64)

        with patch.dict(os.environ, {}, clear=True):
            self.assertIsInstance(build_default_adapter(), HeuristicOfflineAdapter)

    def test_cli_offline_json_benchmark(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            exit_code = cli_main(["--offline", "--json", "--max-iterations", "15"])
        self.assertEqual(exit_code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload["results"]), 2)
        for entry in payload["results"]:
            self.assertFalse(entry["react"]["success"])
            self.assertTrue(entry["lats"]["success"])
            self.assertTrue(entry["lats"]["verified_success"])


if __name__ == "__main__":
    unittest.main()
