"""Six-phase LATS MCTS engine and greedy ReAct baseline comparator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from .envs import BaseEnvironment
from .llm_adapter import LanguageModelAdapter, build_default_adapter
from .tree import (
    FailureReflection,
    SearchNode,
    backpropagate,
    collect_context_reflections,
    collect_subtree_reflections,
    extract_best_node,
    iter_tree_nodes,
    select_best_child,
)


def evaluate_combined_value(
    lm_score: float,
    env_score: float,
    lm_weight: float = 0.5,
) -> float:
    """Compute V(s) = lambda * LM_score + (1 - lambda) * env_score."""
    if not (0.0 <= lm_weight <= 1.0):
        raise ValueError(f"lm_weight (lambda) must be in [0.0, 1.0], got {lm_weight}")
    clamped_lm = min(1.0, max(0.0, float(lm_score)))
    clamped_env = min(1.0, max(0.0, float(env_score)))
    return round(lm_weight * clamped_lm + (1.0 - lm_weight) * clamped_env, 6)


@dataclass(frozen=True)
class LATSConfig:
    """Hyperparameters governing the six-phase LATS Monte Carlo Tree Search loop."""

    max_iterations: int = 25
    branching_factor: int = 3
    exploration_weight: float = math.sqrt(2.0)
    lm_weight: float = 0.5
    max_depth: int = 8
    rollout_candidates: int = 2
    max_reflections_in_context: int = 8
    enable_reflection: bool = True

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if self.branching_factor < 1:
            raise ValueError("branching_factor must be >= 1")
        if self.exploration_weight < 0.0:
            raise ValueError("exploration_weight must be >= 0.0")
        if not (0.0 <= self.lm_weight <= 1.0):
            raise ValueError("lm_weight must be within [0.0, 1.0]")
        if self.max_depth < 1:
            raise ValueError("max_depth must be >= 1")


@dataclass
class SearchStatistics:
    """Audit metrics collected across a LATS search run."""

    iterations_run: int = 0
    total_nodes: int = 1
    uct_selections: int = 0
    expansions: int = 0
    reflection_conditioned_expansions: int = 0
    evaluations: int = 0
    simulation_steps: int = 0
    backpropagations: int = 0
    terminal_failures: int = 0
    reflections_generated: int = 0
    max_depth_reached: int = 0


@dataclass(frozen=True)
class IterationTrace:
    """Per-iteration audit record across all six LATS phases."""

    iteration: int
    selected_path: tuple[str, ...]
    expanded_actions: tuple[str, ...]
    simulated_leaf_path: tuple[str, ...]
    leaf_value: float
    leaf_terminal: bool
    leaf_success: bool
    reflection_added: str | None


@dataclass
class LATSResult:
    """Complete search result returned by `LATSEngine.search`."""

    success: bool
    best_node: SearchNode
    root: SearchNode
    iterations: int
    termination_reason: str
    verified_success: bool
    reflections: list[FailureReflection] = field(default_factory=list)
    statistics: SearchStatistics = field(default_factory=SearchStatistics)
    traces: list[IterationTrace] = field(default_factory=list)

    @property
    def trajectory(self) -> list[tuple[str, str]]:
        """Action-observation pairs along the winning or highest-value trajectory."""
        return self.best_node.trajectory()

    @property
    def actions(self) -> list[str]:
        """Sequence of actions along `best_node`."""
        return [act for act, _ in self.best_node.trajectory()]


@dataclass(frozen=True)
class ReActResult:
    """Outcome of single-path greedy ReAct execution without tree search."""

    success: bool
    trajectory: list[tuple[str, str]]
    steps: int
    final_score: float
    final_observation: str
    termination_reason: str

    @property
    def actions(self) -> list[str]:
        return [act for act, _ in self.trajectory]


class LATSEngine:
    """Six-phase Language Agent Tree Search controller."""

    def __init__(
        self,
        config: LATSConfig | None = None,
        adapter: LanguageModelAdapter | None = None,
    ) -> None:
        self.config = config or LATSConfig()
        self.adapter = adapter or build_default_adapter()
        self.reflection_buffer: list[FailureReflection] = []

    def search(self, env: BaseEnvironment) -> LATSResult:
        """Execute LATS MCTS over clones of `env` until verified success or budget expiry."""
        self.reflection_buffer = []
        base_env = env.clone()
        initial_snapshot = base_env.get_state_snapshot()
        init_env_score, init_terminal, init_success = base_env.evaluate_state()
        task = base_env.task_description()
        init_obs = base_env.initial_observation()
        init_lm = 1.0 if init_success else self.adapter.score_state(task, [], init_obs, [])
        init_val = evaluate_combined_value(init_lm, init_env_score, self.config.lm_weight)

        root = SearchNode(
            task=task,
            observation=init_obs,
            action=None,
            parent=None,
            depth=0,
            env_snapshot=initial_snapshot,
            evaluated_value=init_val,
            lm_score=init_lm,
            env_score=init_env_score,
            is_terminal=init_terminal,
            is_success=init_success,
        )

        stats = SearchStatistics(total_nodes=1, evaluations=1)
        traces: list[IterationTrace] = []

        if root.is_terminal and root.is_success:
            backpropagate(root, 1.0)
            stats.backpropagations += 1
            return LATSResult(
                success=True,
                best_node=root,
                root=root,
                iterations=0,
                termination_reason="initial_state_solved",
                verified_success=True,
                reflections=[],
                statistics=stats,
                traces=traces,
            )

        for iteration in range(1, self.config.max_iterations + 1):
            stats.iterations_run = iteration

            # Phase 1: Selection via UCT
            selected = self._select(root, base_env, stats)
            selected_path = tuple(act for act, _ in selected.trajectory())

            # Phase 2 & Phase 3: Expansion & Combined Evaluation
            rollout_start, expanded_actions = self._expand_and_evaluate(selected, base_env, stats)

            # Phase 4: Simulation rollout to terminal or max_depth
            leaf = self._simulate(rollout_start, base_env, stats)

            # Phase 5: Backpropagation up to root
            rollout_value = 1.0 if (leaf.is_terminal and leaf.is_success) else leaf.evaluated_value
            backpropagate(leaf, rollout_value)
            stats.backpropagations += 1

            # Check early-exit on verified terminal success
            if leaf.is_terminal and leaf.is_success:
                verified = self._verify_trajectory(base_env, initial_snapshot, leaf.trajectory())
                if verified:
                    traces.append(
                        IterationTrace(
                            iteration=iteration,
                            selected_path=selected_path,
                            expanded_actions=expanded_actions,
                            simulated_leaf_path=tuple(act for act, _ in leaf.trajectory()),
                            leaf_value=rollout_value,
                            leaf_terminal=True,
                            leaf_success=True,
                            reflection_added=None,
                        )
                    )
                    stats.total_nodes = len(iter_tree_nodes(root))
                    return LATSResult(
                        success=True,
                        best_node=leaf,
                        root=root,
                        iterations=iteration,
                        termination_reason="terminal_success",
                        verified_success=True,
                        reflections=list(self.reflection_buffer),
                        statistics=stats,
                        traces=traces,
                    )

            # Phase 6: Reflection on failed terminal or depth-exhausted leaves
            reflection_text = self._reflect(leaf, stats)

            traces.append(
                IterationTrace(
                    iteration=iteration,
                    selected_path=selected_path,
                    expanded_actions=expanded_actions,
                    simulated_leaf_path=tuple(act for act, _ in leaf.trajectory()),
                    leaf_value=rollout_value,
                    leaf_terminal=leaf.is_terminal,
                    leaf_success=leaf.is_success,
                    reflection_added=reflection_text,
                )
            )

        stats.total_nodes = len(iter_tree_nodes(root))
        best_node = extract_best_node(root)
        return LATSResult(
            success=False,
            best_node=best_node,
            root=root,
            iterations=self.config.max_iterations,
            termination_reason="max_iterations_reached",
            verified_success=False,
            reflections=list(self.reflection_buffer),
            statistics=stats,
            traces=traces,
        )

    def _gather_reflections(self, node: SearchNode) -> list[FailureReflection]:
        if not self.config.enable_reflection:
            return []
        limit = self.config.max_reflections_in_context
        local_refs = collect_context_reflections(node, max_reflections=limit)
        seen = {(r.critique, r.trajectory_actions) for r in local_refs}
        combined = list(local_refs)
        for ref in reversed(self.reflection_buffer):
            if len(combined) >= limit:
                break
            key = (ref.critique, ref.trajectory_actions)
            if key not in seen:
                seen.add(key)
                combined.append(ref)
        return combined[:limit]

    def _select(
        self,
        root: SearchNode,
        base_env: BaseEnvironment,
        stats: SearchStatistics,
    ) -> SearchNode:
        """Phase 1: Descend from root via UCT until reaching an expandable or terminal node."""
        node = root
        while not node.is_terminal and node.depth < self.config.max_depth:
            if not node.is_expanded:
                return node

            if not node.children:
                return node

            # Check if reflection-conditioned progressive widening applies at `node`:
            # once all existing children have been visited at least once and either new
            # failure reflections accumulated in this subtree or all current child subtrees
            # terminated in failure, expand remaining untried actions at `node`.
            if not node.expansion_exhausted and all(child.visits > 0 for child in node.children):
                subtree_ref_count = len(collect_subtree_reflections(node))
                has_new_reflection = (
                    self.config.enable_reflection
                    and subtree_ref_count > node.last_expansion_reflection_count
                )
                all_children_failed = all(child.is_subtree_exhausted() for child in node.children)

                if has_new_reflection or all_children_failed:
                    probe_env = base_env.clone()
                    probe_env.restore(node.env_snapshot)
                    legal = probe_env.available_actions()
                    existing = {c.action for c in node.children if c.action is not None}
                    untried = [act for act in legal if act not in existing]
                    if untried:
                        return node
                    node.expansion_exhausted = True

            node = select_best_child(node, exploration_weight=self.config.exploration_weight)
            stats.uct_selections += 1
        return node

    def _expand_and_evaluate(
        self,
        node: SearchNode,
        base_env: BaseEnvironment,
        stats: SearchStatistics,
    ) -> tuple[SearchNode, tuple[str, ...]]:
        """Phase 2 (Expansion) & Phase 3 (Combined LM + Environment Evaluation)."""
        if node.is_terminal or node.depth >= self.config.max_depth:
            return (node, ())

        node_env = base_env.clone()
        node_env.restore(node.env_snapshot)
        available = node_env.available_actions()
        if not available:
            node.is_terminal = True
            node.is_expanded = True
            node.expansion_exhausted = True
            return (node, ())

        existing_actions = {child.action for child in node.children if child.action is not None}
        untried = [act for act in available if act not in existing_actions]
        if not untried:
            node.is_expanded = True
            node.expansion_exhausted = True
            return (select_best_child(node, self.config.exploration_weight), ())

        context_reflections = self._gather_reflections(node)
        descriptions = {act: node_env.action_description(act) for act in available}
        proposed = self.adapter.propose_actions(
            task=node.task,
            trajectory=node.trajectory(),
            available_actions=available,
            reflections=context_reflections,
            k=min(self.config.branching_factor, len(untried)),
            excluded_actions=existing_actions,
            action_descriptions=descriptions,
        )

        distinct_actions: list[str] = []
        for act in proposed:
            if act in untried and act not in distinct_actions:
                distinct_actions.append(act)
            if len(distinct_actions) >= self.config.branching_factor:
                break

        if not distinct_actions:
            distinct_actions = untried[: min(self.config.branching_factor, len(untried))]

        stats.expansions += 1
        if context_reflections:
            stats.reflection_conditioned_expansions += 1

        new_children: list[SearchNode] = []
        for act in distinct_actions:
            child_env = node_env.clone()
            outcome = child_env.step(act)
            child = SearchNode(
                task=node.task,
                observation=outcome.observation,
                action=act,
                parent=node,
                depth=node.depth + 1,
                env_snapshot=child_env.get_state_snapshot(),
                is_terminal=outcome.is_terminal,
                is_success=outcome.is_success,
                metadata=dict(outcome.info),
            )
            lm_score = (
                1.0
                if outcome.is_success
                else self.adapter.score_state(
                    task=node.task,
                    trajectory=child.trajectory(),
                    observation=outcome.observation,
                    reflections=context_reflections,
                )
            )
            env_score = 1.0 if outcome.is_success else outcome.env_score
            child.lm_score = lm_score
            child.env_score = env_score
            child.evaluated_value = (
                1.0
                if outcome.is_success
                else evaluate_combined_value(lm_score, env_score, self.config.lm_weight)
            )

            node.children.append(child)
            new_children.append(child)
            stats.evaluations += 1
            stats.max_depth_reached = max(stats.max_depth_reached, child.depth)

        node.is_expanded = True
        node.last_expansion_reflection_count = len(collect_subtree_reflections(node))
        if len(node.children) >= len(available):
            node.expansion_exhausted = True

        # Prioritize immediate verified terminal success if any expanded child solved the task.
        for child in new_children:
            if child.is_terminal and child.is_success:
                return (child, tuple(distinct_actions))

        new_children.sort(key=lambda c: c.evaluated_value, reverse=True)
        return (new_children[0], tuple(distinct_actions))

    def _simulate(
        self,
        start_node: SearchNode,
        base_env: BaseEnvironment,
        stats: SearchStatistics,
    ) -> SearchNode:
        """Phase 4: Roll out from `start_node` to a terminal state or `max_depth`."""
        curr = start_node
        while not curr.is_terminal and curr.depth < self.config.max_depth:
            sim_env = base_env.clone()
            sim_env.restore(curr.env_snapshot)
            available = sim_env.available_actions()
            if not available:
                _, is_term, is_succ = sim_env.evaluate_state()
                curr.is_terminal = is_term or True
                curr.is_success = is_succ
                break

            reflections = self._gather_reflections(curr)
            descriptions = {act: sim_env.action_description(act) for act in available}
            existing_by_action = {c.action: c for c in curr.children if c.action is not None}
            excluded = (
                set(existing_by_action.keys())
                if len(existing_by_action) < len(available)
                else set()
            )

            proposed = self.adapter.propose_actions(
                task=curr.task,
                trajectory=curr.trajectory(),
                available_actions=available,
                reflections=reflections,
                k=min(max(1, self.config.rollout_candidates), len(available)),
                excluded_actions=excluded,
                action_descriptions=descriptions,
            )
            if not proposed:
                fallback_pool = [a for a in available if a not in excluded] or available
                proposed = fallback_pool[:1]

            evaluated_candidates: list[tuple[int, float, int, SearchNode, bool]] = []
            for idx, act in enumerate(proposed):
                if act in existing_by_action:
                    existing_child = existing_by_action[act]
                    evaluated_candidates.append(
                        (
                            1 if existing_child.is_success else 0,
                            existing_child.evaluated_value,
                            -idx,
                            existing_child,
                            True,
                        )
                    )
                    continue

                step_env = sim_env.clone()
                outcome = step_env.step(act)
                cand = SearchNode(
                    task=curr.task,
                    observation=outcome.observation,
                    action=act,
                    parent=curr,
                    depth=curr.depth + 1,
                    env_snapshot=step_env.get_state_snapshot(),
                    is_terminal=outcome.is_terminal,
                    is_success=outcome.is_success,
                    metadata=dict(outcome.info),
                )
                lm_score = (
                    1.0
                    if outcome.is_success
                    else self.adapter.score_state(
                        task=curr.task,
                        trajectory=cand.trajectory(),
                        observation=outcome.observation,
                        reflections=reflections,
                    )
                )
                env_score = 1.0 if outcome.is_success else outcome.env_score
                cand.lm_score = lm_score
                cand.env_score = env_score
                cand.evaluated_value = (
                    1.0
                    if outcome.is_success
                    else evaluate_combined_value(lm_score, env_score, self.config.lm_weight)
                )
                stats.evaluations += 1
                evaluated_candidates.append(
                    (1 if cand.is_success else 0, cand.evaluated_value, -idx, cand, False)
                )

            evaluated_candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            _, _, _, best_cand, already_attached = evaluated_candidates[0]
            if not already_attached:
                curr.children.append(best_cand)
                if len(available) == 1:
                    curr.is_expanded = True
                    curr.expansion_exhausted = True

            curr = best_cand
            stats.simulation_steps += 1
            stats.max_depth_reached = max(stats.max_depth_reached, curr.depth)

        return curr

    def _reflect(
        self,
        leaf: SearchNode,
        stats: SearchStatistics,
    ) -> str | None:
        """Phase 6: Generate and store structured failure critique on failed terminal leaf."""
        failed_leaf = (leaf.is_terminal and not leaf.is_success) or (
            leaf.depth >= self.config.max_depth and not leaf.is_success
        )
        if not failed_leaf:
            return None

        if not leaf.reflections:
            stats.terminal_failures += 1

        if not self.config.enable_reflection or leaf.reflections:
            return None

        reflection = self.adapter.reflect_on_failure(
            task=leaf.task,
            trajectory=leaf.trajectory(),
            final_observation=leaf.observation,
            info=leaf.metadata,
        )
        leaf.reflections.append(reflection)
        self.reflection_buffer.append(reflection)
        stats.reflections_generated += 1
        return reflection.critique

    @staticmethod
    def _verify_trajectory(
        base_env: BaseEnvironment,
        initial_snapshot: object,
        trajectory: list[tuple[str, str]],
    ) -> bool:
        """Replay a candidate winning trajectory from initial snapshot to confirm terminal success."""
        verifier = base_env.clone()
        verifier.restore(initial_snapshot)
        for action, _ in trajectory:
            if action not in verifier.available_actions():
                return False
            verifier.step(action)
        _, is_terminal, is_success = verifier.evaluate_state()
        return bool(is_terminal and is_success)


def run_greedy_react(
    env: BaseEnvironment,
    adapter: LanguageModelAdapter | None = None,
    max_steps: int = 8,
) -> ReActResult:
    """Single-path greedy ReAct baseline without tree backtracking or sibling reflections."""
    policy = adapter or build_default_adapter()
    work_env = env.clone()
    task = work_env.task_description()
    trajectory: list[tuple[str, str]] = []
    last_obs = work_env.initial_observation()
    score, is_terminal, is_success = work_env.evaluate_state()

    if is_terminal:
        return ReActResult(
            success=is_success,
            trajectory=trajectory,
            steps=0,
            final_score=score,
            final_observation=last_obs,
            termination_reason="initial_terminal",
        )

    for step_idx in range(1, max_steps + 1):
        available = work_env.available_actions()
        if not available:
            break
        descriptions = {act: work_env.action_description(act) for act in available}
        proposed = policy.propose_actions(
            task=task,
            trajectory=trajectory,
            available_actions=available,
            reflections=[],
            k=1,
            action_descriptions=descriptions,
        )
        if not proposed:
            break
        chosen_action = proposed[0]
        outcome = work_env.step(chosen_action)
        trajectory.append((chosen_action, outcome.observation))
        last_obs = outcome.observation
        score = outcome.env_score
        if outcome.is_terminal:
            return ReActResult(
                success=outcome.is_success,
                trajectory=trajectory,
                steps=step_idx,
                final_score=score,
                final_observation=last_obs,
                termination_reason="terminal_success" if outcome.is_success else "terminal_failure",
            )

    final_score, _, final_success = work_env.evaluate_state()
    return ReActResult(
        success=final_success,
        trajectory=trajectory,
        steps=len(trajectory),
        final_score=final_score,
        final_observation=last_obs,
        termination_reason="max_steps_exhausted",
    )
