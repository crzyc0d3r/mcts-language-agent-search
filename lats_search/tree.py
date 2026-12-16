"""Search tree structures, UCT selection, trajectory extraction, and backpropagation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class FailureReflection:
    """Structured failure critique attached to a failed terminal leaf."""

    failed_action: str
    critique: str
    avoid_actions: tuple[str, ...] = ()
    recommended_focus: tuple[str, ...] = ()
    root_cause_action: str | None = None
    trajectory_actions: tuple[str, ...] = ()

    def format_for_prompt(self) -> str:
        """Render the critique into a compact prompt-ready block."""
        avoid_part = ", ".join(self.avoid_actions) if self.avoid_actions else "none"
        focus_part = ", ".join(self.recommended_focus) if self.recommended_focus else "none"
        trace_part = " -> ".join(self.trajectory_actions) if self.trajectory_actions else self.failed_action
        return (
            f"[Failed trace: {trace_part}] {self.critique} | "
            f"Avoid: [{avoid_part}] | Focus: [{focus_part}]"
        )


@dataclass
class SearchNode:
    """LATS tree node representing partial trajectory s = [x, a_{1..i}, o_{1..i}]."""

    task: str
    observation: str
    action: str | None = None
    parent: SearchNode | None = None
    children: list[SearchNode] = field(default_factory=list)
    depth: int = 0
    env_snapshot: Any = None
    visits: int = 0
    cumulative_value: float = 0.0
    evaluated_value: float = 0.0
    lm_score: float = 0.0
    env_score: float = 0.0
    is_terminal: bool = False
    is_success: bool = False
    is_expanded: bool = False
    expansion_exhausted: bool = False
    last_expansion_reflection_count: int = 0
    reflections: list[FailureReflection] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def value(self) -> float:
        """Mean backpropagated value V(s), falling back to evaluated_value when unvisited."""
        if self.visits > 0:
            return self.cumulative_value / self.visits
        return self.evaluated_value

    def path_from_root(self) -> list[SearchNode]:
        """Return ordered list of nodes [root, ..., self]."""
        chain: list[SearchNode] = []
        curr: SearchNode | None = self
        while curr is not None:
            chain.append(curr)
            curr = curr.parent
        chain.reverse()
        return chain

    def trajectory(self) -> list[tuple[str, str]]:
        """Return ordered action-observation pairs [(a_1, o_1), ..., (a_i, o_i)]."""
        steps: list[tuple[str, str]] = []
        for node in self.path_from_root():
            if node.action is not None:
                steps.append((node.action, node.observation))
        return steps

    def state_sequence(self) -> tuple[str, list[tuple[str, str]]]:
        """Return state tuple (x, [(a_1, o_1), ..., (a_i, o_i)])."""
        return (self.task, self.trajectory())

    def uct_score(self, exploration_weight: float = math.sqrt(2.0)) -> float:
        """Compute UCT(s) = V(s) + w * sqrt(ln N(parent) / N(s))."""
        return compute_uct(self, exploration_weight=exploration_weight)

    def is_subtree_exhausted(self) -> bool:
        """Return True if this node and all descendants are failed terminals with no untried actions."""
        if self.is_terminal:
            return not self.is_success
        if not self.is_expanded or not self.expansion_exhausted:
            return False
        if not self.children:
            return True
        return all(child.is_subtree_exhausted() for child in self.children)


def compute_uct(
    node: SearchNode,
    exploration_weight: float = math.sqrt(2.0),
) -> float:
    """Compute UCT(s) = V(s) + w * sqrt(ln N(parent) / N(s)), prioritizing unvisited nodes."""
    if node.visits == 0:
        return math.inf
    if node.parent is None or node.parent.visits <= 0:
        return node.value
    parent_visits = max(1, node.parent.visits)
    exploration = exploration_weight * math.sqrt(math.log(parent_visits) / node.visits)
    return node.value + exploration


def select_best_child(
    node: SearchNode,
    exploration_weight: float = math.sqrt(2.0),
) -> SearchNode:
    """Select the child of `node` maximizing UCT, giving unvisited children priority."""
    if not node.children:
        raise ValueError("Cannot select a child from a node with no children.")

    unvisited: list[tuple[float, int, SearchNode]] = []
    visited: list[tuple[float, float, int, SearchNode]] = []

    for idx, child in enumerate(node.children):
        if child.visits == 0:
            unvisited.append((child.evaluated_value, -idx, child))
        else:
            score = compute_uct(child, exploration_weight=exploration_weight)
            visited.append((score, child.evaluated_value, -idx, child))

    if unvisited:
        unvisited.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return unvisited[0][2]

    visited.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return visited[0][3]


def backpropagate(node: SearchNode, value: float) -> int:
    """Propagate scalar `value` from `node` up to the root, updating visit counts and values."""
    updated = 0
    curr: SearchNode | None = node
    while curr is not None:
        curr.visits += 1
        curr.cumulative_value += value
        updated += 1
        curr = curr.parent
    return updated


def iter_tree_nodes(root: SearchNode) -> list[SearchNode]:
    """Return all nodes in breadth-first order starting from `root`."""
    ordered: list[SearchNode] = []
    frontier: deque[SearchNode] = deque([root])
    while frontier:
        curr = frontier.popleft()
        ordered.append(curr)
        frontier.extend(curr.children)
    return ordered


def collect_subtree_reflections(root: SearchNode) -> list[FailureReflection]:
    """Collect unique FailureReflections stored anywhere in `root`'s subtree."""
    collected: list[FailureReflection] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()

    stack: list[SearchNode] = [root]
    while stack:
        curr = stack.pop()
        for ref in curr.reflections:
            key = (ref.critique, ref.trajectory_actions)
            if key not in seen:
                seen.add(key)
                collected.append(ref)
        for child in reversed(curr.children):
            stack.append(child)
    return collected


def collect_context_reflections(
    node: SearchNode,
    max_reflections: int = 8,
) -> list[FailureReflection]:
    """Gather failure reflections from `node`, sibling subtrees, and ancestor subtrees."""
    if max_reflections <= 0:
        return []

    collected: list[FailureReflection] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()

    def _add_from(subroot: SearchNode) -> None:
        for ref in collect_subtree_reflections(subroot):
            key = (ref.critique, ref.trajectory_actions)
            if key not in seen:
                seen.add(key)
                collected.append(ref)

    _add_from(node)
    curr: SearchNode | None = node.parent
    prev: SearchNode = node
    while curr is not None and len(collected) < max_reflections:
        for ref in curr.reflections:
            key = (ref.critique, ref.trajectory_actions)
            if key not in seen:
                seen.add(key)
                collected.append(ref)
        for sibling in curr.children:
            if sibling is not prev:
                _add_from(sibling)
        prev = curr
        curr = curr.parent

    return collected[:max_reflections]


def extract_best_node(root: SearchNode) -> SearchNode:
    """Return verified success terminal node if present, else highest-value explored node."""
    all_nodes = iter_tree_nodes(root)
    winning = [n for n in all_nodes if n.is_terminal and n.is_success]
    if winning:
        winning.sort(key=lambda n: (n.value, n.evaluated_value, -n.depth), reverse=True)
        return winning[0]

    candidates = [n for n in all_nodes if n.depth > 0] or [root]
    candidates.sort(
        key=lambda n: (
            n.value,
            n.evaluated_value,
            n.visits,
            -n.depth,
        ),
        reverse=True,
    )
    return candidates[0]


def extract_best_trajectory(root: SearchNode) -> list[tuple[str, str]]:
    """Extract the action-observation trajectory of the highest-value node in `root`."""
    return extract_best_node(root).trajectory()
