# Unified Monte Carlo Tree Search and Reflection Agent Engine

Python standard-library implementation of **Language Agent Tree Search (LATS)** — a Monte Carlo Tree Search (MCTS) agent framework unifying reasoning, external environment execution, combined value estimation, and self-reflection.

- **Upstream Paper:** *Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models* (Zhou et al., 2023)
  - Abstract: <https://arxiv.org/abs/2310.04406>
  - Full HTML Paper: <https://arxiv.org/html/2310.04406v1>

---

## Problem Statement

Purely internal tree search (such as Tree-of-Thoughts) evaluates branches without grounding intermediate states against live external environment execution, while linear trial-and-error reflection (such as ReAct or single-trajectory Reflexion) commits irreversibly to a single path and cannot backtrack to promising intermediate decision nodes when an appealing early shortcut turns into a dead end.

**LATS** resolves both limitations by modeling trajectories as tree nodes $`s = (x, [(a_1, o_1), \dots, (a_i, o_i)])`$ holding clonable environment state snapshots, balancing exploration and exploitation via Upper Confidence Bounds for Trees (UCT), scoring states with both heuristic/LM estimates and live external environment rewards, and feeding structured failure reflections back into subsequent sibling and ancestor expansions.

---

## Six-Phase LATS Architecture

![Language agent tree search alternates exploration, rollout and backpropagation with reflection after failure.](docs/architecture.svg)

### Core Equations & Algorithmic Mechanisms

#### Trajectory State Representation

Each `SearchNode` represents $`s = (x, [(a_1, o_1), \dots, (a_i, o_i)])`$ and stores its visit count $`N(s)`$, cumulative value, empirical mean value $`V(s)`$, terminal and success flags, structured `FailureReflection` list, and an immutable environment snapshot supporting exact `clone()` and `restore()`.

#### Phase 1 — UCT Selection

Starting from the root, `LATSEngine` selects a visited child with the highest UCT score once all eligible children have been visited.

```math
\mathrm{UCT}(s) = V(s) + w \sqrt{\frac{\ln N(\mathrm{parent}(s))}{N(s)}}
```

Unvisited children ($`N(s) = 0`$) take priority with $`\mathrm{UCT}(s) = +\infty`$. The initial evaluation breaks ties.

#### Phase 2 — Reflection-Conditioned Expansion

At the selected node, `collect_context_reflections` aggregates `FailureReflection` records from failed sibling subtrees and ancestor subtrees. The proposer samples up to $`n`$ distinct legal actions while penalizing disproven sub-plans and prioritizing unmet prerequisites identified in earlier failure critiques. If all initial children of a node have been visited and new failure reflections unlock untried alternatives, progressive reflection-conditioned widening expands remaining untried actions at the parent node.

#### Phase 3 — Combined LM + External Environment Evaluation

The engine executes each candidate in a cloned environment. It clamps the model score $`L(s)`$ and environment score $`E(s)`$ to $`[0,1]`$ before combining them. A successful state receives a score of 1.

```math
V_{\mathrm{eval}}(s) = \lambda L(s) + (1 - \lambda) E(s), \qquad \lambda \in [0,1].
```

#### Phase 4 — Simulation Rollout

From the highest-evaluated child, the engine rolls out a cloned environment up to a terminal state or `max_depth`, materializing visited nodes along the simulated trajectory.

#### Phase 5 — Ancestor Backpropagation

The leaf outcome $`r`$ propagates to every node on the path from the simulated leaf to the root.

```math
\begin{aligned}
N_{\mathrm{new}}(s) &= N_{\mathrm{old}}(s) + 1, \\[4pt]
V_{\mathrm{new}}(s) &= \frac{N_{\mathrm{old}}(s) V_{\mathrm{old}}(s) + r}{N_{\mathrm{old}}(s) + 1}.
\end{aligned}
```

If a terminal leaf reports `is_success=True`, the engine replays the full action sequence from a fresh initial snapshot to verify completion and exits early.

#### Phase 6 — Structured Failure Reflection

When a rollout reaches a failed terminal leaf (or exhausts `max_depth` without solving the task), the reflector produces a structured `FailureReflection` (`critique`, `avoid_actions`, `recommended_focus`, `root_cause_action`) stored on the failed leaf and indexed in the engine's reflection buffer. When `max_iterations` expires without a solution (e.g., on an unsolvable task), the engine terminates cleanly and returns the highest-value node along with full tree audit statistics.

---

## Code Map

| File | Responsibility |
| :--- | :--- |
| `lats_search/__init__.py` | Public package exports for nodes, UCT utilities, engine, environments, and policy adapters. |
| `lats_search/tree.py` | `SearchNode` trajectory state $`s = (x, [(a_1, o_1), \dots, (a_i, o_i)])`$, `FailureReflection`, `compute_uct`, `select_best_child`, `backpropagate`, sibling/ancestor reflection collectors, and `extract_best_node`. |
| `lats_search/engine.py` | Six-phase `LATSEngine` controller, `LATSConfig`, `evaluate_combined_value`, trajectory replay verifier, audit `SearchStatistics`, and single-path `run_greedy_react` baseline comparator. |
| `lats_search/envs.py` | `BaseEnvironment` snapshot protocol plus two deterministic offline benchmarks supporting exact `clone()`/`restore()`: `CodeRepairEnv` (multi-step Python patch selection executed against deterministic unit tests) and `MultiStepPlanningEnv` (facility recovery puzzle with deceptive one-way dead-ends). |
| `lats_search/llm_adapter.py` | `LanguageModelAdapter` interface, deterministic offline `HeuristicOfflineAdapter`, and optional stdlib `urllib.request` HTTP adapters (`OpenAIAdapter`, `AnthropicAdapter`). |
| `lats_search/cli.py` | CLI benchmark runner comparing single-path Greedy ReAct against six-phase LATS across both offline environments (human-readable report or `--json`). |
| `lats_search/__main__.py` | Module entry point enabling `python -m lats_search`. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_lats.py` | `unittest` suite covering UCT exploration-exploitation balance, dead-end backtracking with sibling and parent failure reflections, unsolvable budget termination, snapshot isolation, mocked HTTP adapters, and CLI execution. |

---

## Run & Test Instructions

Requires Python 3.10 or newer and only the standard library.

### 1. Run the ReAct vs. LATS Benchmark CLI

```bash
python -m lats_search
```

Optional CLI flags:

```bash
python -m lats_search --env all --max-iterations 20 --branching-factor 2 --lm-weight 0.5
python -m lats_search --offline --json
```

### 2. Run the Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

### 3. Optional Live LLM HTTP Adapters

Without API keys, `lats_search` uses the deterministic `HeuristicOfflineAdapter`. To use a live endpoint, choose one provider. If both are configured, OpenAI takes precedence. Use `--offline` for deterministic local runs.

```bash
# OpenAI Chat Completions
export OPENAI_API_KEY="your-openai-key"
export OPENAI_MODEL="gpt-4o-mini"
python -m lats_search

# Anthropic Messages API
export ANTHROPIC_API_KEY="your-anthropic-key"
export ANTHROPIC_MODEL="your-anthropic-model-id"
python -m lats_search
```
