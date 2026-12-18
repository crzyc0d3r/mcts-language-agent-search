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

## Practical Use Cases

Three standalone offline workflows under `use_cases/` apply six-phase LATS (`LATSEngine`, `LATSConfig`, `BaseEnvironment`, `LanguageModelAdapter`, `compute_uct`, and `run_greedy_react`) to realistic operational domains with zero third-party dependencies or API keys.

```bash
python -m use_cases
python -m use_cases --json
python -m use_cases --case sql_migration_verifier --json
```

1. **Production Incident Remediation Tree Search (`use_cases/incident_remediation_planner.py`)**
   - Implements `IncidentRemediationEnv(BaseEnvironment)` with immutable `IncidentSnapshot` cloning/restoration, modeling a cascading database connection-pool exhaustion outage with deceptive recovery shortcuts (`quick_restart_all_pods`, `rush_failover_without_drain`, `rush_autoscale_fleet`, `quick_flush_dns_cache`, `shortcut_restore_traffic_early`, `quick_bypass_drain_check`, `quick_skip_canary_restore`).
   - Compares single-path Greedy ReAct, MCTS without reflection (`enable_reflection=False`), and full six-phase LATS (`enable_reflection=True`): Greedy ReAct fails in 2 steps (`score=0.05`) and no-reflection MCTS exhausts all 12 iterations without solving, whereas reflection-conditioned LATS discovers and replays the verified 5-step SLO recovery plan in 5 iterations (saving 7 iterations via 3 failure reflections and 2 reflection-conditioned expansions).

2. **Live SQLite Schema & Data Migration Verifier (`use_cases/sql_migration_verifier.py`)**
   - Implements `SQLMigrationEnv(BaseEnvironment)` executing real DDL and DML statements inside isolated in-memory `sqlite3` databases (`PRAGMA foreign_keys = ON`) rebuilt deterministically from `SQLMigrationSnapshot`.
   - Evaluates five live SQLite invariants per step (customer backfill, normalized `orders_v2` schema, exact row-count and revenue conservation, zero `PRAGMA foreign_key_check` violations, and clean legacy table swap). Greedy ReAct drops the legacy table destructively (`0/5` checks), while LATS backtracks out of destructive drops and foreign-key errors to verify all `5/5` invariants in 3 iterations across 10–300 orders (`139,725` cents conserved on the default 25-order ledger, `0` FK violations).

3. **LATS Policy & Reflection Calibration Tuner (`use_cases/search_policy_tuner.py`)**
   - Wraps `HeuristicOfflineAdapter` in `CalibratedNoiseAdapter` (using SHA-256 deterministic perturbations invariant to `PYTHONHASHSEED`) to simulate noisy, shortcut-optimistic LM value scoring across both operational environments.
   - Evaluates five `LATSConfig` profiles spanning `lm_weight`, `branching_factor`, and `enable_reflection`, inspecting root `compute_uct` exploration bonuses and selecting the lowest-evaluation verified policy: progressive reflection-conditioned widening (`branching_factor=1`, `enable_reflection=True`) solves 2/2 environments in 8 total iterations and 24 evaluations (saving 2 evaluations vs. `branching_factor=2` and 4 evaluations vs. `branching_factor=3`) compared to 0/2 solved (16 iterations) for both non-reflective baselines.

---

## Benchmarks

Run the deterministic offline benchmark suite using real `time.perf_counter()` latency measurements and separate `tracemalloc` peak memory tracking outside the timed loops:

```bash
python -m benchmarks.bench_use_cases --runs 20 --seed 42
python -m benchmarks.bench_use_cases --runs 20 --seed 42 --json
```

Representative local measurements on Python 3.13.9 (compatible with Python >= 3.10; `--runs 20 --seed 42`; wall-clock timings vary by hardware while `quality_metrics` are deterministic):

| Use case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/sec | Peak memory (KB) | Matched breakdown & deterministic quality outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `incident_remediation_planner` | 0.70 | 0.69 | 0.81 | 1,423.36 | 37.43 | ReAct 0.02 ms (FAIL), no-reflect MCTS 0.30 ms (FAIL, 12 iters), LATS 0.57 ms (VERIFIED PASS, 5 iters, 3 reflections) |
| `sql_migration_verifier` | 7.51 | 7.16 | 9.39 | 133.24 | 42.20 | ReAct 0.28 ms (FAIL), no-reflect MCTS 7.84 ms (PASS, 10 iters / 15 evals), LATS 6.61 ms (VERIFIED PASS, 3 iters / 11 evals, 5/5 SQLite checks, 0 FK violations); scales 10→300 rows (5.99→13.03 ms, 29.1→222.7 KB) |
| `search_policy_tuner` | 30.49 | 29.37 | 34.88 | 32.80 | 161.43 | Baseline profile 3.48 ms (0/2 solved, 16 iters) vs. recommended `progressive_widen_with_reflect` 6.83 ms (2/2 solved, 8 iters, 24 evals; −2 vs. `n=2`, −4 vs. `n=3` at 7.60 ms) |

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
| `use_cases/__init__.py` | Public exports for all three practical LATS use cases and `run_all_use_cases`. |
| `use_cases/__main__.py` | CLI runner for practical use cases (`--case`, `--json`). |
| `use_cases/incident_remediation_planner.py` | `IncidentRemediationEnv` and ReAct vs. no-reflection MCTS vs. LATS remediation planner. |
| `use_cases/sql_migration_verifier.py` | Live in-memory `sqlite3` migration sandbox (`SQLMigrationEnv`) with FK and revenue-conservation verification. |
| `use_cases/search_policy_tuner.py` | `CalibratedNoiseAdapter` and five-profile LATS hyperparameter and reflection tuner. |
| `benchmarks/__init__.py` | Public export for the offline use-case benchmark runner. |
| `benchmarks/bench_use_cases.py` | Measures latency percentiles, peak memory, matched baseline breakdowns, and live SQLite scaling curves. |
| `tests/__init__.py` | Unit test package marker. |
| `tests/test_lats.py` | `unittest` suite covering UCT exploration-exploitation balance, dead-end backtracking with sibling and parent failure reflections, unsolvable budget termination, snapshot isolation, mocked HTTP adapters, and CLI execution. |
| `tests/test_use_cases.py` | Unit, replay, live-SQLite trap, noise-determinism, CLI, and benchmark tests for all practical use cases. |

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
