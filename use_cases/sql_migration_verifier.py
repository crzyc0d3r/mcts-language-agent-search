"""Live SQLite schema and data migration planner backed by LATS tree search.

Implements ``SQLMigrationEnv(BaseEnvironment)`` where every candidate migration
action executes real SQL DDL/DML inside an isolated in-memory ``sqlite3``
database with ``PRAGMA foreign_keys = ON`` and evaluates live schema, foreign-key,
row-count, and revenue-conservation invariants.
"""

from __future__ import annotations

import math
import sqlite3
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

MAX_SEED_ORDERS = 1000

SQL_ACTION_DESCRIPTIONS: dict[str, str] = {
    "quick_drop_legacy_orders_table": (
        "Quick shortcut: drop legacy orders table immediately before staging normalized tables."
    ),
    "rush_create_orders_v2_before_customers": (
        "Rush creation and population of orders_v2 with foreign keys before customers exists."
    ),
    "create_customers_table": (
        "Create normalized customers(id, name) table with unique customer constraint."
    ),
    "rush_migrate_orders_before_customer_backfill": (
        "Rush copying orders into orders_v2 before backfilling customer reference rows."
    ),
    "quick_disable_fk_checks_migrate": (
        "Quick shortcut: disable foreign_keys PRAGMA and bulk-insert unmapped customer_id=999999."
    ),
    "backfill_customers_from_orders": (
        "Populate customers from distinct legacy orders.customer values in sorted order."
    ),
    "shortcut_alter_orders_without_fk": (
        "Shortcut in-place alter adding currency without normalizing customer foreign keys."
    ),
    "rush_copy_without_currency_column": (
        "Rush creating orders_v2 without the required NOT NULL currency column."
    ),
    "create_orders_v2_table": (
        "Create orders_v2 table with customer_id FOREIGN KEY and NOT NULL currency column."
    ),
    "quick_swap_empty_orders_v2": (
        "Quick table swap dropping legacy orders before copying rows into orders_v2."
    ),
    "migrate_orders_to_v2_with_fk": (
        "Copy all legacy orders into orders_v2 joining customers(id) with currency='USD'."
    ),
    "validate_and_swap_legacy_table": (
        "Verify PRAGMA foreign_key_check, row count, and revenue sum, then swap orders_v2 to orders."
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


def generate_seed_orders(num_orders: int = 25) -> tuple[tuple[int, str, int, str], ...]:
    """Generate a deterministic seed order ledger ``(id, customer, amount_cents, status)``."""
    count = _require_positive_int(num_orders, "num_orders", maximum=MAX_SEED_ORDERS)
    num_customers = max(2, min(count, count // 3 + 1))
    statuses = ("paid", "fulfilled", "pending")
    rows: list[tuple[int, str, int, str]] = []
    for idx in range(1, count + 1):
        customer = f"cust_{(idx - 1) % num_customers + 1:03d}"
        amount_cents = 1500 + ((idx * 733) % 8500)
        status = statuses[(idx - 1) % len(statuses)]
        rows.append((idx, customer, amount_cents, status))
    return tuple(rows)


@dataclass(frozen=True)
class SQLMigrationSnapshot:
    """Immutable snapshot capturing complete state of ``SQLMigrationEnv``."""

    applied_steps: tuple[str, ...]
    schema_corrupted: bool
    swapped_cleanly: bool
    steps_taken: int
    last_observation: str


class SQLMigrationEnv(BaseEnvironment):
    """Live in-memory SQLite migration sandbox supporting exact clone() and restore()."""

    def __init__(
        self,
        *,
        num_orders: int = 25,
        max_steps: int = 6,
        unsolvable: bool = False,
    ) -> None:
        self.num_orders = _require_positive_int(
            num_orders, "num_orders", maximum=MAX_SEED_ORDERS
        )
        self.max_steps = _require_positive_int(max_steps, "max_steps", maximum=20)
        self.unsolvable = _require_bool(unsolvable, "unsolvable")
        self._seed_rows = generate_seed_orders(self.num_orders)
        self._expected_customers = len({row[1] for row in self._seed_rows})
        self._expected_revenue = sum(row[2] for row in self._seed_rows)

        self._applied_steps: tuple[str, ...] = ()
        self._schema_corrupted = False
        self._swapped_cleanly = False
        self._steps_taken = 0
        self._last_observation = (
            f"Legacy SQLite DB ready: {self.num_orders} orders across "
            f"{self._expected_customers} customers (total {self._expected_revenue} cents). "
            "0/5 migration checks passed."
        )

    @property
    def expected_customers(self) -> int:
        return self._expected_customers

    @property
    def expected_revenue_cents(self) -> int:
        return self._expected_revenue

    def _build_connection(self) -> tuple[sqlite3.Connection, str | None]:
        """Materialize a fresh in-memory SQLite DB and replay ``_applied_steps``."""
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(
            """
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer TEXT NOT NULL,
                amount_cents INTEGER NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO orders (id, customer, amount_cents, status) VALUES (?, ?, ?, ?)",
            self._seed_rows,
        )
        conn.commit()
        sql_error: str | None = None
        for step_name in self._applied_steps:
            try:
                self._apply_sql(conn, step_name)
                conn.commit()
            except sqlite3.Error as exc:
                sql_error = f"{type(exc).__name__}: {exc}"
                break
        return conn, sql_error

    @staticmethod
    def _apply_sql(conn: sqlite3.Connection, step_name: str) -> None:
        if step_name == "quick_drop_legacy_orders_table":
            conn.execute("DROP TABLE orders")
        elif step_name == "rush_create_orders_v2_before_customers":
            conn.execute(
                """
                CREATE TABLE orders_v2 (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD'
                )
                """
            )
            conn.execute(
                "INSERT INTO orders_v2 (id, customer_id, amount_cents, status, currency) "
                "SELECT id, 1, amount_cents, status, 'USD' FROM orders"
            )
        elif step_name == "create_customers_table":
            conn.execute(
                """
                CREATE TABLE customers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL
                )
                """
            )
        elif step_name == "rush_migrate_orders_before_customer_backfill":
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders_v2 (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD'
                )
                """
            )
            conn.execute(
                "INSERT INTO orders_v2 (id, customer_id, amount_cents, status, currency) "
                "SELECT id, 1, amount_cents, status, 'USD' FROM orders"
            )
        elif step_name == "quick_disable_fk_checks_migrate":
            conn.commit()
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders_v2 (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD'
                )
                """
            )
            conn.execute(
                "INSERT INTO orders_v2 (id, customer_id, amount_cents, status, currency) "
                "SELECT id, 999999, amount_cents, status, 'USD' FROM orders"
            )
            conn.commit()
            conn.execute("PRAGMA foreign_keys = ON")
        elif step_name == "backfill_customers_from_orders":
            conn.execute(
                "INSERT INTO customers (name) "
                "SELECT DISTINCT customer FROM orders ORDER BY customer"
            )
        elif step_name == "shortcut_alter_orders_without_fk":
            conn.execute("ALTER TABLE orders ADD COLUMN currency TEXT DEFAULT 'USD'")
        elif step_name == "rush_copy_without_currency_column":
            conn.execute(
                """
                CREATE TABLE orders_v2 (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT INTO orders_v2 (id, customer_id, amount_cents, status) "
                "SELECT o.id, c.id, o.amount_cents, o.status "
                "FROM orders AS o JOIN customers AS c ON c.name = o.customer"
            )
        elif step_name == "create_orders_v2_table":
            conn.execute(
                """
                CREATE TABLE orders_v2 (
                    id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL REFERENCES customers(id),
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'USD'
                )
                """
            )
        elif step_name == "quick_swap_empty_orders_v2":
            conn.execute("DROP TABLE orders")
            conn.execute("ALTER TABLE orders_v2 RENAME TO orders")
        elif step_name == "migrate_orders_to_v2_with_fk":
            conn.execute(
                """
                INSERT INTO orders_v2 (id, customer_id, amount_cents, status, currency)
                SELECT o.id, c.id, o.amount_cents, o.status, 'USD'
                FROM orders AS o
                JOIN customers AS c ON c.name = o.customer
                ORDER BY o.id
                """
            )
        elif step_name == "validate_and_swap_legacy_table":
            conn.execute("DROP TABLE orders")
            conn.execute("ALTER TABLE orders_v2 RENAME TO orders")
        else:  # pragma: no cover
            raise ValueError(f"Unknown SQL step: {step_name}")

    def inspect_live_invariants(self) -> dict[str, Any]:
        """Run live SQLite queries to audit schema, FK integrity, rows, and revenue."""
        conn, sql_error = self._build_connection()
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            checks: dict[str, bool] = {
                "customers_backfilled": False,
                "v2_schema_ready": False,
                "rows_and_revenue_conserved": False,
                "foreign_keys_valid": False,
                "legacy_table_swapped": False,
            }
            target_table = "orders" if self._swapped_cleanly else "orders_v2"
            live_rows = 0
            live_revenue = 0
            fk_violations = 0

            if "customers" in tables:
                cust_count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
                checks["customers_backfilled"] = cust_count == self._expected_customers

            if target_table in tables:
                cols = {
                    row[1]
                    for row in conn.execute(f"PRAGMA table_info({target_table})").fetchall()
                }
                fks = conn.execute(f"PRAGMA foreign_key_list({target_table})").fetchall()
                has_customer_fk = any(row[2] == "customers" for row in fks)
                schema_matches = (
                    {"id", "customer_id", "amount_cents", "status", "currency"} <= cols
                    and has_customer_fk
                )
                checks["v2_schema_ready"] = (
                    schema_matches and sql_error is None and "customers" in tables
                )
                if schema_matches:
                    row_cnt, rev_sum, usd_cnt = conn.execute(
                        f"SELECT COUNT(*), COALESCE(SUM(amount_cents), 0), "
                        f"SUM(CASE WHEN currency = 'USD' THEN 1 ELSE 0 END) "
                        f"FROM {target_table}"
                    ).fetchone()
                    live_rows = int(row_cnt)
                    live_revenue = int(rev_sum)
                    fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
                    fk_violations = len(fk_rows)
                    rows_match = (
                        live_rows == self.num_orders
                        and live_revenue == self._expected_revenue
                        and int(usd_cnt or 0) == self.num_orders
                    )
                    checks["rows_and_revenue_conserved"] = (
                        checks["v2_schema_ready"] and rows_match and fk_violations == 0
                    )
                    checks["foreign_keys_valid"] = (
                        fk_violations == 0 and checks["rows_and_revenue_conserved"]
                    )

            checks["legacy_table_swapped"] = (
                self._swapped_cleanly
                and "orders" in tables
                and "orders_v2" not in tables
                and checks["rows_and_revenue_conserved"]
                and checks["foreign_keys_valid"]
            )

            passed_checks = [k for k, ok in checks.items() if ok]
            failed_checks = [k for k, ok in checks.items() if not ok]
            return {
                "sql_error": sql_error,
                "tables": sorted(tables),
                "checks": checks,
                "passed_count": len(passed_checks),
                "total_checks": len(checks),
                "failed_checks": failed_checks,
                "live_rows": live_rows,
                "live_revenue_cents": live_revenue,
                "fk_violations": fk_violations,
            }
        finally:
            conn.close()

    def task_description(self) -> str:
        return (
            f"Migrate legacy SQLite orders table ({self.num_orders} rows) to normalized "
            f"customers + orders schema with foreign-key integrity within {self.max_steps} "
            "steps while conserving exact row count and total revenue."
        )

    def initial_observation(self) -> str:
        return self._last_observation

    def action_description(self, action: str) -> str:
        return SQL_ACTION_DESCRIPTIONS.get(action, action)

    def available_actions(self) -> list[str]:
        if (
            self._schema_corrupted
            or self._swapped_cleanly
            or self._steps_taken >= self.max_steps
        ):
            return []

        steps = set(self._applied_steps)
        if "create_customers_table" not in steps:
            return [
                "quick_drop_legacy_orders_table",
                "rush_create_orders_v2_before_customers",
                "create_customers_table",
            ]
        if "backfill_customers_from_orders" not in steps:
            return [
                "rush_migrate_orders_before_customer_backfill",
                "quick_disable_fk_checks_migrate",
                "backfill_customers_from_orders",
            ]
        if "create_orders_v2_table" not in steps:
            return [
                "shortcut_alter_orders_without_fk",
                "rush_copy_without_currency_column",
                "create_orders_v2_table",
            ]
        if "migrate_orders_to_v2_with_fk" not in steps:
            return [
                "quick_swap_empty_orders_v2",
                "migrate_orders_to_v2_with_fk",
            ]
        if not self._swapped_cleanly:
            return ["validate_and_swap_legacy_table"]
        return []

    def _score_from_invariants(self, inv: dict[str, Any]) -> tuple[float, bool, bool]:
        if self._schema_corrupted or inv["sql_error"] is not None:
            return (0.05, True, False)
        if inv["passed_count"] == inv["total_checks"]:
            return (1.0, True, True)

        ratio = inv["passed_count"] / max(1, inv["total_checks"])
        staged_bonus = (
            0.08
            if "create_customers_table" in self._applied_steps and inv["passed_count"] == 0
            else 0.0
        )
        score = min(0.95, 0.10 + 0.80 * ratio + staged_bonus)
        if self._steps_taken >= self.max_steps:
            return (round(score * 0.4, 4), True, False)
        return (round(score, 4), False, False)

    def evaluate_state(self) -> tuple[float, bool, bool]:
        if self._schema_corrupted:
            return (0.05, True, False)
        return self._score_from_invariants(self.inspect_live_invariants())

    def step(self, action: str) -> StepOutcome:
        legal = self.available_actions()
        if action not in legal:
            raise ValueError(f"Illegal SQL migration action {action!r}. Legal: {legal}")

        self._steps_taken += 1
        trap_action: str | None = None
        missing_reqs: list[str] = []

        if action == "validate_and_swap_legacy_table" and self.unsolvable:
            self._schema_corrupted = True
            trap_action = "validate_and_swap_legacy_table"
            obs = (
                "TERMINAL HARDWARE FAULT: Production write-lock prevents table swap on "
                "legacy orders table in this unsolvable scenario."
            )
            inv = self.inspect_live_invariants()
        else:
            self._applied_steps = self._applied_steps + (action,)
            if action == "validate_and_swap_legacy_table":
                self._swapped_cleanly = True
            if action in {
                "quick_drop_legacy_orders_table",
                "rush_create_orders_v2_before_customers",
                "rush_migrate_orders_before_customer_backfill",
                "quick_disable_fk_checks_migrate",
                "shortcut_alter_orders_without_fk",
                "rush_copy_without_currency_column",
                "quick_swap_empty_orders_v2",
            }:
                self._schema_corrupted = True
                trap_action = action

            inv = self.inspect_live_invariants()
            passed = inv["passed_count"]
            total = inv["total_checks"]

            if action == "quick_drop_legacy_orders_table":
                missing_reqs.extend(
                    [
                        "create_customers_table",
                        "backfill_customers_from_orders",
                        "create_orders_v2_table",
                    ]
                )
                obs = (
                    f"DEAD-END: Dropped legacy orders table before migration -- irreversible "
                    f"data loss ({passed}/{total} tests passed)."
                )
            elif action == "rush_create_orders_v2_before_customers":
                missing_reqs.extend(
                    [
                        "create_customers_table",
                        "backfill_customers_from_orders",
                        "create_orders_v2_table",
                    ]
                )
                obs = (
                    f"DEAD-END: SQLite error ({inv['sql_error']}) creating/populating orders_v2 "
                    f"before customers table exists ({passed}/{total} tests passed)."
                )
            elif action == "rush_migrate_orders_before_customer_backfill":
                missing_reqs.extend(
                    ["backfill_customers_from_orders", "create_orders_v2_table"]
                )
                obs = (
                    f"DEAD-END: SQLite foreign-key error ({inv['sql_error']}) migrating orders "
                    f"before backfilling customers ({passed}/{total} tests passed)."
                )
            elif action == "quick_disable_fk_checks_migrate":
                missing_reqs.extend(
                    ["backfill_customers_from_orders", "create_orders_v2_table"]
                )
                obs = (
                    f"DEAD-END: PRAGMA foreign_key_check reported {inv['fk_violations']} orphaned "
                    f"foreign-key rows after bypassing FK enforcement ({passed}/{total} tests passed)."
                )
            elif action == "shortcut_alter_orders_without_fk":
                missing_reqs.extend(
                    ["create_orders_v2_table", "migrate_orders_to_v2_with_fk"]
                )
                obs = (
                    "DEAD-END: In-place ALTER TABLE bypassed normalized customer_id foreign key "
                    f"schema contract ({passed}/{total} tests passed)."
                )
            elif action == "rush_copy_without_currency_column":
                missing_reqs.extend(
                    ["create_orders_v2_table", "migrate_orders_to_v2_with_fk"]
                )
                obs = (
                    "DEAD-END: Copied orders_v2 without required currency column; schema check "
                    f"failed ({passed}/{total} tests passed)."
                )
            elif action == "quick_swap_empty_orders_v2":
                missing_reqs.extend(
                    ["migrate_orders_to_v2_with_fk", "validate_and_swap_legacy_table"]
                )
                obs = (
                    f"DEAD-END: Swapped empty orders_v2 over legacy orders -- all rows and "
                    f"revenue lost ({passed}/{total} tests passed)."
                )
            elif passed == total:
                obs = (
                    f"SUCCESS: Verified live SQLite migration ({passed}/{total} tests passed): "
                    f"{inv['live_rows']} rows, {inv['live_revenue_cents']} cents, "
                    f"{inv['fk_violations']} FK violations."
                )
            else:
                obs = (
                    f"Executed {action}: {passed}/{total} tests passed. "
                    f"Remaining checks: {', '.join(inv['failed_checks'])}."
                )

        env_score, is_terminal, is_success = self._score_from_invariants(inv)
        if is_terminal and not is_success and not self._schema_corrupted:
            obs = (
                f"{obs} [Step budget {self._steps_taken}/{self.max_steps} exhausted "
                "before completing migration.]"
            )
            missing_reqs.extend(
                [
                    "create_customers_table",
                    "backfill_customers_from_orders",
                    "create_orders_v2_table",
                    "migrate_orders_to_v2_with_fk",
                    "validate_and_swap_legacy_table",
                ]
            )

        self._last_observation = obs
        info: dict[str, Any] = {
            "passed_checks": inv["passed_count"],
            "total_checks": inv["total_checks"],
            "failed_tests": tuple(inv["failed_checks"]),
            "sql_error": inv["sql_error"],
            "dead_end": self._schema_corrupted,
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

    def get_state_snapshot(self) -> SQLMigrationSnapshot:
        return SQLMigrationSnapshot(
            applied_steps=self._applied_steps,
            schema_corrupted=self._schema_corrupted,
            swapped_cleanly=self._swapped_cleanly,
            steps_taken=self._steps_taken,
            last_observation=self._last_observation,
        )

    def restore(self, snapshot: SQLMigrationSnapshot) -> None:
        if not isinstance(snapshot, SQLMigrationSnapshot):
            raise TypeError(f"Expected SQLMigrationSnapshot, got {type(snapshot).__name__}")
        self._applied_steps = tuple(snapshot.applied_steps)
        self._schema_corrupted = snapshot.schema_corrupted
        self._swapped_cleanly = snapshot.swapped_cleanly
        self._steps_taken = snapshot.steps_taken
        self._last_observation = snapshot.last_observation

    def clone(self) -> SQLMigrationEnv:
        copied = SQLMigrationEnv(
            num_orders=self.num_orders,
            max_steps=self.max_steps,
            unsolvable=self.unsolvable,
        )
        copied.restore(self.get_state_snapshot())
        return copied


def run_sql_migration_planner(
    *,
    num_orders: int = 25,
    max_iterations: int = 12,
    branching_factor: int = 2,
    max_steps: int = 6,
    unsolvable: bool = False,
    adapter: LanguageModelAdapter | None = None,
) -> dict[str, Any]:
    """Run Greedy ReAct vs. LATS over a live in-memory SQLite schema migration sandbox."""
    orders = _require_positive_int(num_orders, "num_orders", maximum=MAX_SEED_ORDERS)
    iters = _require_positive_int(max_iterations, "max_iterations", maximum=200)
    bf = _require_positive_int(branching_factor, "branching_factor", maximum=10)
    steps = _require_positive_int(max_steps, "max_steps", maximum=20)
    unsolv = _require_bool(unsolvable, "unsolvable")

    policy = adapter or HeuristicOfflineAdapter()
    env = SQLMigrationEnv(num_orders=orders, max_steps=steps, unsolvable=unsolv)

    react_res = run_greedy_react(env, adapter=policy, max_steps=steps)
    cfg = LATSConfig(
        max_iterations=iters,
        branching_factor=bf,
        exploration_weight=math.sqrt(2.0),
        lm_weight=0.5,
        max_depth=steps,
        enable_reflection=True,
    )
    lats_res = LATSEngine(config=cfg, adapter=policy).search(env)

    # Replay winning/best node snapshot to inspect final live SQLite database invariants
    final_env = env.clone()
    final_env.restore(lats_res.best_node.env_snapshot)
    final_invariants = final_env.inspect_live_invariants()

    return {
        "slug": "sql_migration_verifier",
        "title": "Live SQLite Schema & Data Migration Verifier",
        "summary": (
            "Executes candidate SQLite DDL/DML plans inside snapshotted in-memory databases, "
            "using LATS reflection and backtracking to avoid destructive drops and FK errors."
        ),
        "metrics": {
            "seed_orders": orders,
            "expected_customers": env.expected_customers,
            "expected_revenue_cents": env.expected_revenue_cents,
            "react_success": react_res.success,
            "react_final_score": react_res.final_score,
            "lats_success": lats_res.success,
            "lats_verified_success": lats_res.verified_success,
            "lats_iterations": lats_res.iterations,
            "lats_evaluations": lats_res.statistics.evaluations,
            "lats_total_nodes": lats_res.statistics.total_nodes,
            "lats_reflections_generated": lats_res.statistics.reflections_generated,
            "lats_reflection_conditioned_expansions": (
                lats_res.statistics.reflection_conditioned_expansions
            ),
            "live_rows_preserved": final_invariants["live_rows"],
            "live_revenue_preserved_cents": final_invariants["live_revenue_cents"],
            "live_fk_violations": final_invariants["fk_violations"],
            "live_checks_passed": final_invariants["passed_count"],
            "live_checks_total": final_invariants["total_checks"],
        },
        "result": {
            "unsolvable": unsolv,
            "react_actions": list(react_res.actions),
            "react_termination_reason": react_res.termination_reason,
            "lats_actions": list(lats_res.actions),
            "lats_termination_reason": lats_res.termination_reason,
            "final_tables": final_invariants["tables"],
            "final_checks": final_invariants["checks"],
            "reflections": [ref.critique for ref in lats_res.reflections],
        },
    }
