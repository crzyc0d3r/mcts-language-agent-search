"""Practical operational use cases built on ``lats_search``."""

from __future__ import annotations

from typing import Any

from .incident_remediation_planner import (
    IncidentRemediationEnv,
    IncidentSnapshot,
    run_incident_remediation,
)
from .search_policy_tuner import (
    CalibratedNoiseAdapter,
    PolicyProfile,
    default_policy_profiles,
    evaluate_policy_profile,
    run_search_policy_tuner,
)
from .sql_migration_verifier import (
    SQLMigrationEnv,
    SQLMigrationSnapshot,
    generate_seed_orders,
    run_sql_migration_planner,
)


def run_all_use_cases() -> dict[str, list[dict[str, Any]]]:
    """Execute all three practical LATS use cases deterministically offline."""
    return {
        "use_cases": [
            run_incident_remediation(),
            run_sql_migration_planner(),
            run_search_policy_tuner(),
        ]
    }


__all__ = [
    "CalibratedNoiseAdapter",
    "IncidentRemediationEnv",
    "IncidentSnapshot",
    "PolicyProfile",
    "SQLMigrationEnv",
    "SQLMigrationSnapshot",
    "default_policy_profiles",
    "evaluate_policy_profile",
    "generate_seed_orders",
    "run_all_use_cases",
    "run_incident_remediation",
    "run_search_policy_tuner",
    "run_sql_migration_planner",
]
