"""Validation and selection helpers for the frozen baseline protocol.

The formal comparison must be able to prove that training and evaluation used
the same concrete scenario objects.  This module is intentionally NumPy/JSON
only; it is safe to import before JAX and from the audit utilities.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


FORMAL_SCHEMAS = {
    "rbflow-formal-scenario-manifest-v1",
    "rbflow-metadrive-formal-manifest-v2",
    "rbflow-native-lidar-development-manifest-v1",
}
NATIVE_LIDAR_SCHEMA = "rbflow-native-lidar-development-manifest-v1"
BASE_FORMAL_MANIFEST_ID = "342c6c22f31d11b6dfe97a05c78db397f705055228102bc9206d4a89d32d5cf9"
FORMAL_ROLES = (
    "DEV",
    "TRAIN",
    "FOUNDATION",
    "CALIBRATION",
    "AUDIT",
    "RELEASE",
    "PROBE",
    "TEST_ID",
    "TEST_STRESS",
)
EVALUATION_ROLES = tuple(role for role in FORMAL_ROLES if role != "TRAIN")


def _reject_nonfinite_json(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant is not allowed: {value}")


def canonical_json(value: Any) -> bytes:
    """Return the byte representation used by every formal protocol hash."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def json_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_json,
    )


def scenario_rows_hash(rows: list[Mapping[str, Any]]) -> str:
    return json_hash([dict(row) for row in rows])


def scenario_ids_hash(rows: list[Mapping[str, Any]]) -> str:
    return json_hash([str(row["scenario_id"]) for row in rows])


def _validate_rows(rows: list[Mapping[str, Any]], label: str) -> None:
    if not rows:
        raise ValueError(f"Formal scenario role {label} is empty")
    required = {
        "scenario_id",
        "parent_scenario_id",
        "split",
        "kind",
        "seed",
        "map",
        "version",
        "spawn_geometry_version",
    }
    seen: set[str] = set()
    for row in rows:
        missing = sorted(required - set(row))
        if missing:
            raise ValueError(f"Scenario {label} is missing fields: {missing}")
        scenario_id = str(row["scenario_id"])
        if scenario_id in seen:
            raise ValueError(f"Duplicate scenario id in {label}: {scenario_id}")
        seen.add(scenario_id)
        if not isinstance(row["seed"], int):
            raise ValueError(f"Scenario seed is not an integer: {scenario_id}")
        for name, value in row.items():
            if isinstance(value, float) and not (-float("inf") < value < float("inf")):
                raise ValueError(f"Non-finite scenario value {name}: {scenario_id}")


def _role_rows(manifest: Mapping[str, Any], role: str) -> list[dict[str, Any]]:
    role = str(role).upper().replace("-", "_")
    if role == "TRAIN":
        rows = manifest["training"]["scenarios"]
    else:
        rows = manifest["evaluation"][role]
    result = []
    for row in rows:
        scene = dict(row)
        scene["formal_role"] = role
        result.append(scene)
    return result


def load_formal_manifest(path: str | Path) -> dict[str, Any]:
    """Read and strictly validate one frozen formal scenario manifest."""

    path = Path(path)
    manifest = read_json(path)
    if manifest.get("schema") not in FORMAL_SCHEMAS:
        raise ValueError(f"Unsupported formal scenario schema in {path}")
    if manifest.get("schema") == NATIVE_LIDAR_SCHEMA:
        amendment = manifest.get("protocol_amendment", {})
        observation = manifest.get("protocol", {}).get("observation", {})
        rays = observation.get("lidar_num_lasers")
        others = observation.get("lidar_num_others")
        if (amendment.get("base_manifest_id") != BASE_FORMAL_MANIFEST_ID or
                amendment.get("base_observation_dim") != 50 or
                amendment.get("purpose") != "native MetaDrive lidar development evaluation" or
                observation.get("version") != "metadrive-lidar-state-v1" or
                not isinstance(rays, int) or not isinstance(others, int) or
                observation.get("dim") != 19 + rays + 4 * others):
            raise ValueError("Invalid native lidar development protocol amendment")
    manifest_id = manifest.get("manifest_id")
    unsigned = dict(manifest)
    unsigned.pop("manifest_id", None)
    if not manifest_id or manifest_id != json_hash(unsigned):
        raise ValueError(f"Formal scenario manifest id/hash mismatch: {path}")
    if manifest.get("cohort_seed") != 1 or manifest.get("count_per_family") != 8:
        raise ValueError("Formal scenario cohort is not the locked seed=1/count=8 cohort")
    if manifest.get("formal_training_budget") != 1_000_000:
        raise ValueError("Formal training budget must be exactly 1,000,000 environment steps")
    if manifest.get("formal_seeds") != [0, 1, 2]:
        raise ValueError("Formal common seeds must be [0, 1, 2]")
    if sorted(manifest.get("evaluation", {})) != sorted(EVALUATION_ROLES):
        raise ValueError("Formal evaluation roles are incomplete or unexpected")

    all_rows = [dict(row) for row in manifest.get("all_scenarios", [])]
    training_rows = [dict(row) for row in manifest.get("training", {}).get("scenarios", [])]
    _validate_rows(all_rows, "ALL")
    _validate_rows(training_rows, "TRAIN")
    if len({row["scenario_id"] for row in all_rows}) != len(all_rows):
        raise ValueError("Formal all_scenarios contains duplicate ids")
    all_ids = {row["scenario_id"] for row in all_rows}
    if not {row["scenario_id"] for row in training_rows} <= all_ids:
        raise ValueError("Training scenarios are not a subset of all_scenarios")

    role_ids: dict[str, set[str]] = {}
    for role in EVALUATION_ROLES:
        rows = [dict(row) for row in manifest["evaluation"][role]]
        _validate_rows(rows, role)
        ids = {row["scenario_id"] for row in rows}
        if not ids <= all_ids:
            raise ValueError(f"{role} scenarios are not a subset of all_scenarios")
        if ids & {row["scenario_id"] for row in training_rows}:
            raise ValueError(f"Training/evaluation scenario overlap in {role}")
        role_ids[role] = ids
        recorded = manifest.get("scenario_hashes", {}).get(role, {})
        if recorded.get("rows_sha256") != scenario_rows_hash(rows):
            raise ValueError(f"Scenario row hash mismatch in {role}")
        if recorded.get("ids_sha256") != scenario_ids_hash(rows):
            raise ValueError(f"Scenario id hash mismatch in {role}")
    if set().union(*role_ids.values()) != all_ids - {row["scenario_id"] for row in training_rows}:
        raise ValueError("Formal role coverage does not match all_scenarios")
    training_recorded = manifest.get("scenario_hashes", {}).get("TRAIN", {})
    if training_recorded.get("rows_sha256") != scenario_rows_hash(training_rows):
        raise ValueError("Scenario row hash mismatch in TRAIN")
    if training_recorded.get("ids_sha256") != scenario_ids_hash(training_rows):
        raise ValueError("Scenario id hash mismatch in TRAIN")
    if role_ids["TEST_ID"] & role_ids["TEST_STRESS"]:
        raise ValueError("TEST_ID and TEST_STRESS must be disjoint")
    return manifest


def scenarios_for_training(path: str | Path) -> list[dict[str, Any]]:
    manifest = load_formal_manifest(path)
    # Keep the exact row bytes used to compute the TRAIN hash.  The evaluator
    # adds a derived ``formal_role`` field to make its output self-describing;
    # training does not need that derived field.
    return [dict(row) for row in manifest["training"]["scenarios"]]


def scenarios_for_evaluation(path: str | Path, role: str) -> list[dict[str, Any]]:
    manifest = load_formal_manifest(path)
    role = str(role).upper().replace("-", "_")
    if role not in EVALUATION_ROLES:
        raise ValueError(f"Unknown formal evaluation role: {role}")
    return _role_rows(manifest, role)


def protocol_record() -> dict[str, Any]:
    """The simulator contract that is copied into every formal run."""

    return {
        "simulator": "MetaDrive",
        "metadrive_version": "0.4.3",
        "metadrive_source_sha256": "b908149e422f2e7715207ca1eb81380342de5681",
        "observation": {
            "dim": 50,
            "version": "two-24d-frames-plus-validity-v51",
            "dtype": "float32",
        },
        "action": {
            "dim": 2,
            "order": ["steering", "longitudinal"],
            "bounds": [-1.0, 1.0],
            "dtype": "float32",
        },
        "decision": {
            "dt_seconds": 0.05,
            "physics_step_seconds": 0.01,
            "decision_repeat": 5,
            "risk_horizon_steps": 40,
            "episode_max_steps": 400,
        },
        "utility_reward": {
            "components": ["progress", "speed", "comfort", "success"],
            "safety_penalties_in_reward": False,
            "reward_version": "progress-speed-comfort-arrive-no-explicit-risk-v51",
        },
        "safety_cost": {
            "components": ["collision", "offroad", "low_ttc"],
            "union_definition": "collision OR offroad OR observed low_ttc",
            "unknown_ttc": "record separate cost_unknown_ttc flag; do not map to cost=1",
            "event_version": "post-action-collision-offroad-perceived-top3-ttc-v51",
            "ttc_threshold_seconds": 1.5,
        },
    }
