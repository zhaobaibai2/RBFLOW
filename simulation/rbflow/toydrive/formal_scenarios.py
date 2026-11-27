"""Loader for the frozen external MetaDrive scenario cohort."""
from __future__ import annotations

from pathlib import Path

from scripts.validate_external_scenario_manifest import load_and_validate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "external_formal_scenario_manifest.json"


def _rows(manifest: dict, role: str) -> list[dict]:
    role = str(role).upper().replace("-", "_")
    raw = manifest["training"]["scenarios"] if role == "TRAIN" else manifest["evaluation"][role]
    result = []
    for item in raw:
        row = dict(item)
        row["family"] = row["kind"]
        row["formal_role"] = role
        result.append(row)
    return result


def role_rows(role: str, manifest_path: str | Path = DEFAULT_MANIFEST) -> list[dict]:
    validated = load_and_validate(manifest_path)
    return _rows(validated["manifest"], role)


def role_rows_from_manifest(manifest: dict, role: str) -> list[dict]:
    return _rows(manifest, role)


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict:
    return load_and_validate(path)["manifest"]
