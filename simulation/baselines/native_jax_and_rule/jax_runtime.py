"""JAX runtime policy for the external baseline learners.

This module is intentionally imported only by the learner process.  The
MetaDrive collector imports no JAX module and runs in spawned CPU workers.
The XLA memory settings must be present before importing :mod:`jax`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from .jax_config import configure_jax_memory

JAX_MEMORY_CONFIG = configure_jax_memory()
REQUESTED_MEMORY_FRACTION = float(JAX_MEMORY_CONFIG["memory_fraction"])

import jax  # noqa: E402  (environment must be configured first)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402


def require_gpu() -> dict[str, Any]:
    """Require a CUDA JAX backend and return an auditable device report."""

    backend = jax.default_backend()
    devices = list(jax.devices())
    gpu_devices = [device for device in devices if getattr(device, "platform", "") == "gpu"]
    if backend != "gpu" or not gpu_devices:
        raise RuntimeError(
            "JAX GPU is required for formal baseline learning; "
            f"backend={backend!r}, devices={[str(d) for d in devices]!r}"
        )
    return {
        "backend": backend,
        "devices": [str(device) for device in devices],
        "gpu_devices": [str(device) for device in gpu_devices],
        "jax_version": getattr(jax, "__version__", "unknown"),
        "requested_gpu_memory_fraction": REQUESTED_MEMORY_FRACTION,
        "gpu_memory_fraction_source": JAX_MEMORY_CONFIG["memory_fraction_source"],
        "xla_client_mem_fraction": os.environ.get("XLA_CLIENT_MEM_FRACTION"),
        "legacy_xla_memory_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "xla_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "executable": sys.executable,
    }


def _number(value: Any) -> int | float | None:
    if value is None:
        return None
    try:
        value = np.asarray(value).item()
    except Exception:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return float(value)
    return None


def allocator_stats() -> dict[str, Any]:
    """Read JAX allocator counters and the host driver's current GPU usage.

    JAX exposes different subsets of these counters across CUDA plugin
    versions.  Missing counters remain ``None`` so an absent value is visible
    in the artifact rather than being confused with zero usage.
    """

    report: dict[str, Any] = {
        "requested_gpu_memory_fraction": REQUESTED_MEMORY_FRACTION,
        "xla_client_mem_fraction": os.environ.get("XLA_CLIENT_MEM_FRACTION"),
        "legacy_xla_memory_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "bytes_in_use": None,
        "peak_bytes_in_use": None,
        "bytes_limit": None,
        "pool_bytes": None,
        "bytes_reserved": None,
        "nvidia_smi_memory_used_mib": None,
        "nvidia_smi_memory_total_mib": None,
        "nvidia_smi_utilization_percent": None,
    }
    try:
        stats = jax.devices()[0].memory_stats() or {}
    except Exception:
        stats = {}
    for key in (
        "bytes_in_use",
        "peak_bytes_in_use",
        "bytes_limit",
        "pool_bytes",
        "bytes_reserved",
    ):
        report[key] = _number(stats.get(key))

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        values = [part.strip() for part in completed.stdout.splitlines()[0].split(",")]
        if len(values) >= 3:
            report["nvidia_smi_memory_used_mib"] = float(values[0])
            report["nvidia_smi_memory_total_mib"] = float(values[1])
            report["nvidia_smi_utilization_percent"] = float(values[2])
    except Exception:
        pass
    return report


def runtime_snapshot() -> dict[str, Any]:
    """Return the strict backend and allocator snapshot used in manifests."""

    return {"jax": require_gpu(), "allocator": allocator_stats()}


def write_runtime_snapshot(path: str | Path) -> dict[str, Any]:
    snapshot = runtime_snapshot()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return snapshot
