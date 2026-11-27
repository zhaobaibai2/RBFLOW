"""Configure the JAX GPU allocator before importing JAX.

Use ``XLA_CLIENT_MEM_FRACTION`` when the installed jaxlib parser supports it;
otherwise use the legacy ``XLA_PYTHON_CLIENT_MEM_FRACTION``. New jaxlib
versions reject both variables being present at once. This module does not
import JAX or initialize a backend.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import math
import os
from pathlib import Path


MEMORY_FRACTION_ENV = "XLA_CLIENT_MEM_FRACTION"
LEGACY_MEMORY_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"


def _installed_versions() -> tuple[str | None, str | None]:
    result = []
    for package in ("jax", "jaxlib"):
        try:
            result.append(version(package))
        except PackageNotFoundError:
            result.append(None)
    return result[0], result[1]


def _supports_modern_fraction() -> bool:
    """Inspect jaxlib's option parser without importing JAX."""
    try:
        spec = find_spec("jaxlib.xla_client")
        if spec is None or spec.origin is None:
            return False
        source = Path(spec.origin).read_text(encoding="utf-8", errors="replace")
        return MEMORY_FRACTION_ENV in source
    except (ImportError, OSError, ValueError):
        # Current JAX still accepts the legacy spelling; prefer it if this
        # installation cannot be inspected safely.
        return False


def configure_jax_memory(
    fraction: float | str | None = None, *, preallocate: bool | None = None
) -> dict[str, str | None]:
    """Set compatible JAX allocator variables and return an auditable report.

    Explicit run configuration wins. Exactly one fraction variable is set:
    the modern spelling when supported by the installed jaxlib parser, or the
    legacy spelling otherwise.
    """

    modern_supported = _supports_modern_fraction()
    selected_env = MEMORY_FRACTION_ENV if modern_supported else LEGACY_MEMORY_FRACTION_ENV
    fallback_env = LEGACY_MEMORY_FRACTION_ENV if modern_supported else MEMORY_FRACTION_ENV
    if fraction is None:
        configured = os.environ.get(selected_env)
        source = selected_env
        if configured is None:
            configured = os.environ.get(fallback_env)
            source = fallback_env
        if configured is None:
            configured = "0.80"
            source = "default"
    else:
        configured = str(fraction)
        source = "argument"

    try:
        value = float(configured)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid JAX GPU memory fraction: {configured!r}") from exc
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("JAX GPU memory fraction must be finite and in (0, 1]")

    normalized = str(value)
    os.environ.pop(fallback_env, None)
    os.environ[selected_env] = normalized
    if preallocate is None:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "true")
    else:
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = (
            "true" if preallocate else "false"
        )
    jax_version, jaxlib_version = _installed_versions()
    return {
        "memory_fraction": normalized,
        "memory_fraction_source": source,
        "memory_fraction_variable": selected_env,
        MEMORY_FRACTION_ENV: os.environ.get(MEMORY_FRACTION_ENV),
        LEGACY_MEMORY_FRACTION_ENV: os.environ.get(LEGACY_MEMORY_FRACTION_ENV),
        "jax_version": jax_version,
        "jaxlib_version": jaxlib_version,
        "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"],
    }
