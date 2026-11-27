"""Separate TTC/THW from pinned OTP and provide unified 4-surrogate scoring (TTC, THW, PF, RAC)."""
from __future__ import annotations

import ast
from functools import lru_cache
import numpy as np
from .evaluators import otp, agent, road_from_geometry, selected, score as base_score


@lru_cache(None)
def component_function():
    tree = selected("code_otp/utils/simple_agent.py", ("calc_agent_risk",))
    tree = ast.parse(ast.unparse(tree))
    function = tree.body[0]
    function.name = "calc_agent_components"
    for node in ast.walk(function):
        if isinstance(node, ast.Return):
            if isinstance(node.value, ast.Constant):
                node.value = ast.Tuple(elts=[ast.Constant(node.value.value)] * 2, ctx=ast.Load())
            else:
                node.value = ast.Tuple(
                    elts=[ast.Name("risk_ttc", ast.Load()), ast.Name("risk_thw", ast.Load())],
                    ctx=ast.Load(),
                )
    namespace = dict(otp())
    exec(compile(ast.fix_missing_locations(tree), "pinned-OTP-component-return", "exec"), namespace)
    return namespace["calc_agent_components"]


def frame_components(frame: dict, geometry: dict, expected_mixture: float | None = None) -> tuple[float, float]:
    road = road_from_geometry(geometry)
    ego = agent(frame["ego"], road)
    values = [component_function()(ego, agent(body, road)) for body in frame["obstacles"]]
    if expected_mixture is not None:
        reconstructed = max((round(0.5 * t + 0.5 * h, 3) for t, h in values), default=0.0)
        if abs(reconstructed - expected_mixture) > 1e-12:
            raise ValueError("TTC/THW split does not reconstruct sealed OTP mixture")
    return max((t for t, _ in values), default=0.0), max((h for _, h in values), default=0.0)


def score_all_surrogates(frame: dict, geometry: dict) -> dict[str, float]:
    """Compute TTC, THW, PF, RAC (both obstacle-only and union-with-boundary) on a physical frame."""
    base = base_score(frame, geometry)
    ttc_raw, thw_raw = frame_components(frame, geometry, expected_mixture=base["ttc"])
    b_score = float(base["boundary"])
    return {
        "TTC": float(max(ttc_raw, b_score)),
        "THW": float(max(thw_raw, b_score)),
        "PF": float(base["pf"]),
        "RAC": float(base["rac_boundary"]),
        "TTC_obs": float(ttc_raw),
        "THW_obs": float(thw_raw),
        "RAC_obs": float(base["rac"]),
        "boundary": b_score,
        "clearance_m": float(base["clearance_m"]),
    }


def numerical_check() -> dict:
    rng = np.random.default_rng(101008)
    Agent = otp()["Agent"]
    largest = 0.0
    for i in range(2000):
        a = Agent(
            x=float(rng.uniform(-20, 20)),
            y=float(rng.uniform(-6, 6)),
            h=float(rng.uniform(-np.pi, np.pi)),
            v=float(rng.uniform(0, 30)),
        )
        b = Agent(
            x=float(rng.uniform(-20, 20)),
            y=float(rng.uniform(-6, 6)),
            h=float(rng.uniform(-np.pi, np.pi)),
            v=0.0 if i % 7 == 0 else float(rng.uniform(0, 30)),
        )
        t, h = component_function()(a, b)
        diff = abs(round(0.5 * t + 0.5 * h, 3) - otp()["calc_agent_risk"](a, b))
        largest = max(largest, diff)
    assert largest == 0.0
    return {"status": "PASS", "pairs": 2000, "maximum_mixture_error": largest}
