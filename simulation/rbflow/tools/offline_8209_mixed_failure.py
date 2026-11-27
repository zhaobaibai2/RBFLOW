"""Read-only failure localization for the sealed 8209/mixed frozen diagnostic.

This tool imports no simulator, learner or JAX module. It writes only to a new
output directory and never modifies its inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "runs/diagnostic_frozen_8209_mixed_20260929_v1"
AUDIT = ROOT / "runs/diagnostic_replay_v1_audit_v2_20260929_v1"
FORMAL = ROOT / "runs/replay_v1_full_20260929_v1/8209"
PLAN = ROOT / "configs/replay_v1_full_20260929.json"
NEAR_TOLERANCE = 1e-3  # maximum absolute difference across both action axes
ACTION_DIVERGENCE = 0.1  # maximum absolute difference across action axes
POSITION_DIVERGENCE_METERS = 1.0  # Euclidean separation at the same step


def read_json(path: Path):
    return json.loads(path.read_text())


def save_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(min=float(a.min()), p05=float(np.quantile(a, .05)),
                median=float(np.median(a)), p95=float(np.quantile(a, .95)),
                max=float(a.max()), std=float(a.std()), range=float(np.ptp(a)))


def near_duplicates(actions):
    parent = list(range(len(actions)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = 0
    for i in range(len(actions)):
        for j in range(i):
            if np.max(np.abs(actions[i] - actions[j])) <= NEAR_TOLERANCE:
                pairs += 1
                parent[root(i)] = root(j)
    groups = len({root(i) for i in range(len(actions))})
    return dict(pair_count=pairs, connected_groups=groups,
                rows_beyond_connected_groups=len(actions) - groups)


def priority(curve, readout):
    if readout == "terminal":
        return curve[..., -1]
    if readout == "time":
        return curve.mean(-1)
    if readout == "terminal_plus_time":
        return curve[..., -1] + curve.mean(-1)
    raise ValueError(f"Unknown risk readout: {readout}")


def weight_stats(weight, actions, terminal_prediction, u_priority, observed):
    index = int(np.argmax(weight))
    return dict(effective_candidates=float(1 / np.sum(weight**2)),
                highest_weight_index=index, highest_weight=float(weight[index]),
                highest_weight_action=actions[index].tolist(),
                predicted_terminal_risk=float(weight @ terminal_prediction),
                predicted_u_priority=float(weight @ u_priority),
                observed_terminal_risk=float(weight @ observed))


def analyze_parent(i, result, readout, price):
    npz = FROZEN / f"parent_{i:04d}.npz"
    meta = read_json(FROZEN / f"parent_{i:04d}.json")
    with np.load(npz, allow_pickle=False) as source:
        data = {key: source[key] for key in source.files}
    expected = dict(x=(312,), noise=(64, 2), actions=(64, 2), q=(64,),
                    mean=(64, 40), std=(64, 40), upper=(64, 40),
                    actual=(2, 64, 40), known=(2, 64, 40), exposure=(2, 64))
    shapes = {key: list(a.shape) for key, a in data.items()}
    assert set(data) == set(expected)
    assert all(data[key].shape == shape for key, shape in expected.items())
    finite = {key: bool(np.isfinite(a).all()) for key, a in data.items()}
    assert all(finite.values())
    assert data["actual"].dtype == np.bool_ and data["known"].dtype == np.bool_
    assert np.all((data["actions"] >= -1) & (data["actions"] <= 1))
    assert np.all((data["exposure"] >= 1) & (data["exposure"] <= 40))
    assert not np.any(data["actual"] & ~data["known"])

    actions = data["actions"].astype(np.float64)
    q = data["q"].astype(np.float64)
    mean = data["mean"].astype(np.float64)
    std = data["std"].astype(np.float64)
    upper = data["upper"].astype(np.float64)
    truth = data["actual"]
    known = data["known"]
    observed = truth[:, :, -1].mean(axis=0)
    exact_unique = len(np.unique(actions, axis=0))
    near = near_duplicates(actions)
    mean_priority = priority(mean, readout)
    u_priority = priority(upper, readout)
    weights = {name: np.asarray(bank[i], dtype=np.float64)
               for name, bank in result["targets"]["weights"].items()}
    scores = dict(q_only=q, mean_risk=q - price * mean_priority,
                  full_u=q - price * u_priority)
    for name, weight in weights.items():
        assert weight.shape == (64,) and np.isfinite(weight).all()
        assert np.all(weight >= 0) and np.isclose(weight.sum(), 1, atol=1e-12)
        eta = result["targets"]["temperatures"][name]
        assert eta is not None
        logits = (scores[name] - scores[name].max()) / eta
        reconstructed = np.exp(logits) / np.exp(logits).sum()
        assert np.allclose(weight, reconstructed, atol=1e-8), name
    weight_details = {name: weight_stats(weight, actions, mean[:, -1],
                                         u_priority, observed)
                      for name, weight in weights.items()}
    tv = {"q_only_vs_mean_risk": float(.5 * np.abs(weights["q_only"] - weights["mean_risk"]).sum()),
          "q_only_vs_full_u": float(.5 * np.abs(weights["q_only"] - weights["full_u"]).sum()),
          "mean_risk_vs_full_u": float(.5 * np.abs(weights["mean_risk"] - weights["full_u"]).sum())}
    event_step = []
    for rep in range(2):
        event_step.append([int(np.argmax(curve) + 1) if curve.any() else None
                           for curve in truth[rep]])
    complete = known[:, :, -1]
    return dict(parent=i, scene=meta["scene"], age=meta["age"],
                actor_hash=meta["actor_hash"], critic_hash=meta["critic_hash"],
                replay_max_abs_error=meta["replay_max_abs_error"],
                shapes=shapes, all_finite=finite,
                noise_axis=[describe(data["noise"][:, axis]) for axis in range(2)],
                action_axis={"steering": describe(actions[:, 0]),
                             "throttle_brake": describe(actions[:, 1])},
                exact_duplicate_rows=64 - exact_unique,
                near_duplicate_actions=near,
                boundary_threshold_abs_action=0.99,
                boundary_fraction_by_axis=[float(np.mean(np.abs(actions[:, axis]) >= .99))
                                           for axis in range(2)],
                brake_candidate_count=int(np.sum(actions[:, 1] < 0)),
                q=describe(q), mean_terminal_risk=describe(mean[:, -1]),
                mean_priority=describe(mean_priority),
                disagreement_terminal=describe(std[:, -1]),
                disagreement_priority=describe(priority(std, readout)),
                u_terminal=describe(upper[:, -1]), u_priority=describe(u_priority),
                weights=weight_details, weight_tv=tv,
                first_event_step_by_repeat=event_step,
                known_horizon_by_repeat=known.sum(axis=-1).tolist(),
                exposure_by_repeat=data["exposure"].tolist(),
                complete_at_horizon=int(np.sum(complete)),
                endpoint_same_within_parent=bool(np.all(truth[:, :, -1] == truth[0, 0, -1])),
                event_curve_same_within_parent=bool(np.all(truth == truth[0, 0])),
                known_curve_same_within_parent=bool(np.all(known == known[0, 0])),
                repeats_identical=bool(np.array_equal(truth[0], truth[1]) and
                                       np.array_equal(known[0], known[1]) and
                                       np.array_equal(data["exposure"][0], data["exposure"][1])),
                observed_event_fraction=float(np.mean(observed)),
                saved_first_action_execution_trace_available=False)


def evaluation_index(method):
    root = FORMAL / method / "final_evaluation"
    results = read_json(root / "results.json")
    assert results["episodes"] == 128 and len(results["rows"]) == 128
    index = {}
    for directory in root.glob("episode_*"):
        if not directory.is_dir():
            continue
        metadata = read_json(directory / "metadata.json")
        scene = metadata["scene"]
        key = (scene["family"], int(scene["seed"]))
        assert key not in index, (method, key)
        index[key] = (directory, metadata)
    assert len(index) == 128
    rows = {(row["family"], int(row["scene_seed"])): row for row in results["rows"]}
    assert len(rows) == 128 and set(rows) == set(index)
    for key, (_, metadata) in index.items():
        assert metadata["metrics"]["safe_success"] == rows[key]["safe_success"]
    return index, rows


def first_true(values):
    found = np.flatnonzero(values)
    return int(found[0] + 1) if len(found) else None


def pair_mixed():
    full, full_rows = evaluation_index("full_cfm")
    no_risk, no_risk_rows = evaluation_index("no_risk_cfm")
    assert set(full) == set(no_risk)
    pairs = []
    for family, seed in sorted(key for key in full if key[0] == "mixed"):
        d_full, m_full = full[family, seed]
        d_no, m_no = no_risk[family, seed]
        with np.load(d_full / "trajectory.npz", allow_pickle=False) as source:
            a = {key: source[key] for key in ("actions", "events", "positions")}
        with np.load(d_no / "trajectory.npz", allow_pickle=False) as source:
            b = {key: source[key] for key in ("actions", "events", "positions")}
        overlap = min(len(a["actions"]), len(b["actions"]))
        assert overlap > 0
        assert len(a["positions"]) == len(a["actions"]) + 1
        assert len(b["positions"]) == len(b["actions"]) + 1
        action_diff = np.max(np.abs(a["actions"][:overlap] - b["actions"][:overlap]), axis=1)
        position_diff = np.linalg.norm(a["positions"][:overlap + 1] -
                                       b["positions"][:overlap + 1], axis=1)
        action_step = first_true(action_diff >= ACTION_DIVERGENCE)
        position_step = first_true(position_diff[1:] >= POSITION_DIVERGENCE_METERS)
        position_at = None
        if position_step is not None:
            position_at = {"full_xy_m": a["positions"][position_step].tolist(),
                           "no_risk_xy_m": b["positions"][position_step].tolist(),
                           "separation_m": float(position_diff[position_step])}
        selected = (not bool(m_full["metrics"]["safe_success"]) and
                    bool(m_no["metrics"]["safe_success"]))
        pairs.append(dict(family=family, scene_seed=seed,
                          full_safe_success=bool(full_rows[family, seed]["safe_success"]),
                          no_risk_safe_success=bool(no_risk_rows[family, seed]["safe_success"]),
                          full_collision=bool(m_full["metrics"]["collision"]),
                          no_risk_collision=bool(m_no["metrics"]["collision"]),
                          full_offroad=bool(m_full["metrics"]["offroad"]),
                          no_risk_offroad=bool(m_no["metrics"]["offroad"]),
                          full_first_event_step=first_true(a["events"]),
                          no_risk_first_event_step=first_true(b["events"]),
                          full_steps=len(a["actions"]), no_risk_steps=len(b["actions"]),
                          full_brake_fraction=float(np.mean(a["actions"][:, 1] < 0)),
                          no_risk_brake_fraction=float(np.mean(b["actions"][:, 1] < 0)),
                          full_steering_range=float(np.ptp(a["actions"][:, 0])),
                          no_risk_steering_range=float(np.ptp(b["actions"][:, 0])),
                          full_throttle_range=float(np.ptp(a["actions"][:, 1])),
                          no_risk_throttle_range=float(np.ptp(b["actions"][:, 1])),
                          first_action_difference_step_at_least_0p1=action_step,
                          first_position_separation_step_at_least_1m=position_step,
                          first_position_separation=position_at,
                          mean_overlapping_action_max_abs_difference=float(action_diff.mean()),
                          max_overlapping_action_max_abs_difference=float(action_diff.max()),
                          selected_full_fail_no_risk_success=selected,
                          full_episode_directory=str(d_full.relative_to(ROOT)),
                          no_risk_episode_directory=str(d_no.relative_to(ROOT))))
    assert len(pairs) == 32
    return pairs


def write_csv(path, rows, columns):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to((ROOT / "runs").resolve()) and "diagnostic" in out.name
    out.mkdir(parents=True, exist_ok=False)

    registration = read_json(FROZEN / "registration.json")
    result = read_json(FROZEN / "result.json")
    audit = read_json(AUDIT / "summary.json")
    plan = read_json(PLAN)
    algorithm = plan["algorithm"]
    readout = algorithm.get("risk_readout", "terminal_plus_time")
    price = float(algorithm["risk_price"])
    assert price == 30 and algorithm["target_solver"] == "kl"
    assert algorithm["target_min_temperature"] == 1.0
    assert registration["training_updates"] == result["training_updates"] == 0
    assert result["parents"] == 6 and result["candidates"] == 64 and result["repeats"] == 2
    assert audit["environment_steps"] == audit["optimizer_steps"] == 0
    assert registration["provenance"] == result["source"]
    assert [m["scene"] for m in [read_json(FROZEN / f"parent_{i:04d}.json") for i in range(6)]] == registration["scenes"]
    parents = [analyze_parent(i, result, readout, price) for i in range(6)]
    assert all(p["actor_hash"] == result["source"]["actor_hash"] and
               p["critic_hash"] == result["source"]["critic_hash"] for p in parents)
    pairs = pair_mixed()
    selected = [p for p in pairs if p["selected_full_fail_no_risk_success"]]

    save_json(out / "parent_details.json", parents)
    parent_rows = []
    for p in parents:
        parent_rows.append(dict(parent=p["parent"], scene_seed=p["scene"]["seed"], age=p["age"],
            replay_error=p["replay_max_abs_error"], steer_min=p["action_axis"]["steering"]["min"],
            steer_max=p["action_axis"]["steering"]["max"], steer_std=p["action_axis"]["steering"]["std"],
            throttle_min=p["action_axis"]["throttle_brake"]["min"],
            throttle_max=p["action_axis"]["throttle_brake"]["max"],
            throttle_std=p["action_axis"]["throttle_brake"]["std"],
            exact_duplicate_rows=p["exact_duplicate_rows"],
            near_duplicate_pairs=p["near_duplicate_actions"]["pair_count"],
            near_duplicate_groups=p["near_duplicate_actions"]["connected_groups"],
            boundary_steer_fraction=p["boundary_fraction_by_axis"][0],
            boundary_throttle_fraction=p["boundary_fraction_by_axis"][1],
            q_range=p["q"]["range"], mean_risk_range=p["mean_terminal_risk"]["range"],
            disagreement_range=p["disagreement_priority"]["range"],
            u_priority_range=p["u_priority"]["range"],
            tv_q_mean=p["weight_tv"]["q_only_vs_mean_risk"],
            tv_q_full=p["weight_tv"]["q_only_vs_full_u"],
            event_step_repeat_1=p["first_event_step_by_repeat"][0][0],
            event_step_repeat_2=p["first_event_step_by_repeat"][1][0],
            known_horizon_min=min(map(min, p["known_horizon_by_repeat"])),
            exposure_min=min(map(min, p["exposure_by_repeat"])),
            endpoint_same=p["endpoint_same_within_parent"],
            event_curve_same=p["event_curve_same_within_parent"],
            repeats_identical=p["repeats_identical"]))
    write_csv(out / "parent_summary.csv", parent_rows, list(parent_rows[0]))
    save_json(out / "mixed_pairs.json", pairs)
    pair_columns = ["family", "scene_seed", "full_safe_success", "no_risk_safe_success",
        "full_collision", "no_risk_collision", "full_offroad", "no_risk_offroad",
        "full_first_event_step", "no_risk_first_event_step", "full_steps", "no_risk_steps",
        "full_brake_fraction", "no_risk_brake_fraction", "full_steering_range",
        "no_risk_steering_range", "full_throttle_range", "no_risk_throttle_range",
        "first_action_difference_step_at_least_0p1",
        "first_position_separation_step_at_least_1m",
        "mean_overlapping_action_max_abs_difference", "max_overlapping_action_max_abs_difference",
        "selected_full_fail_no_risk_success"]
    write_csv(out / "mixed_pairs.csv", pairs, pair_columns)

    evidence = dict(input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
        [FROZEN / "registration.json", FROZEN / "result.json", FROZEN / "seal.json",
         AUDIT / "summary.json", PLAN]},
        frozen_seal_listed_files=len(read_json(FROZEN / "seal.json")["files"]),
        audit_jobs=audit["jobs"], historical_comparisons=len(audit["comparisons"]),
        selected_full_fail_no_risk_success=len(selected),
        analysis_environment_steps=0, analysis_training_updates=0,
        thresholds=dict(near_action_max_abs=NEAR_TOLERANCE,
                        action_divergence_max_abs=ACTION_DIVERGENCE,
                        position_divergence_m=POSITION_DIVERGENCE_METERS,
                        action_boundary_abs=.99),
        risk_price=price, risk_readout=readout,
        temperatures=result["targets"]["temperatures"])
    save_json(out / "analysis_manifest.json", evidence)
    print(json.dumps(dict(output=str(out), parents=len(parents), mixed_pairs=len(pairs),
                          selected_failures=len(selected)), sort_keys=True))


if __name__ == "__main__":
    main()
