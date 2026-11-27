"""Registered CPU-only first-action coverage follow-up for six sealed parents.

The extension actions are diagnostic interventions, never Raw samples or TRAIN
replay. Run only with the fixed registration and a fresh output directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "runs/diagnostic_frozen_8209_mixed_20260929_v1"
CHECKPOINT = ROOT / "runs/replay_v1_full_20260929_v1/8209/full_cfm/final_checkpoint"
DEFAULT_CONFIG = ROOT / "configs/coverage_probe_8209_mixed_20260929.json"
_WORKER = None


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def observation_hash(obs):
    return hashlib.sha256(np.asarray(obs, np.float32).tobytes()).hexdigest()


def action_registration(spec, old_actions):
    steer = [float(v) for v in spec["steering_grid"]]
    longitudinal = [float(v) for v in spec["longitudinal_grid"]]
    steer_mid = float(np.median(old_actions[:, 0]))
    long_mid = float(np.median(old_actions[:, 1]))
    out = []
    for j in spec["raw_indices"]:
        out.append(dict(group="raw", label=f"raw_{j:02d}", old_index=j,
                        action=old_actions[j].astype(float).tolist()))
    for j, value in enumerate(steer):
        out.append(dict(group="steering", label=f"steering_{j}", old_index=None,
                        action=[value, long_mid]))
    for j, value in enumerate(longitudinal):
        out.append(dict(group="longitudinal", label=f"longitudinal_{j}", old_index=None,
                        action=[steer_mid, value]))
    for a, steering in enumerate(steer):
        for b, throttle in enumerate(longitudinal):
            out.append(dict(group="joint", label=f"joint_{a}_{b}", old_index=None,
                            action=[steering, throttle]))
    assert len(out) == 43 and all(len(row["action"]) == 2 for row in out)
    assert all(np.max(np.abs(row["action"])) <= 1 for row in out)
    return out


def validate_registration(spec, old_meta, old_arrays, env_max_steps):
    assert spec["schema"] == "toydrive-frozen-first-action-coverage-v1"
    assert spec["data_role"] == "diagnostic" and spec["reuse_training_data"] is False
    assert spec["parent_count"] == len(old_meta) == len(old_arrays) == 6
    assert spec["parent_ages"] == [m["age"] for m in old_meta]
    assert spec["raw_indices"] == [0, 8, 16, 24, 32, 40, 48, 56]
    assert spec["steering_grid"] == [-.6, -.3, 0., .3, .6]
    assert spec["longitudinal_grid"] == [-.9, -.5, 0., .5, .9]
    assert spec["repeats"] == 2 and spec["horizon"] == 40
    assert spec["environment_workers"] == 6 and spec["first_action_steps"] == 1
    assert spec["max_environment_steps"] == 60000
    assert env_max_steps == 400
    assert all(a["actions"].shape == (64, 2) and a["x"].shape == (312,) for a in old_arrays)
    worst = len(old_meta) * env_max_steps + spec["repeats"] * 43 * sum(
        age + spec["horizon"] for age in spec["parent_ages"])
    assert worst == 53914 and worst < spec["max_environment_steps"]
    return worst


def _init(snapshot, algorithm, environment, observation, spec, old_meta, barrier, stop):
    from toydrive.runtime import configure
    configure("cpu")
    from toydrive.config import Algorithm, Environment
    from toydrive.environment import RoadEnv
    from toydrive.storage import load_state
    import atexit
    global _WORKER
    state, _ = load_state(snapshot)
    env = RoadEnv(Environment(**environment), budget=None)
    _WORKER = env, state, Algorithm(**algorithm), observation, spec, old_meta, barrier, stop
    atexit.register(env.close)


def _predict(state, cfg, x, rows):
    import jax.numpy as jnp
    from toydrive import kernels as K
    actions = np.asarray([row["action"] for row in rows], np.float32)
    xx = jnp.broadcast_to(jnp.asarray(x, jnp.float32), (len(rows), cfg.obs_dim))
    q = np.asarray(K.c.q_score(state["q"], xx, jnp.asarray(actions)))
    upper, mean, std = map(np.asarray, K.a.risk_components(
        state["risk"], state["prior"], xx, jnp.asarray(actions), cfg,
        state["risk_calibration"]))
    u_priority = np.asarray(K.a.priority_from_curve(jnp.asarray(upper), cfg))
    mean_priority = np.asarray(K.a.priority_from_curve(jnp.asarray(mean), cfg))
    return [dict(q=float(q[j]), mean_terminal=float(mean[j, -1]),
                 mean_priority=float(mean_priority[j]),
                 u_terminal=float(upper[j, -1]), u_priority=float(u_priority[j]),
                 member_disagreement_terminal=float(std[j, -1]),
                 mean_curve=mean[j].tolist(), u_curve=upper[j].tolist())
            for j in range(len(rows))]


def _followup(env, state, cfg, scene, prefix, fingerprints, i, rep, row, spec):
    from toydrive import kernels as K
    from toydrive.collect import key_for
    from toydrive.environment import replay_prefix
    env.phase = "diagnostic_prefix"
    replay_error = replay_prefix(env, scene["seed"], scene["family"], prefix, fingerprints)
    obs = env.obs.copy()
    requested_first = np.asarray(row["action"], np.float32)
    y = np.zeros(spec["horizon"], bool)
    known = np.zeros(spec["horizon"], bool)
    steps = []
    terminal = truncation = False
    for t in range(spec["horizon"]):
        if t == 0:
            requested = requested_first
        else:
            requested = K.act(state, obs, cfg, key_for(cfg.seed, 735104, i, rep, t))
        env.phase = "diagnostic_followup"
        obs, _, terminal, truncation, info = env.step(requested)
        executed = info.get("executed_action")
        if executed is None or np.max(np.abs(np.asarray(executed) - requested)) > spec["executed_action_atol"]:
            raise RuntimeError(f"Requested/executed action mismatch parent={i} rep={rep} {row['label']} t={t}")
        frame = env.frame()
        neighbors = []
        for index, obstacle in enumerate(frame["obstacles"]):
            native = env.objects[index] if index < len(env.objects) else None
            identifier = getattr(native, "name", None) if native is not None else None
            neighbors.append(dict(index=index, identifier=str(identifier) if identifier is not None else None,
                                  **obstacle))
        steps.append(dict(step=t + 1, requested_action=np.asarray(requested).tolist(),
                          executed_action=executed, observation_sha256=observation_hash(obs),
                          ego=frame["ego"], neighbors=neighbors,
                          speed_mps=float(info["speed_mps"]),
                          collision=bool(info["collision"]), offroad=bool(info["out_of_road"]),
                          unsafe=bool(info["unsafe"]), success=bool(info["arrive_dest"]),
                          terminated=bool(terminal), truncated=bool(truncation)))
        known[t] = True
        if info["unsafe"]:
            y[t:] = True
            known[:] = True
            break
        if terminal:
            if not info["arrive_dest"]:
                raise RuntimeError("Unclassified diagnostic terminal")
            known[:] = True
            break
        if truncation:
            break
    return dict(group=row["group"], label=row["label"], old_index=row["old_index"],
                parent=i, repeat=rep, scene=scene, data_role="diagnostic",
                requested_first_action=requested_first.tolist(),
                first_executed_action=steps[0]["executed_action"],
                replay_max_abs_error=replay_error, first_event_step=int(np.argmax(y) + 1) if y.any() else None,
                actual=y.tolist(), known=known.tolist(), exposure=len(steps),
                terminated=terminal, truncated=truncation, steps=steps)


def _one(i, out_dir):
    env, state, cfg, observation, spec, old_meta, barrier, stop = _WORKER
    out_dir = Path(out_dir)
    before = dict(env.attempts)
    count = 0
    try:
        from toydrive import kernels as K
        from toydrive.collect import episode
        meta = old_meta[i]
        with np.load(OLD / f"parent_{i:04d}.npz", allow_pickle=False) as old:
            x_old = old["x"].copy()
            actions_old = old["actions"].copy()
            actual_old = old["actual"].copy()
            known_old = old["known"].copy()
            exposure_old = old["exposure"].copy()
            q_old = old["q"].copy()
            mean_old = old["mean"].copy()
            upper_old = old["upper"].copy()
        actor_before = K.c.digest(state["actor"])
        critic_before = K.critic_hash(state)
        if actor_before != meta["actor_hash"] or critic_before != meta["critic_hash"]:
            raise RuntimeError("Frozen actor/critic hash mismatch")
        scene = meta["scene"]
        env.phase = "diagnostic_occupancy"
        trace, _ = episode(env, state, cfg, scene, stream=735101)
        if json.loads(json.dumps(env.obs_contract)) != observation:
            raise RuntimeError("Observation contract differs from old diagnostic")
        age = meta["age"]
        if age >= len(trace["observations"]):
            raise RuntimeError("Old parent age outside reproduced occupancy episode")
        x = np.asarray(trace["observations"][age], np.float32)
        observation_error = float(np.max(np.abs(x - x_old)))
        if observation_error > spec["observation_atol"]:
            raise RuntimeError(f"Old parent observation mismatch: {observation_error}")
        prefix = trace["actions"][:age]
        fingerprints = trace["fingerprints"][:age + 1]
        rows = action_registration(spec, actions_old)
        predictions = _predict(state, cfg, x, rows)
        prediction_difference = 0.
        for j, old_j in enumerate(spec["raw_indices"]):
            prediction_difference = max(prediction_difference,
                abs(predictions[j]["q"] - float(q_old[old_j])),
                abs(predictions[j]["mean_terminal"] - float(mean_old[old_j, -1])),
                abs(predictions[j]["u_terminal"] - float(upper_old[old_j, -1])))
        if prediction_difference > 1e-3:
            raise RuntimeError(f"Old Raw prediction mismatch: {prediction_difference}")
        # Every worker must pass occupancy checks before any Raw branch begins.
        barrier.wait(timeout=900)
        trace_path = out_dir / f"parent_{i:04d}_traces.jsonl.gz"
        group_counts = {name: 0 for name in ("raw", "steering", "longitudinal", "joint")}
        replay_error = 0.
        with gzip.open(trace_path, "wt", encoding="utf-8") as stream:
            for rep in range(spec["repeats"]):
                for j, row in enumerate(rows[:8]):
                    if stop.is_set():
                        raise RuntimeError("Peer worker failed; stopping before next branch")
                    branch = _followup(env, state, cfg, scene, prefix, fingerprints, i, rep, row, spec)
                    replay_error = max(replay_error, branch["replay_max_abs_error"])
                    if (not np.array_equal(branch["actual"], actual_old[rep, row["old_index"]]) or
                        not np.array_equal(branch["known"], known_old[rep, row["old_index"]]) or
                        branch["exposure"] != int(exposure_old[rep, row["old_index"]])):
                        raise RuntimeError(f"Raw follow-up mismatch parent={i} repeat={rep} old_index={row['old_index']}")
                    stream.write(json.dumps(branch, allow_nan=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    group_counts["raw"] += 1
                    count += 1
            # No worker starts any expanded action before all 96 Raw checks pass.
            barrier.wait(timeout=900)
            for rep in range(spec["repeats"]):
                for row in rows[8:]:
                    if stop.is_set():
                        raise RuntimeError("Peer worker failed; stopping before next branch")
                    branch = _followup(env, state, cfg, scene, prefix, fingerprints, i, rep, row, spec)
                    replay_error = max(replay_error, branch["replay_max_abs_error"])
                    stream.write(json.dumps(branch, allow_nan=False, separators=(",", ":")) + "\n")
                    stream.flush()
                    group_counts[row["group"]] += 1
                    count += 1
        actor_after = K.c.digest(state["actor"])
        critic_after = K.critic_hash(state)
        if actor_before != actor_after or critic_before != critic_after:
            raise RuntimeError("Frozen parameters changed")
        attempts = {key: value - before.get(key, 0) for key, value in env.attempts.items()}
        result = dict(parent=i, scene=scene, age=age, pid=os.getpid(),
                      cpu_affinity=sorted(os.sched_getaffinity(0)),
                      actor_hash_before=actor_before, actor_hash_after=actor_after,
                      critic_hash_before=critic_before, critic_hash_after=critic_after,
                      observation_max_abs_error=observation_error,
                      raw_prediction_max_abs_error=prediction_difference,
                      prefix_replay_max_abs_error=replay_error,
                      group_counts=group_counts, completed_branches=count,
                      attempted_steps=attempts, trace_file=trace_path.name,
                      predictions=[dict(row, prediction=prediction) for row, prediction in zip(rows, predictions)])
        write_json(out_dir / f"parent_{i:04d}_receipt.json", result)
        return result
    except BaseException:
        stop.set()
        barrier.abort()
        failure = dict(parent=i, completed_branches=count, pid=os.getpid(),
                       attempted_steps={key: value - before.get(key, 0) for key, value in env.attempts.items()},
                       error=traceback.format_exc(), training_updates=0)
        write_json(out_dir / f"parent_{i:04d}_failure.json", failure)
        raise


def summarize(receipts, out, spec):
    groups = ("raw", "steering", "longitudinal", "joint")
    parents = []
    total_steps = {}
    for receipt in sorted(receipts, key=lambda row: row["parent"]):
        i = receipt["parent"]
        for phase, value in receipt["attempted_steps"].items():
            total_steps[phase] = total_steps.get(phase, 0) + value
        by_label = {}
        with gzip.open(out / receipt["trace_file"], "rt", encoding="utf-8") as stream:
            for line in stream:
                branch = json.loads(line)
                by_label[(branch["repeat"], branch["label"])] = branch
        assert len(by_label) == 86
        rows = []
        raw_terminal = {rep: [int(by_label[rep, f"raw_{j:02d}"]["actual"][-1])
                              for j in spec["raw_indices"]] for rep in range(2)}
        for group in groups:
            preds = [row for row in receipt["predictions"] if row["group"] == group]
            branches = [branch for branch in by_label.values() if branch["group"] == group]
            known = [branch for branch in branches if branch["known"][-1]]
            observed = [int(branch["actual"][-1]) for branch in known]
            improved = [branch for branch in known if not branch["actual"][-1]
                        and all(raw_terminal[branch["repeat"]])]
            events = [branch["first_event_step"] for branch in branches if branch["first_event_step"] is not None]
            first_positions = [np.asarray(branch["steps"][0]["ego"]["position"], float)
                               for branch in branches if branch["repeat"] == 0]
            spread = max((float(np.linalg.norm(a - b)) for a in first_positions for b in first_positions),
                         default=0.)
            rows.append(dict(group=group, actions=len(preds), followups=len(branches),
                known_terminal=len(known), observed_events=sum(observed),
                first_event_min=min(events) if events else None,
                first_event_max=max(events) if events else None,
                improved_vs_all_raw_event=len(improved),
                first_step_position_spread_m=spread,
                q_range=float(np.ptp([p["prediction"]["q"] for p in preds])),
                mean_terminal_range=float(np.ptp([p["prediction"]["mean_terminal"] for p in preds])),
                u_priority_range=float(np.ptp([p["prediction"]["u_priority"] for p in preds])),
                branches_without_execution_mismatch=len(branches)))
        parents.append(dict(parent=i, scene=receipt["scene"], age=receipt["age"],
                            groups=rows, attempted_steps=receipt["attempted_steps"]))
    result = dict(status="DIAGNOSTIC_COMPLETE_NOT_CERTIFIED", data_role="diagnostic",
                  training_updates=0, parents=parents, attempted_steps=total_steps,
                  total_environment_steps=sum(total_steps.values()),
                  completed_followups=sum(sum(r["group_counts"].values()) for r in receipts),
                  actual_worker_pids=sorted(r["pid"] for r in receipts),
                  config=spec, source_checkpoint=str(CHECKPOINT),
                  note="Extension actions are interventions outside the Raw proposal distribution; no p-star reweighting or TRAIN ingestion")
    assert result["total_environment_steps"] <= spec["max_environment_steps"]
    assert result["completed_followups"] == 6 * 2 * 43
    write_json(out / "result.json", result)
    lines = ["# 8209 / mixed：首动作覆盖对照", "",
             "六个原父状态、冻结 8209/full actor、两次配对随访、H=40。只改变 t=0 首动作；所有扩展动作仅供诊断。",
             f"实际 attempted 环境步：**{result['total_environment_steps']}** / 上限 {spec['max_environment_steps']}；"
             f"完整随访 {result['completed_followups']}；训练更新 0。六个 Raw 子集逐分支与旧诊断的 actual/known/exposure 一致。",
             "", "| 父状态 | Raw 事故/随访 | 转向组 | 纵向组 | 联合组 | 相对 Raw 全事故的改善随访 |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for parent in parents:
        g = {row["group"]: row for row in parent["groups"]}
        lines.append(f"| {parent['parent']} | {g['raw']['observed_events']}/{g['raw']['followups']} | "
                     f"{g['steering']['observed_events']}/{g['steering']['followups']} | "
                     f"{g['longitudinal']['observed_events']}/{g['longitudinal']['followups']} | "
                     f"{g['joint']['observed_events']}/{g['joint']['followups']} | "
                     f"{sum(row['improved_vs_all_raw_event'] for row in parent['groups'][1:])} |")
    lines += ["", "各组请求动作、环境返回的 `executed_action`、每步观测 SHA-256、ego 与障碍物位置/速度/航向、事件/终止/已知掩码保存在六份 `parent_*_traces.jsonl.gz`。"
              "`executed_action` 是环境接口回传的动作字段，未证明车辆底层控制器的内部执行值。",
              "Q、均值 Risk、完整 U 的每动作预测及逐组范围见 `parent_*_receipt.json` 和 `result.json`。"
              "扩展动作可能处于训练覆盖之外；预测与实测不符仅属动作外推诊断。",
              "", "本表的两次随访是机制筛查，不是独立统计检验或安全保证。扩展动作未混入原 Raw 的 p*，也未进入 TRAIN。"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT / "runs").resolve()) or "diagnostic" not in out.name:
        raise ValueError("Fresh diagnostic output below ToyDrive/runs required")
    spec = read_json(config_path)
    old_meta = [read_json(OLD / f"parent_{i:04d}.json") for i in range(6)]
    old_arrays = []
    for i in range(6):
        with np.load(OLD / f"parent_{i:04d}.npz", allow_pickle=False) as source:
            old_arrays.append({name: source[name].copy() for name in ("x", "actions")})
    os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="",
                      XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    from toydrive.runtime import configure
    runtime = configure("cpu")
    from toydrive.replay_checkpoint import load_diagnostic_state
    from toydrive.storage import verify, seal
    from dataclasses import asdict
    state, cfg, env_cfg, observation, provenance = load_diagnostic_state(CHECKPOINT)
    assert verify(OLD)
    assert cfg.seed == 8209 and cfg.horizon == 40 and cfg.particles == 64
    assert cfg.obs_dim == 312
    assert all(m["actor_hash"] == provenance["actor_hash"] and
               m["critic_hash"] == provenance["critic_hash"] for m in old_meta)
    worst = validate_registration(spec, old_meta, old_arrays, env_cfg.max_steps)
    registration = dict(config=spec, scene_and_age=[dict(scene=m["scene"], age=m["age"]) for m in old_meta],
                        old_actor_hash=provenance["actor_hash"],
                        old_critic_hash=provenance["critic_hash"],
                        checkpoint_provenance=provenance,
                        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                            (config_path, OLD / "seal.json", OLD / "registration.json",
                             CHECKPOINT / "seal.json")},
                        observation=observation, runtime=runtime,
                        worst_case_environment_steps=worst, global_budget=spec["max_environment_steps"],
                        training_updates=0, data_role="diagnostic")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "registration.json", registration)
    ctx = get_context("spawn")
    barrier = ctx.Barrier(6)
    stop = ctx.Event()
    receipts = []
    errors = []
    try:
        with ProcessPoolExecutor(max_workers=6, mp_context=ctx, initializer=_init,
             initargs=(str(OLD / "frozen_state.npz"), asdict(cfg), asdict(env_cfg), observation,
                       spec, old_meta, barrier, stop)) as pool:
            futures = [pool.submit(_one, i, str(out)) for i in range(6)]
            for future in as_completed(futures):
                try:
                    receipts.append(future.result())
                except BaseException as exc:
                    stop.set()
                    barrier.abort()
                    errors.append(repr(exc))
        if errors:
            raise RuntimeError("Worker failures: " + repr(errors))
        result = summarize(receipts, out, spec)
        seal(out)
        print(json.dumps(dict(status=result["status"], attempted=result["total_environment_steps"],
                              followups=result["completed_followups"], output=str(out))))
    except BaseException:
        failures = [read_json(p) for p in sorted(out.glob("parent_*_failure.json"))]
        attempts = {}
        for row in failures + receipts:
            for key, value in row.get("attempted_steps", {}).items():
                attempts[key] = attempts.get(key, 0) + value
        write_json(out / "failure.json", dict(status="DIAGNOSTIC_FAILED", error=traceback.format_exc(),
                                               workers=failures, attempted_steps=attempts,
                                               completed_parents=len(receipts), training_updates=0))
        raise


if __name__ == "__main__":
    main()
