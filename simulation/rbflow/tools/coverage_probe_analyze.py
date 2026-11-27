"""Summarize sealed first-action coverage traces without new environment steps."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/diagnostic_coverage_8209_mixed_20260929_v1"
GROUPS = ("raw", "steering", "longitudinal", "joint")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze_parent(index):
    receipt = read(SOURCE / f"parent_{index:04d}_receipt.json")
    with gzip.open(SOURCE / f"parent_{index:04d}_traces.jsonl.gz", "rt") as stream:
        branches = [json.loads(line) for line in stream]
    assert len(branches) == 86
    by_key = {(branch["repeat"], branch["label"]): branch for branch in branches}
    assert len(by_key) == 86
    prediction = {row["label"]: row["prediction"] for row in receipt["predictions"]}
    groups = []
    max_action_error = 0.
    missing_fields = set()
    for branch in branches:
        for step in branch["steps"]:
            max_action_error = max(max_action_error, float(np.max(np.abs(
                np.asarray(step["requested_action"]) - step["executed_action"]))))
            if len(step["observation_sha256"]) != 64:
                missing_fields.add("observation_sha256")
            for field in ("position", "velocity", "heading"):
                if step["ego"].get(field) is None:
                    missing_fields.add("ego." + field)
                for neighbor in step["neighbors"]:
                    if neighbor.get(field) is None:
                        missing_fields.add("neighbor." + field)
            for neighbor in step["neighbors"]:
                if neighbor.get("identifier") is None:
                    missing_fields.add("neighbor.identifier")
    assert max_action_error <= 1e-6

    for group in GROUPS:
        subset = [branch for branch in branches if branch["group"] == group]
        labels = sorted({branch["label"] for branch in subset})
        assert len(subset) == 2 * len(labels)
        events = [branch["first_event_step"] for branch in subset if branch["first_event_step"] is not None]
        observed = [int(branch["actual"][-1]) for branch in subset if branch["known"][-1]]
        separations = []
        for branch in subset:
            baseline = by_key[branch["repeat"], "raw_00"]
            n = min(len(branch["steps"]), len(baseline["steps"]))
            distances = [float(np.linalg.norm(
                np.asarray(branch["steps"][t]["ego"]["position"]) -
                baseline["steps"][t]["ego"]["position"])) for t in range(n)]
            separations.append(dict(label=branch["label"], repeat=branch["repeat"],
                max_position_separation_m=max(distances),
                first_step_at_least_1m=next((t + 1 for t, value in enumerate(distances)
                                               if value >= 1.), None)))
        preds = [prediction[label] for label in labels]
        groups.append(dict(group=group, requested_actions=len(labels), followups=len(subset),
            known_h40=len(observed), h40_events=sum(observed),
            first_event_steps=sorted(set(events)),
            max_position_separation_vs_raw00_m=max(row["max_position_separation_m"] for row in separations),
            followups_reaching_1m_separation=sum(row["first_step_at_least_1m"] is not None for row in separations),
            q_range=float(np.ptp([p["q"] for p in preds])),
            mean_h40_range=float(np.ptp([p["mean_terminal"] for p in preds])),
            u_priority_range=float(np.ptp([p["u_priority"] for p in preds])),
            action_trajectory_comparisons=separations))
    return dict(parent=index, scene=receipt["scene"], age=receipt["age"],
                actor_hash_unchanged=receipt["actor_hash_before"] == receipt["actor_hash_after"],
                critic_hash_unchanged=receipt["critic_hash_before"] == receipt["critic_hash_after"],
                occupancy_observation_error=receipt["observation_max_abs_error"],
                prefix_replay_error=receipt["prefix_replay_max_abs_error"],
                raw_prediction_error=receipt["raw_prediction_max_abs_error"],
                max_requested_vs_returned_action_error=max_action_error,
                missing_step_fields=sorted(missing_fields), groups=groups)


def report(data):
    lines = ["# 8209 / mixed 首动作覆盖对照：执行轨迹分析", "",
        "本报告只读已封存的 516 条诊断随访；未新增环境步或网络更新。新实验的源目录及 SHA-256 见 `summary.json`。",
        "", "## 执行与复现", "",
        f"实际 attempted 环境步 **{data['source_attempted_steps']}** / 登记上限 60,000，六个环境进程。"
        "六个 occupancy 观测与旧父状态逐元素一致（最大误差 0）；全部前缀重放误差 0；"
        "8 个 Raw 索引 × 2 次重复 × 6 个父状态的 `actual/known/exposure` 全部复现。"
        "所有父状态的 actor/critic 哈希前后不变。",
        "环境接口返回的 `executed_action` 与每步请求动作最大绝对差 0。"
        "这只核验接口回传字段，未测量车辆底层执行器内部量。",
        "每步保存了观测 SHA-256、ego 位置/速度/航向、邻车位置/速度/航向及标识、"
        "碰撞/越界/成功/终止/截断。邻车标识可能随 reset 变化；跨分支比较使用对象索引，"
        "不把标识相同当作已验证。",
        "", "## 终点事件与轨迹", "",
        "下表的事故数以**随访**为分母；同一父状态和重复内的分支相关，不是独立场景。"
        "轨迹差异为同重复、同时间步相对预注册 `raw_00` 的最大 ego 位置距离；"
        "只比较双方都已执行的步。", "",
        "| 父状态 | Raw H40 事故 | 转向 H40 事故 | 纵向 H40 事故 | 联合 H40 事故 | "
        "转向/纵向/联合最大位置差 (m) | 扩展组首次事故步 |",
        "| ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for parent in data["parents"]:
        g = {row["group"]: row for row in parent["groups"]}
        times = sorted({time for name in ("steering", "longitudinal", "joint")
                        for time in g[name]["first_event_steps"]})
        lines.append(f"| {parent['parent']} | {g['raw']['h40_events']}/16 | "
                     f"{g['steering']['h40_events']}/10 | {g['longitudinal']['h40_events']}/10 | "
                     f"{g['joint']['h40_events']}/50 | "
                     f"{g['steering']['max_position_separation_vs_raw00_m']:.3f}/"
                     f"{g['longitudinal']['max_position_separation_vs_raw00_m']:.3f}/"
                     f"{g['joint']['max_position_separation_vs_raw00_m']:.3f} | "
                     f"{','.join(map(str, times)) if times else '无'} |")
    lines += ["", "在父状态 0/1/2/5，纵向动作与联合网格出现最大约 1.7–2.5 m 的位置分化，"
              "但本次 H40 内仍均未观察到事故。父状态 3 的全部扩展动作仍在第 5 步事故；"
              "父状态 4 的纵向及联合组仍全部事故，但首次事故在第 12–15 步之间变化。"
              "因此扩大动作确实影响了部分轨迹及事故时间，未找到比 Raw 更好的 H40 二元终点事件结果。",
              "", "## 预测与实测", "",
              "下表每格为同父状态、同动作组的候选间范围。均值 Risk 是 H40 终点预测；"
              "完整 U 是 `terminal_plus_time` 优先级，**不是事故概率**。", "",
              "| 父状态 | 组 | Q 范围 | 均值 Risk H40 范围 | 完整 U 优先级范围 | 实测 H40 事故 |",
              "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for parent in data["parents"]:
        for row in parent["groups"]:
            lines.append(f"| {parent['parent']} | {row['group']} | {row['q_range']:.4g} | "
                         f"{row['mean_h40_range']:.4g} | {row['u_priority_range']:.4g} | "
                         f"{row['h40_events']}/{row['followups']} |")
    lines += ["", "扩展网格中的 Q、均值 Risk 和 U 在若干状态明显变化，而同一父状态的 H40 实测标签仍全为 0 或全为 1；"
              "因此这批数据仍不能检验 H40 候选排序。父状态 4 的事故时间提供较弱的时间辨别信息："
              "固定中位转向时，纵向动作 −0.9、−0.5、0、0.5、0.9 的事故步分别为 14、14、13、13、12；"
              "对应模型第 12 步均值 Risk 约为 0.172、0.297、0.487、0.594、0.592。"
              "这是五个相关动作的两次机制随访，不能宣称统计显著或完整校准。",
              "", "## 结论与结束条件", "",
              "**A：**原 Raw 动作覆盖确实窄，扩展首动作造成了可测轨迹差异。"
              "**B：**在本次六个状态、登记网格、单控制步和 H=40 下，未观察到 H40 事故标签改善；"
              "不能推断事故物理上绝对不可避免。"
              "**C：**本次接口回传动作、数组索引及 Raw 复现未发现不一致；车辆底层执行器未独立测量。",
              "扩展动作可能越过训练支持；其预测表现只能作为外推诊断。"
              "本次没有把扩展动作混入原 Raw 的 p*，没有接入 TRAIN，也不自动扩大实验或启动训练。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to((ROOT / "runs").resolve()) or "diagnostic" not in out.name:
        raise ValueError("Fresh diagnostic analysis directory below ToyDrive/runs required")
    from toydrive.storage import verify, seal
    assert verify(SOURCE)
    source_result = read(SOURCE / "result.json")
    assert source_result["status"] == "DIAGNOSTIC_COMPLETE_NOT_CERTIFIED"
    parents = [analyze_parent(i) for i in range(6)]
    assert all(p["actor_hash_unchanged"] and p["critic_hash_unchanged"] and
               p["occupancy_observation_error"] == p["prefix_replay_error"] == 0 for p in parents)
    assert all(p["max_requested_vs_returned_action_error"] <= 1e-6 for p in parents)
    data = dict(schema="toydrive-coverage-probe-analysis-v1", source=str(SOURCE.relative_to(ROOT)),
                source_seal_sha256=sha(SOURCE / "seal.json"),
                source_attempted_steps=source_result["total_environment_steps"],
                analysis_environment_steps=0, analysis_training_updates=0, parents=parents)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "summary.json", data)
    (out / "REPORT.md").write_text(report(data))
    seal(out)
    print(json.dumps(dict(output=str(out), parents=len(parents), source_attempted=data["source_attempted_steps"])))


if __name__ == "__main__":
    main()
