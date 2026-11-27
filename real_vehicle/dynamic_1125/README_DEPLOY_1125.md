# 2026-11-25 凯翼实车统一静态 + 动态行人/骑行者避障完整使用手册 (`1125`)

> **目录位置**：本地 `/home/aaa/data/real_car/1125/` → 车载 Orin `/home/nvidia/AutoDrive/1125/`
> **核心原则**：**同一套权重、同一条启动命令**，同时搞定静态障碍物、慢/正常行人横穿、多速骑行者横穿、中途停住行人（自动减速→切左绕）以及复合场景；无需任何手动切换参数或重启编译。

---

## 2026-11-26 已验证的运行修复与记录位置

- CUDA Graph 的 CUDA 标量索引改为 `index_select`，修复 Orin 捕获失败。自检样本和另外两个场景的动作、粒子、风险、MMD 与 eager 计算误差均为 0。
- 批量构建观测向量；追踪器每帧复用路径几何，并减少 OLS 小数组分配；线上关闭不使用的权重快照拷贝。
- 大数组转 JSON 留在后台日志线程；`--online-probes` 默认每 5 帧更新一次（`--probe-every 1` 可恢复逐帧诊断）。策略本身仍逐帧计算。
- 空路径、过期输入、非有限动作和计算超时会记录 `fallback_reason` 并发布停止回退；live 模式检查底盘、定位和激光雷达源健康。影子模式允许缺失健康信息，不阻止停车观察。
- 影子 MPC 订阅 `/rbflow_dynamic_shadow/trajectory`，输出为 `/mpc_data`。
- 每次启动自动在 `1125-result/<时间>_<check|shadow|live>_<随机后缀>/` 留档：`console.log`、`command.txt`、源代码配置快照、ROS 日志。自检另存 `benchmark.json`；影子/在线测试另存 `telemetry.csv`、`frames.jsonl`、`run_config.json`、`logger_status.json`。
- 非 check 模式同时后台录制原始前/左/右点云、部分处理后点云及状态/诊断到 `/media/nvidia/nvme0n1/ZCY/1125/<同一运行目录名>/`。不启用压缩，文件每 2 GiB 分卷，保留话题自动发现。
- `pointcloud_bag_path.txt` 关联点云目录。按 Ctrl+C 后等待终端出现 `[RECORDER] Bag saved:`；结束后可查看 `pointcloud_bag_info.txt`。
- 修改与验收记录：`1125-result/modification_20261126/MODIFICATIONS.md`，数值报告为同目录 `runtime_verification.json` 和 `shutdown_verification.json`。

停车走位时建议加 `--shadow-sim-speed 2.0`，让风险模型使用模拟行驶速度；此参数只允许 shadow。各动作的偏移量和速度是观察参考，会随距离与路线上下文变化，并非每个 8–15 米位置都保证达到相同阈值。

## 一、整套系统的结构与安全机制（上车前先心里有数）

### 1. 文件分工（都在 `1125/` 下）
| 文件 | 作用 |
|---|---|
| `run_real_rbflow_1125.sh` | **唯一总启动脚本**：一键拉起「底层纯跟踪 MPC」+「上层 RBFlow 节点」，带 `set +u` ROS 保护、启动前 5 秒强制体检、`Ctrl+C` 整组强杀防孤儿 MPC |
| `preflight_check_1125.py` | **启动前 5 秒安全门禁**：自动检查权重 SHA-256、MPC 解耦与 `0.0 m/s` 失效保护、0 残留 MPC、`/car_ori/source_health` 真 CAN 活性、`/fusion/source_health` 链路、`/pid_data` 唯一控制权与 `car_control` 在线 |
| `mpc_rbflow_pure_track_1125.yaml` | **底层纯跟踪 MPC 配置**：彻底关掉 `avoidance` / `direct_obstacle_mpc` / `cbf` / 居中拉回（保证 Old Flow vs RBFlow 公平 A/B），并将失效回退速度设为 **`0.0 m/s`** + **`50%`** 保护刹车 |
| `ros2_rbflow_dynamic_node.py` | **上层实车 ROS2 策略节点**：集成追踪器 + 单图 CUDA Graph + 非对称平滑防抖 + 异步后台日志线程 + 3 秒 `--check-only` 体检 |
| `tracker.py` | **世界 ENU 滑窗 OLS 多目标追踪器**：从无横向速度的 `fusion_data` 恢复行人/骑行者速度 `(v_s, v_d)`，路边树林实测 `0/600` 误报，行人中途停住 `0.4 s` 内速度置信度归零 |
| `models_dynamic.py` | **386 维统一模型 + 单图端到端 CUDA Graph**：单次 2 KB 拷贝（消除 `.item()` 同步）、自车连续 S 样条（根治昨晚中段点刹）、紧急 TTC 风险护栏 |
| `checkpoints/real_dynamic_risk_head.pt` + `old_flow.pt` | **统一 386 维静态+动态权重**（AUROC `0.9951`，ECE `0.0085`）及 SHA-256 校验文件 `SHA256SUMS.json` |
| `plot_dynamic_results.py` | **下车 5 秒一键出图脚本**：读取 `frames.jsonl` 输出 IEEE 论文时空分析图、控制响应图与 Table VIII（64 候选 + 4,096 独立采样） |

### 2. 自动防呆与日志防覆盖
- **默认是 `--shadow`（影子模式）**：不显式加 `--live` 绝对不会发 `/pid_data`、绝不动车。
- **每跑一趟自动建独立文件夹**：日志自动写入 `1125-result/<YYYYMMDD_HHMMSS>_<mode>_<live|shadow>/`（含 `frames.jsonl`、`telemetry.csv`、`run_config.json`），**绝不会覆盖上一趟数据**。
- **按 `Ctrl+C` 结束本次运行**：立即通知本次 MPC、策略和录制退出，按 `SIGINT → SIGTERM → SIGKILL` 限时清理各进程组。连续按 `Ctrl+C` 不会打断清理；`car_control` 保持运行。live 模式结束会实际检查并打印「MPC 进程已清零」「`/pid_data` 发布者为 0」「`car_control` 仍在线订阅」，结果保存为本次目录的 `shutdown_status.json`。等待 `[CLEANUP] Complete` 后再启动下一趟；检查失败会显示 `[CLEANUP FAIL]`，不会假报成功。

---

## 二、上车前准备：把 `1125/` 同步到凯翼 Orin

在本地工作站执行（将 `<ORIN_IP>` 换成车上 Orin IP，或用 U 盘直接把 `/home/aaa/data/real_car/1125` 整个拷到 Orin 的 `/home/nvidia/AutoDrive/1125`）：
```bash
rsync -avz --exclude='__pycache__' --exclude='checkpoints/sim_verification_logs' \
  --exclude='checkpoints/demo_plots_*' \
  /home/aaa/data/real_car/1125/ nvidia@<ORIN_IP>:/home/nvidia/AutoDrive/1125/
```

---

## 三、上车后的 4 阶段标准测试流程（按顺序做，绝不跳步）

登录 Orin 终端，进入目录：
```bash
cd /home/nvidia/AutoDrive/1125
```

### 阶段 0：确认原车底盘与感知已就绪
像 24 号晚上一样先起好原车基础模块：
1. 激光雷达 + `fusion` + `surrounding_info`（加载好路线文件如 `1114-stra_trj.txt`）；
2. 确保原车自带的 **`/pid` 或 `demo_replay` 已关闭**（不能占用 `/pid_data`）；
3. 准备跑实车闭环前，确认线控执行节点 **`car_control` 已启动**（否则门禁会在 `--live` 时自动拦截提醒你）。

---

### 阶段 1（离线自检，不动车）：Orin GPU & CUDA Graph 硬件自检
```bash
./run_real_rbflow_1125.sh --check-only --device cuda
```
**看到以下 4 项全绿才进入阶段 2**：
1. `[PREFLIGHT] ALL CHECKS PASSED`（权重 SHA-256、MPC 0.0 m/s 保护与解耦校验通过）
2. `cuda_graph=ON | torch_threads=2`
3. `CUDA Graph parity: action_max_err < 1e-4`
4. `20-frame RBFlow latency on cuda: median < 30 ms` 且 `[CHECK-ONLY] PASSED!`

> 如果提示 `cuda_graph=OFF` 并自动降级 eager CUDA，也可以直接看 `median` 延迟：本版要求中位耗时 `< 60 ms`，且 p95 和最大耗时均 `< 100 ms`；超限会输出 FAILED 并非零退出。耗时随感知、录制和 MPC 负载变化，仍需观察完整回调。

---

### 阶段 2（5 分钟，车静止、线控关闭）：影子模式真人走位验货
**终端 1** 启动影子模式（开启 `--online-probes` 实时看各动作风险）：
```bash
./run_real_rbflow_1125.sh --mode rbflow --shadow --device cuda --online-probes --shadow-sim-speed 2.0
```
**终端 2** 实时看追踪器和决策输出：
```bash
source /opt/ros/humble/setup.bash
ros2 topic echo /rbflow_1125/diagnostics
```
让同伴在车前 **8–15 m** 处依次做 4 个动作，观察终端 2 的字段变化：
1. **路边空场静止不动**：确认路边树林不误报（`n_tracks` 不乱跳、`lateral_target_m` 接近 `0`、`target_speed_mps ≈ 2.2`）。
2. **站在右侧车道中央静止不动**：`top_track_mconf ≈ 0.0`、`lateral_target_m < -1.8`（向左绕行）、`target_speed_mps > 1.5`。
3. **从右侧路边横穿向左走过去**：刚迈出路边即看到 `top_track_vd < -0.5`、`top_track_mconf > 0.5`，`target_speed_mps` 立刻压低让行（不往左拐撞人）；人走过左侧后立刻恢复 `~2.2 m/s` 直行。
4. **慢慢走到车道中央突然停住不动**：走动时 `target_speed_mps` 压低让行 → 停住约 `0.4–0.6 s` 后 `top_track_mconf -> 0.0`，`lateral_target_m` 自动切到 `-2.0 m` 左右开始左绕！

全部现象正常后，在终端 1 按 **`Ctrl+C`** 结束阶段 2。

---

### 阶段 3：一趟一趟跑 `--live` 实车闭环实验（标准轮次节奏）

#### 每一趟的固定 5 步操作循环（每趟只需 1 分钟！）
1. **人工把车开回起点线**，对正右侧车道，停稳，安全员手握方向盘 + 脚备刹车/急停开关；
2. 场地同伴就位（摆好锥桶/推车/假人，或准备按口令横穿）；
3. Orin 终端运行对应模式的**一条启动命令**（等终端打出 `RBFlowDynamicNode(1125) READY` 约 3–5 秒，期间 MPC 保持 `0.0 m/s` 不会往前窜）；
4. 切自动驾驶模式，车辆自动起步完成避障/让行并回到车道（**若为 `Old Flow` 对照组，接近障碍物前由安全员果断人工接管**）；
5. 跑完后立即在 Orin 终端按 **`Ctrl+C`**（自动落盘并整组关闭 MPC），顺手给刚生成的最新日志文件夹贴个标签方便回来区分：
   ```bash
   # 例：给刚刚跑完的最新一趟打个名字备注（可选但强烈推荐！）
   echo "S3_ped_normal_crossing_trial01" > "$(ls -td 1125-result/* | head -n 1)/SCENARIO_TAG.txt"
   ```
   然后人工把车倒回起点，直接重复第 1–5 步跑下一趟！

#### 推荐的实车测试顺序（由易到难，建议每个场景跑 2–3 趟留足论文重复性）

| 轮次 | 测试场景 | 终端命令（直接复制） | 预期现象与通过标准 |
|---|---|---|---|
| **Round 1** | **静态障碍物（验证修复点刹）** | `./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 2.0 --beta 18.0 --device cuda` | 相比 24 号晚上：左偏绕行丝滑连贯，中段 `d=3.5–4.5 m` **不再反复点刹蠕行**，绕完平滑回右侧车道 |
| **Round 2** | **对照组 Old Flow（静态/动态基准）** | `./run_real_rbflow_1125.sh --mode old_flow --live --max-speed 2.0 --device cuda` | 纯直行不避障、不减速；证明底层 MPC 纯跟踪无偷偷避障（安全员近距及时接管！） |
| **Round 3** | **慢/正常行人横穿（右→左，低速首发）** | `./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 1.8 --beta 18.0 --device cuda` | **先用 `--max-speed 1.8` + 假人/推车验证 2 趟！** 提前减速让行，绝不向左拐抢道，人离开左侧后自动提速通过 |
| **Round 4** | **中途停住/犹豫行人（核心亮点场景！）** | `./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 2.0 --beta 18.0 --device cuda` | 目标慢走到车道中间停住不动：车先减速让行 → 停住约 `0.5 s` 后自动向左平滑绕行并回道，不卡死在路中 |
| **Round 5** | **骑行者横穿（中/高速，右→左或左→右）** | `./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 2.0 --beta 18.0 --device cuda` | 路边更远距离即提前锁定并提前减速让行，安全净距通过后自动恢复巡航 |
| **Round 6** | **复合场景（静态单车/锥桶 + 二次横穿）** | `./run_real_rbflow_1125.sh --mode rbflow --live --max-speed 2.0 --beta 18.0 --device cuda` | 先绕开前方静态单车/锥桶，再对二次窜出行人/骑行者及时让行，全程零接管 |

> **速度与保守度现场微调指南（万一需要微调，改命令行参数即可，完全不用改代码！）**：
> - 想更稳妥保守一点：把 `--max-speed` 设为 `1.8` 或把 `--beta` 提高到 `22.0`；
> - 想让静态绕行节奏更果断一点：保持 `--beta 18.0 --max-speed 2.2`；
> - 如果某趟只想测试上层节点（底层 MPC 你另开终端单独跑了）：加 `--policy-only`。

---

## 四、下车后 5 秒一键出论文图 + Table VIII

把 Orin 上跑完的 `1125-result/` 拷回工作站，执行一条命令即可生成 IEEE 风格 PDF/PNG 图 + Table VIII 完整数据表（含 64 候选与 4,096 独立采样）：
```bash
CUDA_VISIBLE_DEVICES="" /home/aaa/miniconda3/envs/dacer_pvp/bin/python \
  /home/aaa/data/real_car/1125/plot_dynamic_results.py \
  --rbflow-jsonl /path/to/<某趟_rbflow_live>/frames.jsonl \
  --oldflow-jsonl /path/to/<同场景_old_flow_live>/frames.jsonl \
  --title "Kaiyi Real-Car Dynamic Pedestrian Avoidance" \
  --out-dir /home/aaa/data/real_car/1125/paper_outputs_field
```
输出目录中会直接生成：
- `fig_dynamic_spatiotemporal.pdf/.png`（俯视轨迹 + 时空生存风险曲线 + 在线粒子输运）
- `fig_dynamic_control.pdf/.png`（速度跟踪、横向偏移、方向盘转角、净距与求解耗时）
- `table_viii_dynamic_offline.md` / `.json`（Uniform / Q-only / Risk-Mismatch / Weighted-CFM / RBFlow 全套对比）

---

## 五、现场门禁报错 10 秒排障速查表

如果启动前 `preflight_check_1125.py` 拒绝放行，直接按报错对照处理：

| 门禁报错关键字 | 真实原因 | 10 秒解决命令 |
|---|---|---|
| `/car_ori/source_health ECU source stale` | 底盘 CAN 冻结假活（24 号 22:28 同款） | 重置 `can` 接口并重启 `car_ori` 节点后重试 |
| `/fusion/source_health degraded` | 融合链路里底盘或定位源过期 | 检查 `gps` / `car_ori` / `fusion` 是否正常吐数 |
| `Stray MPC process(es) detected` | 上次有手动起的 `mpc` 没退干净 | 执行 `pkill -f "ros2 run mpc" ; pkill -f "/lib/mpc/mpc"` 后重试 |
| `existing /pid_data publisher(s)` | 原车 `/pid` 或 `demo_replay` 占着控制权 | 关掉原车 `/pid` 节点再启 `--live` |
| `car_control is NOT subscribed to /pid_data` | 线控执行器 `car_control` 未启动（24 号 22:38 同款） | 启动 `car_control` 节点后再启 `--live` |
| `No /surrounding_info_data received` | 还没加载路线或 `surrounding_info` 未开 | 在 HMI / 终端启动 `surrounding_info` 加载直道路线 |
