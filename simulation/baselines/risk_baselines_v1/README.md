# Task V1 风险／安全外部基线（JAX）

**原始交付为未运行代码；2026-10-07 本机已通过五方法×三seed的CUDA生产网络与原生六环境、恢复和ID/OOD短测，正式10万→50万自动队列已启动。**

最新运行协议、修复和历史预算核对见 [RISK_BASELINES_20261007_RUN.md](../docs/RISK_BASELINES_20261007_RUN.md)。短测通过不代表驾驶收益或作者实现逐更新数值等价通过；以下示例说明原交付接口，正式队列使用该运行协议中的精确预算和登记。

基础提交：`59d3ecb59f1ae9625cf8b196a611c0166f43634e`。分支：`feat/toydrive-risk-baselines-20261006`。原D、消融代码、场景、模型与结果不修改。详细来源与改动见 [SOURCES.json](SOURCES.json)、[ADAPTATION.md](ADAPTATION.md)。

## 已写方法

| 名称 | 机制 | 来源／轨道 |
|---|---|---|
| TD3 | 双reward critic、目标平滑、延迟actor | 基础控制，在线 |
| TD3_LAG | 双cost critic和PID拉格朗日 | FCSRL作者的TD3-Lag骨架，在线 |
| FCSRL_TD3_LAG | latent动力学／可行性一致表示 | ICML2024作者代码的Task JAX适配，在线 |
| FISOR | HJ可行性＋加权扩散策略 | ICLR2024作者机制的独立JAX实现，离线 |
| DIFFUSION_BC | 同扩散架构，不使用安全重加权 | 离线控制 |

FCSRL保留raw支路和64维安全latent，不是把所有信息压缩后丢弃。FISOR保留部署期64候选的minqc或显式maxq选择，不伪装为Raw D。二者均未完成作者环境/数值等价验收，不继承论文中的安全保证或性能。

文件包含数值更新、网络和Adam、TRAIN导出、episode-aware序列、三路训练、完整保存恢复、独立ID/OOD评价和配对CSV。所有运行代码在该分支内，仅需正常Python/JAX/NumPy/MetaDrive环境；不在运行时下载作者仓库。离线数据和历史模型属于实验输入，不是缺失源码。

## 1. 在线入口

进入 `ToyDrive/`，先读 `RUN_REQUIREMENTS.md`。新增入口不改变原 `run_local_fast.py` 指纹。

```bash
PY=/home/carla/ZCY/envs/zcyjax/bin/python

$PY scripts/run_risk_baselines.py prepare \
  --config risk_baselines_v1/plans/online.json \
  --out plans/risk_baselines_v1/online_01

# 不带--execute只显示计划和预算，不启动环境。
$PY scripts/run_risk_baselines.py train \
  --registration plans/risk_baselines_v1/online_01 \
  --out runs/risk_baselines_v1/online_01

# 以后由本机操作人员执行，本轮未运行。
$PY scripts/run_risk_baselines.py train \
  --registration plans/risk_baselines_v1/online_01 \
  --out runs/risk_baselines_v1/online_01 --execute
```

默认TD3/TD3_LAG/FCSRL各三个seed，16轮，每worker每轮1024步、六worker每轮6144步、1536次critic更新。每作业98304个新训练步、四次固定25场DEV。九作业训练884736步，DEV最多900000步，阶段上限1784736步。第一轮随机动作计入预算。

示例是未调优的起始预算，不保证98k足够学会新算法。TD3采用本来的延迟actor节奏，不强制改成D的MMD块。方法按阶段顺序，每阶段三路CUDA/JAX，分别八CPU和六CPU环境、.244预分配。真实显存和推理延迟需后续实测。

## 2. 离线FISOR

显式导出已有合法TRAIN轨迹，不给含DEV/TEST的整个run。示例将原C三个seed的采集数据作为固定、共享行为库：

```bash
$PY scripts/run_risk_baselines.py export-data \
  --roots runs/task_scenarios_v1/learning_20261004_v1/8107/C/updates \
          runs/task_scenarios_v1/learning_20261004_v1/8209/C/updates \
          runs/task_scenarios_v1/learning_20261004_v1/8311/C/updates \
  --manifest scenarios/task_scenarios_v1/cohort_20261004_integration/manifest.json \
  --maximum-rows 294912 \
  --out datasets/risk_baselines_v1/shared_train_v1

$PY scripts/run_risk_baselines.py prepare \
  --config risk_baselines_v1/plans/offline.json \
  --out plans/risk_baselines_v1/offline_01

$PY scripts/run_risk_baselines.py train \
  --registration plans/risk_baselines_v1/offline_01 \
  --out runs/risk_baselines_v1/offline_01 --execute
```

导出器检查TRAIN角色、原manifest物理身份、动作/事件、观测尺度、episode/time唯一性；不按成功选择，不伪造未来标签。默认文件排序前缀保留，来源及收集成本记录在dataset.json中。重复或不同数据合同会拒绝。

每离线作业100000次更新和四次固定DEV；六作业新增训练环境步0、DEV上限600000步。数据采集、产生数据的策略预训练并不免费，必须单列。不能把offline变成暗中追加在线数据的算法，也不能直接将其与含不同先验的D结果解释为完全公平的因果对照。

## 3. 初始化与成本口径

在线默认scratch，没有继承D的Flow/Q/Risk。若采用共享TRAIN行为初始化，在新计划中设置 `initialization="shared_train_bc"`、`dataset`和固定正值`bc_updates`。这使在线基线获得共同数据，不意味着网络权重与D相同。

比较时明确从头/预训练、在线/离线数据量与预训练成本。旧D已经有预训练，不能只比较后续98k就宣称所有预算相同。网络结构和执行机制不同应保留，而不是为了凑同一代码路径削弱对手。

成本定义分别为：TD3-Lag的折扣联合事件成本；FCSRL辅助的折扣max可行性；FISOR的有符号HJ值。它们都不是D的40步CDF。示例约束和PID强度属于新任务的未调优配置，不能当事故率保证。详见ADAPTATION.md。

## 4. 冻结评价

```bash
$PY scripts/run_risk_baselines.py evaluate \
  --registration plans/risk_baselines_v1/online_01 \
  --campaign runs/risk_baselines_v1/online_01 \
  --role TEST_ID --out runs/risk_baselines_v1/online_id_01 --execute

$PY scripts/run_risk_baselines.py summarize \
  --evaluation runs/risk_baselines_v1/online_id_01 \
  --out runs/risk_baselines_v1/online_id_summary_01
```

离线使用offline登记/campaign；OOD另用`--role TEST_OOD`和新目录。只取预定末轮，不按DEV挑模型。环境、五类场景、312维基础观测、0.05秒动作、1000步上限与400步时间尺度不变。训练只TRAIN，DEV固定监测，TEST统计不回填normalizer。ID是当前已知benchmark，不重新称为盲测。

默认在线三方法ID共1800场（1800000步上限），离线两方法ID共1200场（1200000步上限）。所有评价训练更新和replay写入为0。

输出metrics.csv、episodes.csv、paired.csv、conversions.csv及result.json；保留每seed/family/difficulty、安全完成/事故/超时、双方均完成时的时间差。联合事件按OR，不将碰撞和越界重复相加。`--reference-result`支持原D/C带rows的JSON，仅检查角色和配对矩阵，不能代替初始化/环境来源审计。

## 5. 保存恢复

里程碑包含参数、目标网络、优化器、normalizer、PID、JAX/NumPy随机流、实际场景游标、replay和DEV回执。严格校验seal、源码、计划与方法。

显式单模型恢复仅允许无后续交互的干净检查点边界；不会重放已花费的checkpoint后步骤并清零预算。有checkpoint后失败交互时，保留证据，另登记恢复成本，当前入口明确拒绝暗中扩大预算。恢复不是新三seed矩阵，结果标记partial_matrix。

```bash
$PY scripts/run_risk_baselines.py resume \
  --registration plans/risk_baselines_v1/online_01 \
  --checkpoint runs/risk_baselines_v1/online_01/TD3/8107/checkpoints/00000004 \
  --out runs/risk_baselines_v1/resume_TD3_8107_01 --execute
```

不自动重试，失败停止并保留日志。不要修改已封存输出或删除旧32GB数据来重新开始。

## 6. 尚未执行的验收

本轮没有测试、语法/导入运行、JAX数值、CUDA、MetaDrive或训练。首次本机运行需要验收作者方程与JAX更新、删失序列、恢复、并发和资源。代码存在并不证明复现正确；不提供虚构PASS或效果结果。具体移植差异和许可证见ADAPTATION.md、SOURCES.json、NOTICE、LICENSES/。
