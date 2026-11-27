# 源码对应、改动与比较口径

本包是**未运行验收的 Task V1 JAX 适配**，不是作者认证的复现。没有运行测试、导入检查、JAX、MetaDrive、训练或评价。未来不能仅凭进程成功把它称为论文复现通过。

## 1. 为什么选这两个

FCSRL+TD3-Lag（ICML 2024，czp16/FCSRL）对应安全特征表示；FISOR（ICLR 2024，ZhengYinan-AIR/FISOR）对应可行性引导的扩散策略。两者有作者代码。它们是2024年的方法，不冒充2025/2026最新成果。RiskDiffuser（2026）的官方 nuPlan 轨迹规划源码也已找到，但其场景编码、未来风险教师、轨迹输出和跟踪控制接口与 Task V1 的当前二维控制不同，本包没有偷偷简化成一步动作扩散后仍沿用其名称。

## 2. FCSRL -> td3.py / networks.py

对应源文件：fcsrl/agent/td3_lag_repr.py、network/representation.py、utils/solver.py、hyper_params/TD3Repr_Lag.yaml。锁定 d882b91054d52c7a63a18a21f7db67bbbed82b63。

保留：状态编码 z_s 与递归状态动作编码 z_sa；AvgL1Norm；64维latent；带raw输入分支的actor/双reward与cost critic；四步latent动力学一致性；symlog两热点的63桶可行性预测；10步TD目标；可行性0.9折扣max递推；TD3平滑、延迟actor更新；PID拉格朗日；固定encoder与目标网络的不同软更新速度。

它不是简单把312维压成64维后丢弃原始状态：作者actor/critic仍有raw支路，本包保留。也不是重建输入的普通autoencoder。

作者当前代码先收集encoder/head/projector参数，随后又将encoder_para覆盖为self.encoder.parameters()。因此默认 train_auxiliary_heads=false 保留其实际优化范围：zs/zsa更新，feasibility head/projection/post-projection不更新。显式设true可研究修正版本，但必须另登记、另命名，不能当成未改变的官方实现。

改动：PyTorch变成纯函数JAX；训练状态/优化器/RNG显式保存；batch按episode身份构造，禁止跨episode和配额截断拼接；使用任务内真实事件cost；未知尾部的多步目标屏蔽，不把它写成安全终点。原实现的可行性尾部索引在这里用明确的末个next-state值初始化，不复制容易混淆的N-1索引。辅助损失按有效序列项归一化。normalizer使用TRAIN在线均值方差及±10裁剪，评价固定，不用TEST更新。

原Safety-Gym设置cost_limit=10、PID=(.02,.005,.01)、lambda_max=.75，不适合直接解释为Task中终止一次的0/1联合事故概率。本包示例配置PID=(1,.1,.1)、lambda_max=100、cost_limit=.05；PID读出完成TRAIN episode的折扣事件和。它们是未调优的Task参数，cost_limit不是事故率保证，不能从TEST调到有利结果。TD3_LAG/FCSRL使用完全相同约束口径。报告另存原始未折扣联合事件率。

## 3. FISOR -> fisor.py

对应作者jaxrl5/agents/fisor/fisor.py，锁定2097e8bbc96ef49183f22cb2a1b05948b5859ec0。上游本来就是JAX；本包为适配现有非Flax checkpoint/API而独立实现方程，没有下载时依赖另一个仓库，也没有复制无明确仓库许可的上游文件。

保留：reward twin-min expectile/IQL评价；cost twin-max与反向expectile；HJ递推；可行状态的reward-advantage权重；不可行状态的cost-advantage权重；加权DDPM噪声预测；actor EMA；VP离散扩散；64候选minqc（或另行配置maxq）的作者执行选择。安全cost映射到+1，非事件到-1。这个有符号HJ值不是D的两秒事故概率。

实现差异：本包使用作者支持的MLP架构，不实现可选resnet、DPM-Solver或dropout；学习率为登记的常数而非默认cosine衰减；两个actor更新在同一batch使用独立噪声，而不是上游把大batch分两半；Adam替代零weight-decay AdamW；观测只在固定TRAIN数据上归一化；未知删失尾部从critic损失屏蔽。DDPM动作空间[-1,1]与环境一致，不使用D的tanh-ODE策略。

FISOR为离线方法，正式学习只读取已封存TRAIN转移。不能为了与D表面相同而偷偷加入在线采集，也不能将历史数据的收集成本说成零。DIFFUSION_BC为同扩散架构的控制，actor权重固定1、执行单个样本；为了复用数值接口，评价器仍更新但不影响其actor或动作选择。

## 4. 相同场景不等于所有条件已匹配

保持TaskRoadEnv、原场景manifest、312维可观察输入、动作[steering,throttle/brake]、0.05秒控制周期、1000步episode和400步时间特征尺度。没有改变NPC、事件定义、奖励、TEST_ID/OOD划分，没有引入额外感知特权或原生未来脚本输入。

在线示例从头初始化，有一轮随机动作采集计入98304总训练步；TD3/FCSRL按各自算法每两次更新一次actor，不强制对齐D的64个MMD块。所有基线保留自己的优化方式，记录实际梯度量和推理延迟。

历史D含旧任务预训练，不可能将这些权重直接塞进不同结构的actor。因此初始公平性尚未自动成立：从头预算曲线、共同TRAIN行为预训练、或计入D基础成本后比较，都须明确。shared_train_bc模式给所有在线基线同一个合法TRAIN数据集做固定步BC，不能宣称这与D的原权重相同。主要论文表格不得将离线/在线、预训练/从头等未经匹配的口径混成唯一排名。

## 5. 后续验收（本轮未执行）

先做原论文标量目标与JAX实现的数值核对、完整checkpoint恢复、三路GPU六环境短测及真实成本检查；随后使用固定预算、独立训练seed、同一场景实例进行运行。保留低完成、超时、失败、配置差异，不预设新方法一定弱于D。输入数据角色和原作者来源可复查，不把测试通过当作方法优势。
