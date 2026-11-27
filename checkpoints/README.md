# Pretrained Checkpoints

This directory provides compact, directly loadable pretrained checkpoints for both **MetaDrive 312-D simulation** (JAX/NumPy `.npz` archives) and **Kaiyi DBW real-vehicle deployment** (PyTorch `.pt` models).

## 1. Simulation Checkpoints (`checkpoints/simulation/`)

All simulation checkpoints share the unified 312-D MetaDrive observation space and $H=40$ ($2.0\,\mathrm{s}$ at $20\,\mathrm{Hz}$) survival horizon:

| Directory | Variant | Training Steps | Seed | Highlights (ID / OOD / Hard-OOD SSR) |
| :--- | :--- | :---: | :---: | :--- |
| [`rbflow_full_500k_s9301/`](simulation/rbflow_full_500k_s9301/) | **RBFlow (Full, Stage 2)** | `500,000` | `9301` | Full stabilization ($\mathcal{D}_{\mathrm{haz}}$, $\lambda_{\mathrm{anc}}=0.05$); 3-seed avg `100.00% / 97.78% / 92.96%` |
| [`rbflow_full_1m_s9301/`](simulation/rbflow_full_1m_s9301/) | **RBFlow (Full, 1M Budget)** | `1,000,000` | `9301` | Equal $10^6$-step comparison checkpoint; 3-seed avg `98.33% / 96.67% / 88.52%` |
| [`rbflow_base_500k_s9109/`](simulation/rbflow_base_500k_s9109/) | RBFlow (Stage 1 Base) | `500,000` | `9109` | Core Endpoint-MMD objective without hazard reservoir/anchor (`79.26%` Hard-OOD) |
| [`ablation_q_only_500k_s9109/`](simulation/ablation_q_only_500k_s9109/) | Ablation: Q-only ($\beta=0$) | `500,000` | `9109` | Omits survival risk (`52.96%` Hard-OOD) |
| [`ablation_greedy_500k_s9301/`](simulation/ablation_greedy_500k_s9301/) | Ablation: Single-action greedy | `500,000` | `9301` | Collapses soft target onto $\arg\max_i \widehat{f}_i$ (`69.26%` Hard-OOD) |
| [`ablation_wcfm_500k_s9301/`](simulation/ablation_wcfm_500k_s9301/) | Ablation: Weighted-CFM | `500,000` | `9301` | Pathwise velocity regression baseline (`48.15%` Hard-OOD, mode-averaging collapse) |

> **Baseline Reproduction**: Full source implementations and exact 3-seed protocol configurations for all 10 external baselines (`TD3`, `TD3-Lag`, `FCSRL-TD3-Lag`, `SAC`, `SAC-Lag`, `DA-SAC`, `CFM`, `SafeCFM`, `FISOR`, `Diffusion-BC`, plus `MPC` / `CBF-MPC`) are provided under [`simulation/baselines/`](../simulation/baselines/) and [`simulation/configs/`](../simulation/configs/).

## 2. Real-Vehicle Checkpoints (`checkpoints/real_vehicle_dynamic/` & `real_vehicle_static/`)

| Directory | Files | Description |
| :--- | :--- | :--- |
| [`real_vehicle_dynamic/`](real_vehicle_dynamic/) | `old_flow.pt`, `real_dynamic_risk_head.pt`, `SHA256SUMS.json` | Unified **386-D** dynamic pedestrian/cyclist Flow generator & 5-head survival ensemble ($H=40$, $4.0\,\mathrm{s}$ at $10\,\mathrm{Hz}$) deployed on the Kaiyi DBW vehicle across all 7 live closed-loop trials (Scenarios I–III). |
| [`real_vehicle_static/`](real_vehicle_static/) | `old_flow.pt`, `real_static_risk_head.pt`, `SHA256SUMS.json` | **344-D** static-corridor Flow generator & 5-head survival ensemble used for the 30-state logged LiDAR offline replay benchmark (`Haz.: 67.81% -> 1.61%`). |
