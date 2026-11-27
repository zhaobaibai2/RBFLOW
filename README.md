<div align="center">

# Risk-Balanced Flow-Matching Control for Autonomous Vehicles Under Compound Traffic Conflicts

**Zhiqiang Zuo**<sup>†</sup>, **Chongyang Zhao**, **Zheng Li**, **Yijing Wang**, **Haoyu Wang**, and **Peng Li**  
*Tianjin University*

[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive%20HD%20Videos-2B4C7E?style=flat-square&logo=githubpages)](https://zhaobaibai2.github.io/RBFLOW/)
[![Real-Vehicle Data](https://img.shields.io/badge/Real--Vehicle%20Data-7%20Live%20Trials%20(1%2C941%20fr.)-0D8A74?style=flat-square)](real_vehicle/data/)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Sim%20%2B%20Kaiyi%20DBW-D64538?style=flat-square)](checkpoints/)
[![Onboard Runtime](https://img.shields.io/badge/Jetson%20Orin-10.0%20Hz%20(58.6%20ms%20CUDA%20Graph)-1E3A5F?style=flat-square)](#5-jetson-orin-embedded-runtime-profiling)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)](LICENSE)

</div>

> **Official code, pretrained checkpoints, real-vehicle trial datasets, overhead demonstration videos, and extended supplementary visualizations** for **RBFlow (Risk-Balanced Flow Policy Improvement)**.  
> RBFlow distills calibrated multi-horizon survival risk into continuous multimodal action flows via **frozen-continuation censored survival learning**, **hazard-preserving dual replay**, **KL-regularized soft target construction**, and **constrained Endpoint-MMD projection**—enabling shield-free multimodal avoidance (bypassing, yielding, and mid-maneuver abort-and-resume recovery) at **10.0 Hz** on an onboard NVIDIA Jetson Orin drive-by-wire vehicle.

---

## 1. Real-Vehicle Closed-Loop Demonstration Videos (Kaiyi DBW, 10.0 Hz)

All three real-world campus trials below run the **exact same unified Mode B RBFlow controller** ($\beta=18$, $N=64$, $16$-step Endpoint-MMD inside a **58.6 ms Static CUDA Graph**) driving a **10.0 Hz pure-tracking MPC** over CAN with **all CBF, obstacle-avoidance, and centerline-pullback shields disabled**.

> **Interactive HD Video Gallery**: Open the [**Project Page (Native HTML5 Players)**](https://zhaobaibai2.github.io/RBFLOW/) or click the **`▶ Watch Full MP4`** buttons below each auto-playing preview.

<table>
  <thead>
    <tr>
      <th width="33%">Scenario I: Static Obstacle Bypass</th>
      <th width="33%">Scenario II: Dynamic Pedestrian Crossing</th>
      <th width="33%">Scenario III: Compound Pedestrian + Cyclist</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <a href="assets/videos/scenario1_static_bypass.mp4">
          <img src="assets/videos/scenario1_static_bypass.gif" alt="Scenario I: Static Obstacle Bypass" width="100%"/>
        </a><br/>
        <b>Trial I-1* (<code>195905_live_VOFLLW</code>)</b><br/>
        Zero-intervention left bypass &amp; lane return<br/>
        <code>d_min = 1.98 m</code> &bull; <code>R_T: 0.882 &rarr; 0.033</code> &bull; <code>MMD&sup2; &minus;75.2%</code><br/><br/>
        <a href="assets/videos/scenario1_static_bypass.mp4"><b>&#9654; Watch Full HD MP4 (H.264)</b></a>
      </td>
      <td align="center">
        <a href="assets/videos/scenario2_dynamic_crossing.mp4">
          <img src="assets/videos/scenario2_dynamic_crossing.gif" alt="Scenario II: Dynamic Pedestrian Crossing" width="100%"/>
        </a><br/>
        <b>Trial II-1* (<code>204114_live_bOuxrc</code>)</b><br/>
        Smooth in-lane yield brake &amp; cruise resumption<br/>
        <code>d_min = 2.63 m</code> &bull; <code>R_T: 0.681 &rarr; 0.059</code> &bull; <code>MMD&sup2; &minus;75.2%</code><br/><br/>
        <a href="assets/videos/scenario2_dynamic_crossing.mp4"><b>&#9654; Watch Full HD MP4 (H.264)</b></a>
      </td>
      <td align="center">
        <a href="assets/videos/scenario3_compound_cyclist.mp4">
          <img src="assets/videos/scenario3_compound_cyclist.gif" alt="Scenario III: Compound Pedestrian + Cyclist" width="100%"/>
        </a><br/>
        <b>Trial III-1* (<code>203858_live_gM0Cva</code>)</b><br/>
        Mid-bypass abort to full E-stop (<code>0.00 m/s</code>) &amp; recovery<br/>
        <code>d_min = 1.60 m</code> &bull; <code>R_T: 0.948 &rarr; 0.074</code> &bull; <code>MMD&sup2; &minus;84.1%</code><br/><br/>
        <a href="assets/videos/scenario3_compound_cyclist.mp4"><b>&#9654; Watch Full HD MP4 (H.264)</b></a>
      </td>
    </tr>
  </tbody>
</table>

### Stroboscopic Overhead Trajectories & Synchronized DBW Telemetry

<div align="center">
  <img src="assets/figures/fig08_real_dynamic_photos.png" alt="Stroboscopic overhead photos of Scenarios I-III" width="94%"/>
  <p><em>Stroboscopic overhead photographs of Scenarios I–III synchronized at <code>Start</code> and key instants <code>t1–t4</code>.</em></p>
</div>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/figures/fig09_real_dynamic_control.png" alt="DBW Speed, Throttle/Brake, Steering Control" width="100%"/><br/>
      <em>Synchronized DBW control responses: speed, throttle/brake, and steering-wheel angle (crimson band marks cyclist E-stop in Scenario III).</em>
    </td>
    <td width="50%" align="center">
      <img src="assets/figures/fig10_real_dynamic_risk_mmd.png" alt="Spatial path, clearance, survival risk, and online MMD2" width="100%"/><br/>
      <em>Closed-loop lateral path <code>y</code>, minimum clearance <code>d_min</code>, survival risk <code>R_T</code> (Old dotted vs. RBFlow solid), and online <code>MMD&sup2;</code> contraction.</em>
    </td>
  </tr>
</table>

### Complete 7-Run Real-Vehicle Closed-Loop Trial Results (All Raw Data Included in [`real_vehicle/data/`](real_vehicle/data/))

> All 7 individual live runs (1,941 synchronized frames, 277.97 m total closed-loop autonomous distance, **7/7 safe with 0 interventions and 0 fallbacks**) are archived with `telemetry.csv`, `run_config.json`, and full `frames.jsonl.gz` (including 386-D LiDAR corridor scans, tracked VRU kinematics, 64 candidates, soft targets, and Flow particle clouds) under [`real_vehicle/data/`](real_vehicle/data/).

| Scenario | Trial | Run Directory | Dist. (m) | Min $v$ (m/s) | Peak $y$ (m) | Max Brk. (%) | $d_{\min}$ (m) | $\widehat{R}_{\mathrm{T}}$ (Old $\to$ Ours) | $\mathrm{MMD}^2$ Drop | Outcome |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **I: Static Bypass** | **I-1\*** | [`195905_live_VOFLLW`](real_vehicle/data/20261126_195905_live_VOFLLW/) | 47.06 | 1.00 | +1.49 | 30 | 1.98 | $0.882 \to \mathbf{0.033}$ | $-75.2\%$ | **Zero-interv. bypass** |
| **I: Static Bypass** | I-2 | [`194542_live_ukcf7D`](real_vehicle/data/20261126_194542_live_ukcf7D/) | 57.04 | 0.64 | +1.82 | 44 | 1.30 | $0.890 \to \mathbf{0.054}$ | $-75.1\%$ | **Zero-interv. bypass** |
| **I: Static Bypass** | I-3 | [`202731_live_GfJhh5`](real_vehicle/data/20261126_202731_live_GfJhh5/) | 33.91 | 0.11 | +1.53 | 39 | 2.58 | $0.816 \to \mathbf{0.017}$ | $-72.0\%$ | **Zero-interv. bypass** |
| **II: Dyn. Crossing** | **II-1\*** | [`204114_live_bOuxrc`](real_vehicle/data/20261126_204114_live_bOuxrc/) | 44.08 | 0.28 | +0.30 | 44 | 2.63 | $0.681 \to \mathbf{0.059}$ | $-75.2\%$ | **In-lane yield** |
| **II: Dyn. Crossing** | II-2 | [`202948_live_WH85dE`](real_vehicle/data/20261126_202948_live_WH85dE/) | 37.30 | 0.00 | +0.09 | 51 | 3.37 | $0.786 \to \mathbf{0.037}$ | $-82.1\%$ | **Full yield stop** |
| **III: Compound+Cyc.** | **III-1\*** | [`203858_live_gM0Cva`](real_vehicle/data/20261126_203858_live_gM0Cva/) | 45.48 | 0.00 | +1.13 | 40 | 1.60 | $0.948 \to \mathbf{0.074}$ | $-84.1\%$ | **E-stop & bypass** |
| **III: Compound+Cyc.** | III-2 | [`203151_live_xJHRxR`](real_vehicle/data/20261126_203151_live_xJHRxR/) | 33.10 | 0.00 | +2.46 | 49 | 2.81 | $0.940 \to \mathbf{0.089}$ | $-80.4\%$ | **E-stop & bypass** |
| **Pooled (7 runs, 1,941 fr.)** | — | [`trials_index.json`](real_vehicle/data/trials_index.json) | **277.97** | 0.00 | +2.46 | 51 | $\ge 1.30$ | $0.871 \to \mathbf{0.053}$ | **$-78.0\%$** | **7/7 safe (0 fallbacks)** |

---

## 2. Method Overview & Architecture

<div align="center">
  <img src="assets/figures/fig01_rbflow_framework.png" alt="RBFlow Architecture" width="100%"/>
</div>

RBFlow decouples safety-critical continuous control into three theoretically grounded modules inside each update block $k \to k+1$ (with continuation policy frozen at $\pi_k$) and deploys cleanly in two shield-free modes:

- **(a) Frozen-Continuation Survival Learning**: A $M$-head randomized-prior discrete survival ensemble learns monotone $H$-step first-hazard CDFs $\widehat{F}_h(\bm{x}, \bm{a})$ from right-censored one-step transitions via an undiscounted Bellman recursion under frozen $\pi_k$. Partitioned dual replay $\mathcal{D} = \mathcal{D}_{\mathrm{rec}} \cup \mathcal{D}_{\mathrm{haz}}$ ($p_{\mathrm{haz}}=0.20$) preserves unsafe episodes against boundary forgetting as online collisions approach zero, bounding survival error $\varepsilon_F \le \min\{1, H\varepsilon_{\mathrm{B}}\}$ (Prop. 1).
- **(b) Risk-Aware Soft Target Construction**: Twin critics $\widehat{Q}$ and terminal risk $\widehat{R}_{\mathrm{T}} = \widehat{F}_H$ score $N=64$ candidate actions from $\pi_k$ via $\widehat{f}_i = \widehat{Q} - \beta \widehat{R}_{\mathrm{T}}$ and solve a KL-regularized reweighting over the $N$-simplex to form multimodal soft target $P_{\bm{x},N}^{\star}$, guaranteeing non-negative candidate gain $\widehat{G}(\bm{x}) \ge 0$.
- **(c) Constrained Flow Endpoint Projection**: Instead of pathwise weighted velocity regression (W-CFM), which averages crossing linear paths between disjoint safe modes into hazardous inter-mode collisions, RBFlow projects $P_{\bm{x},N}^{\star}$ directly onto ODE Flow endpoints via multi-bandwidth **Endpoint-MMD** regularized by a same-noise trust region $D_{\bm{x}}(\bm{\theta}, \bm{\theta}_k) \le \rho$ and anchor $\lambda_{\mathrm{anc}}$, controlling projection mismatch $\delta_{\mathrm{proj}}$ and continuation shift $d_\pi$ (Thm. 1).
- **(d) Shield-Free Dual-Mode Deployment**: **Mode A** executes single-pass direct Flow sampling $G_{\bm{\theta}}(\bm{x}, \bm{z}_0)$ with zero online filters; **Mode B** performs $10.0\,\mathrm{Hz}$ onboard adaptation on Jetson Orin inside a single **58.6 ms Static CUDA Graph** using UCB survival risk $\widehat{F}_{40} + 2\widehat{\sigma}_{40}$ and 16-step Endpoint-MMD feeding a shield-free 10 Hz MPC over CAN.

---

## 3. Simulation Benchmarks & Extended Supplementary Visualizations

> In addition to all core figures from the IEEE TIE manuscript, this section also includes **supplementary figures and tables trimmed for the 10-page journal budget** (Stage 1 vs. Stage 2 ablation chart, multi-horizon PR/reliability curves, 30-state static real-vehicle conflict table & trajectory breakdown, and Jetson Orin per-module compute profiling).

### 3.1 Main Closed-Loop Comparison (MetaDrive 312-D, Equal $10^6$-Step Budget, 3 Seeds)

| Method ($10^6$-Step Budget) | ID SSR↑ (480 ep.) | ID UR↓ | Standard OOD SSR↑ (90 ep.) | Standard OOD UR↓ | **Unseen Hard-OOD SSR↑ (270 ep.)** | **Hard-OOD UR↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RBFlow (Mode A, 500k)** | **100.00 ± 0.00** | **0.00 ± 0.00** | **97.78 ± 1.92** | **0.00 ± 0.00** | **92.96 ± 11.24** | **7.04 ± 11.24** |
| **RBFlow (Mode A, 1M)** | 98.33 ± 1.57 | 1.67 ± 1.57 | 96.67 ± 5.77 | 3.33 ± 5.77 | **88.52 ± 10.68** | **11.48 ± 10.68** |
| DA-SAC | 96.88 ± 1.65 | 3.12 ± 1.65 | 76.67 ± 0.00 | 23.33 ± 0.00 | 67.78 ± 2.94 | 32.22 ± 2.94 |
| CFM | 93.54 ± 7.96 | 6.46 ± 7.96 | 72.22 ± 1.92 | 27.78 ± 1.92 | 64.81 ± 4.49 | 35.19 ± 4.49 |
| SafeCFM | 98.54 ± 0.95 | 1.46 ± 0.95 | 78.89 ± 1.92 | 21.11 ± 1.92 | 60.00 ± 13.52 | 40.00 ± 13.52 |
| SAC | 94.79 ± 3.21 | 5.21 ± 3.21 | 75.56 ± 1.92 | 24.44 ± 1.92 | 54.81 ± 23.42 | 45.19 ± 23.42 |
| SAC-Lag | 83.75 ± 11.92 | 16.25 ± 11.92 | 68.89 ± 5.09 | 31.11 ± 5.09 | 48.89 ± 8.68 | 51.11 ± 8.68 |
| TD3 | 92.92 ± 6.56 | 7.08 ± 6.56 | 97.78 ± 1.92 | 2.22 ± 1.92 | 48.15 ± 34.86 | 51.85 ± 34.86 |
| TD3-Lag | 98.54 ± 0.36 | 1.04 ± 0.36 | 96.67 ± 5.77 | 3.33 ± 5.77 | 33.70 ± 29.53 | 64.07 ± 29.70 |
| FCSRL–TD3-Lag | 94.79 ± 5.32 | 5.21 ± 5.32 | 77.78 ± 13.47 | 22.22 ± 13.47 | 28.52 ± 6.51 | 71.48 ± 6.51 |
| FISOR (Offline) | 93.75 ± 1.65 | 4.17 ± 3.44 | 92.22 ± 6.94 | 3.33 ± 5.77 | 25.93 ± 11.18 | 72.59 ± 12.24 |
| Diffusion-BC (Offline) | 98.96 ± 1.30 | 1.04 ± 1.30 | 92.22 ± 3.85 | 5.56 ± 1.92 | 18.15 ± 8.91 | 81.48 ± 8.98 |

#### Cut-In OOD–ID Shift & Compound Hard-OOD Subfamily Breakdown (%)

| Method ($10^6$ steps) | Cut-in ID | Cut-in OOD | OOD $-$ ID Shift (pp) | **CutBrk** (Tight Cut-in + Hard Brake) | **DblDip** (Double E-Stop) | **SurpStp** (Abrupt Leader Halt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RBFlow (Ours, 1M)** | **99.2** | 96.7 | **−2.5** | **94.4** | 73.3 *(86.7 @ 500k)* | **97.8** *(100.0 @ 500k)* |
| TD3 | 97.5 | **100.0** | +2.5 | 53.3 | 48.9 | 42.2 |
| TD3-Lag | 98.3 | 96.7 | −1.7 | 32.2 | 40.0 | 28.9 |
| FCSRL–TD3-Lag | 96.7 | 90.0 | −6.7 | 34.4 | 31.1 | 20.0 |
| DA-SAC | 87.5 | 30.0 | −57.5 | 8.9 | **96.7** | **97.8** |
| SAC | 90.0 | 46.7 | −43.3 | 7.8 | 90.0 | 66.7 |
| SAC-Lag | 69.2 | 40.0 | −29.2 | 13.3 | 62.2 | 71.1 |
| CFM | 90.8 | 33.3 | −57.5 | 17.8 | 85.6 | 91.1 |
| SafeCFM | 94.2 | 36.7 | −57.5 | 11.1 | 82.2 | 86.7 |
| FISOR (Offline) | 95.8 | 90.0 | −5.8 | 22.2 | 11.1 | 44.4 |
| Diffusion-BC (Offline) | **99.2** | 83.3 | −15.8 | 11.1 | 8.9 | 34.4 |

<div align="center">
  <img src="assets/figures/fig02_learning_curves.png" alt="Online learning curves across 1M steps" width="54%"/>
  <p><em>Online episode-return curves across 1M environment steps (3-seed mean &plusmn; 1&sigma; on DEV). RBFlow converges rapidly within 1.5–2.0 &times; 10<sup>5</sup> steps with minimal cross-seed variance.</em></p>
</div>

---

### 3.2 Two-Stage Ablation Study (Shared Step-0 Initializations)

| Stage & Variant | Buffer / Reg. | ID SSR↑ (%) | Standard OOD SSR↑ (%) | **Unseen Hard-OOD SSR↑ (%)** | **Hard-OOD UR↓ (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Stage 1:* **RBFlow (Base, E-MMD)** | 100k FIFO / none | **96.04 ± 4.16** | **91.11 ± 3.85** | **79.26 ± 21.73** | **20.74 ± 21.73** |
| *Stage 1:* Single-action greedy | 100k FIFO / none | 95.62 ± 4.38 | 90.00 ± 5.77 | 69.26 ± 15.57 | 30.74 ± 15.57 |
| *Stage 1:* Q-only ($\beta = 0$) | 100k FIFO / none | 74.38 ± 22.19 | 62.22 ± 30.97 | 52.96 ± 34.00 | 47.04 ± 34.00 |
| *Stage 1:* Weighted-CFM (W-CFM) | 100k FIFO / none | 95.42 ± 6.88 | 90.00 ± 12.02 | 48.15 ± 25.83 | 51.85 ± 25.83 |
| *Stage 1:* Risk–action mismatch | 100k FIFO / none | 74.17 ± 21.83 | 52.22 ± 38.63 | 22.59 ± 19.57 | 77.41 ± 19.57 |
| *Stage 2:* **RBFlow (Full, 500k)** | **200k + $\mathcal{D}_{\mathrm{haz}}$ + $\lambda_{\mathrm{anc}}$** | **100.00 ± 0.00** | **97.78 ± 1.92** | **92.96 ± 11.24** | **7.04 ± 11.24** |
| *Stage 2:* RBFlow (Full, 1M) | 200k + $\mathcal{D}_{\mathrm{haz}}$ + $\lambda_{\mathrm{anc}}$ | 98.33 ± 1.57 | 96.67 ± 5.77 | 88.52 ± 10.68 | 11.48 ± 10.68 |

<div align="center">
  <img src="assets/figures/fig03_ablation_stage1_stage2.png" alt="Two-stage ablation Hard-OOD SSR and DEV curves" width="82%"/>
  <p><em><b>[Supplementary Figure]</b> Two-stage ablation from identical Step-0 initializations: (a) Hard-OOD SSR (&plusmn;1&sigma;) isolating Endpoint-MMD (+31.11 pp over W-CFM) and Stage 2 Hazard Reservoir + Anchor (+13.70 pp), and (b) DEV learning trajectories (0–500k steps).</em></p>
</div>

---

### 3.3 Stage-by-Stage Mechanism Verification

#### Multi-Horizon Survival Risk Calibration Across 22,500 Branches (900 Parent Clusters)

| Method | 1.0 s AUROC↑ | 1.0 s AUPRC↑ | 1.5 s AUROC↑ | 1.5 s AUPRC↑ | 2.0 s AUROC↑ | 2.0 s AUPRC↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RBFlow Survival (Calibrated)** | **0.9694** `[0.963, 0.976]` | **0.9319** `[0.916, 0.947]` | **0.9552** `[0.947, 0.963]` | **0.9195** `[0.900, 0.936]` | **0.9292** `[0.918, 0.941]` | **0.8971** `[0.876, 0.915]` |
| RAC | 0.8542 `[0.833, 0.877]` | 0.6419 `[0.590, 0.692]` | 0.7642 `[0.735, 0.790]` | 0.5161 `[0.468, 0.577]` | 0.6778 `[0.649, 0.703]` | 0.4575 `[0.415, 0.504]` |
| THW | 0.7557 `[0.725, 0.787]` | 0.5348 `[0.490, 0.581]` | 0.7330 `[0.700, 0.764]` | 0.5511 `[0.500, 0.603]` | 0.7016 `[0.669, 0.728]` | 0.5517 `[0.508, 0.593]` |
| TTC | 0.7214 `[0.685, 0.757]` | 0.4975 `[0.453, 0.547]` | 0.6971 `[0.661, 0.731]` | 0.5151 `[0.466, 0.567]` | 0.6628 `[0.633, 0.691]` | 0.5153 `[0.475, 0.557]` |
| Potential Field (PF) | 0.6422 `[0.612, 0.670]` | 0.3468 `[0.312, 0.385]` | 0.6291 `[0.602, 0.659]` | 0.3772 `[0.342, 0.417]` | 0.6003 `[0.577, 0.626]` | 0.3943 `[0.362, 0.428]` |

- **Calibration of Ours**: `1.0 s` ($\mathrm{ECE}=0.0112$, $\mathrm{Brier}=0.0605$) &bull; `1.5 s` ($\mathrm{ECE}=0.0199$, $\mathrm{Brier}=0.0744$) &bull; `2.0 s` ($\mathrm{ECE}=0.0197$, $\mathrm{Brier}=0.0946$).

<div align="center">
  <img src="assets/figures/fig04_risk_calibration.png" alt="Multi-horizon PR curves, reliability diagrams, and scenario-horizon AUROC" width="84%"/>
  <p><em><b>[Supplementary Figure]</b> Multi-horizon risk evaluation across 22,500 branches: (a) Precision–Recall curves, (b) reliability diagrams (ECE &lt; 0.020), and (c) scenario–horizon AUROC.</em></p>
</div>

<div align="center">
  <img src="assets/figures/fig05_micro_case_study.png" alt="Microscopic case studies on Cut-in and Pedestrian-Curb conflict" width="84%"/>
  <p><em>Microscopic case study comparing calibrated survival predictions (&plusmn;1&sigma;) against empirical ground-truth rollouts on (a, b) high-speed cut-in and (c, d) pedestrian–curb conflict.</em></p>
</div>

#### Candidate Reweighting & Multi-Block Endpoint-MMD vs. W-CFM Transport

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/figures/fig06_candidate_reallocation.png" alt="64-candidate hazard and KL soft target reallocation" width="100%"/><br/>
      <em>Candidate reallocation at intermediate <code>&pi;_k</code>: RBFlow concentrates <b>38.3%</b> of conflict-state target mass into the safest hazard quartile without degrading expected <code>Q</code>.</em>
    </td>
    <td width="50%" align="center">
      <img src="assets/figures/fig07_sw1_multiblock_transfer.png" alt="Multi-block SW1 transfer Endpoint-MMD vs W-CFM" width="100%"/><br/>
      <em>Multi-block SW1 transfer: Endpoint-MMD monotonically contracts SW1 (over 41% lower than W-CFM), whereas W-CFM diverges on 6/6 tasks (+60.8%–71.1% SW1 inflation).</em>
    </td>
  </tr>
</table>

---

### 3.4 Real-Vehicle Static Conflict Offline Replay (30 Logged LiDAR States, $\beta=20$)

| Layer | Method | Mean $\widehat{R}_{\mathrm{T}}$↓ | 4.0 s Hazard (%)↓ | Safe-Q25↑ / SW1↓ | $\mathrm{MMD}^2$↓ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Candidate | Uniform | 0.7075 | 63.85 | 40.00% | — |
| Candidate | Q-only | 0.9458 | 92.15 | 20.49% | — |
| Candidate | Mismatch | 0.9522 | 91.56 | 20.19% | — |
| **Candidate** | **RBFlow ($P_{\bm{x},64}^{\star}$)** | **0.1059** | **0.00** | **86.26%** | — |
| Generator (4,096 samples/state) | Old Flow ($\beta = 0$) | 0.7385 | 67.81 | 0.5643 | 0.4132 |
| Generator (4,096 samples/state) | Weighted-CFM | 0.2253 | 8.71 | 0.2113 | 0.0997 |
| **Generator (4,096 samples/state)** | **RBFlow (Endpoint-MMD)** | **0.1031** | **1.61** | **0.1273** | **0.0332** |

<div align="center">
  <img src="assets/figures/fig11_real_static_analysis.png" alt="Real-vehicle static obstacle closed-loop and action distribution shift" width="88%"/>
  <p><em><b>[Supplementary Figure]</b> Physical static-obstacle conflict analysis on Kaiyi: (a) Old Flow brake takeover vs. zero-intervention RBFlow bypass, (b) 4.0 s survival curves across maneuver probes, and (c) continuous Flow action shift (SW1: <code>0.440 &rarr; 0.122</code>, MMD&sup2;: <code>0.253 &rarr; 0.009</code>).</em></p>
</div>

---

### 3.5 Jetson Orin Embedded Runtime Profiling ($N=64$, 16-Step Endpoint-MMD)

| Execution Mode on NVIDIA Jetson Orin | Median (ms) | P95 (ms) | Control Rate (Hz) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| Mode B: ARM CPU (shadow) | 2,041.9 | 3,126.0 | 0.46 | 1.0× |
| Mode B: PyTorch GPU Eager (shadow) | 930.7 | 1,040.5 | 1.03 | 2.2× |
| **Mode B: Static CUDA Graphs (Live Closed-Loop)** | **58.6** | **76.6** | **10.00** | **34.8×** |
| Mode A: Direct Flow (reference) | 39.8–46.5 | 66.8 | 9.10–9.95 | — |

<div align="center">
  <img src="assets/figures/fig12_jetson_orin_runtime.png" alt="Jetson Orin latency and per-module CUDA Graph breakdown" width="54%"/>
  <p><em><b>[Supplementary Figure]</b> Onboard Jetson Orin latency profiling and per-module compute breakdown showing how capturing the 16-step Endpoint-MMD loop + 5-head survival evaluation into one Static CUDA Graph eliminates ~18,000 eager kernel launches and host–device sync stalls with exact numerical parity.</em></p>
</div>

---

## 4. Repository Structure & Key Code Walkthrough

```text
RBFLOW/
├── assets/
│   ├── videos/                        # Inline auto-playing GIFs + 720p H.264 MP4s (Scenarios I–III)
│   └── figures/                       # All 12 high-DPI figures (600-DPI Fig. 1 + bonus supplementary plots)
├── docs/index.html                    # Interactive GitHub Pages HTML5 video gallery
├── checkpoints/                       # Directly loadable pretrained weights (Sim .npz + Real-Car .pt)
│   ├── simulation/                    #   RBFlow Full (500k & 1M), Stage-1 Base, Q-only, Greedy, W-CFM
│   ├── real_vehicle_dynamic/          #   Kaiyi 386-D unified dynamic old_flow.pt & 5-head survival ensemble
│   └── real_vehicle_static/           #   Kaiyi 344-D static corridor old_flow.pt & 5-head survival ensemble
├── simulation/
│   ├── rbflow/
│   │   ├── toydrive/                  #   Core RBFlow JAX kernels (survival Bellman, dual replay, KL target, Endpoint-MMD, RK4 ODE Flow)
│   │   ├── task_scenarios_v1/         #   Unified 312-D MetaDrive ID, Standard OOD & Hard-OOD (CutBrk, DblDip, SurpStp) environments
│   │   └── configs/                   #   Locked hyperparameters & experiment configs
│   ├── baselines/
│   │   ├── risk_baselines_v1/         #   Reproduced TD3, TD3-Lag, FCSRL–TD3-Lag, FISOR, Diffusion-BC
│   │   └── native_jax_and_rule/       #   Reproduced SAC, SAC-Lag, DA-SAC, CFM, SafeCFM, MPC & CBF-MPC
│   ├── risk_eval/                     #   22,500-branch multi-horizon AUROC/AUPRC/ECE calibration & RAC/TTC/THW/PF evaluators
│   └── scripts/                       #   Unified training, Hard-OOD eval, mechanism audits & publication figure builders
├── real_vehicle/
│   ├── dynamic_1125/                  #   Onboard Jetson Orin 10.0 Hz ROS 2 stack (Static CUDA Graph, VRU tracker, pure-track MPC config)
│   ├── static_offline_kit/            #   30-state logged LiDAR static conflict verification kit
│   └── data/                          #   ALL 7 live Kaiyi closed-loop field trial datasets (telemetry.csv + frames.jsonl.gz + metadata)
└── results/                           # Audited JSON & CSV tables backing every reported number in the manuscript
```

### Key Code Entry Points

| Component | Key File(s) | What It Implements |
| :--- | :--- | :--- |
| **Core RBFlow Algorithm (JAX)** | [`simulation/rbflow/toydrive/kernels.py`](simulation/rbflow/toydrive/kernels.py), [`step_train.py`](simulation/rbflow/toydrive/step_train.py), [`transitions.py`](simulation/rbflow/toydrive/transitions.py) | Censored $H$-step survival Bellman updates, randomized-prior $M$-head ensemble, partitioned hazard reservoir $\mathcal{D}_{\mathrm{rec}} \cup \mathcal{D}_{\mathrm{haz}}$, KL soft target $P_{\bm{x},N}^{\star}$, multi-bandwidth Endpoint-MMD + same-noise trust region, and 32-step RK4 ODE Flow generator. |
| **Compound-Hazard Benchmark** | [`simulation/rbflow/task_scenarios_v1/environment.py`](simulation/rbflow/task_scenarios_v1/environment.py) | Unified 312-D MetaDrive wrapper implementing ID, Standard OOD, and zero-shot Hard-OOD (`CutBrk`, `DblDip`, `SurpStp`) scenarios. |
| **Reproduced Baselines (10+)** | [`simulation/baselines/risk_baselines_v1/`](simulation/baselines/risk_baselines_v1/), [`simulation/baselines/native_jax_and_rule/`](simulation/baselines/native_jax_and_rule/) | Complete implementations of TD3, TD3-Lag, FCSRL–TD3-Lag, FISOR, Diffusion-BC, SAC, SAC-Lag, DA-SAC, CFM, SafeCFM, and rule-based MPC/CBF-MPC under shared 312-D protocols. |
| **Onboard Static CUDA Graph** | [`real_vehicle/dynamic_1125/models_dynamic.py`](real_vehicle/dynamic_1125/models_dynamic.py) | Single-graph `CudaFullRBFlowGraph` fusing $N=64$ Flow ODE rollouts, 5-head UCB survival evaluation ($\widehat{F}_{40}+2\widehat{\sigma}_{40}$), cached Gram kernel, and 16-step Endpoint-MMD Adam (`58.6 ms` median end-to-end on Jetson Orin). |
| **ROS 2 Live & Shadow Node** | [`real_vehicle/dynamic_1125/ros2_rbflow_dynamic_node.py`](real_vehicle/dynamic_1125/ros2_rbflow_dynamic_node.py), [`tracker.py`](real_vehicle/dynamic_1125/tracker.py) | Live 10.0 Hz closed-loop ROS 2 controller with CPA VRU tracker, asynchronous JSONL/CSV logger, and pure-tracking MPC interface ([`mpc_rbflow_pure_track_1125.yaml`](real_vehicle/dynamic_1125/mpc_rbflow_pure_track_1125.yaml)). |

---

## 5. Quick Start & Reproduction

### Installation

```bash
git clone https://github.com/zhaobaibai2/RBFLOW.git
cd RBFLOW
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### A. Simulation Training & Hard-OOD Evaluation (MetaDrive 312-D)

```bash
# Train unified RBFlow (Stage 2 Full: hazard reservoir p_haz=0.20 + endpoint anchor lambda_anc=0.05)
python simulation/scripts/unified_train.py \
  --variant rbflow --seed 9301 --total-steps 500000

# Evaluate pretrained RBFlow & ablation checkpoints on the Unseen Hard-OOD benchmark (270 episodes)
python simulation/scripts/eval_hard_ood_all_methods.py --only ours

# Run 22,500-branch multi-horizon survival calibration audit (Table IV)
python simulation/scripts/eval_risk_head_and_p2.py
```

### B. Real-Vehicle Offline Verification & Field Data Analysis

```bash
# Verify real-vehicle dynamic closed-loop scenarios (Scenarios I–III) with pretrained Kaiyi weights
python real_vehicle/dynamic_1125/verify_dynamic_scenarios.py \
  --risk-ckpt checkpoints/real_vehicle_dynamic/real_dynamic_risk_head.pt \
  --flow-ckpt checkpoints/real_vehicle_dynamic/old_flow.pt

# Verify 30-state logged LiDAR static conflict benchmark (Table V)
python real_vehicle/static_offline_kit/verify_offline_replay.py \
  --risk-ckpt checkpoints/real_vehicle_static/real_static_risk_head.pt \
  --flow-ckpt checkpoints/real_vehicle_static/old_flow.pt

# Inspect any of the 7 real-vehicle field trial datasets in Python
python -c "
import gzip, json, pandas as pd
df = pd.read_csv('real_vehicle/data/20261126_203858_live_gM0Cva/telemetry.csv')
print('Scenario III-1* telemetry rows:', len(df), '| min d_min:', df['d_min_m'].min())
with gzip.open('real_vehicle/data/20261126_203858_live_gM0Cva/frames.jsonl.gz', 'rt') as f:
    fr = json.loads(f.readline())
print('Logged keys per frame:', sorted(fr.keys()))
"
```

### C. Onboard Jetson Orin ROS 2 Deployment (Shadow / Live Closed-Loop)

See [`real_vehicle/dynamic_1125/README_DEPLOY_1125.md`](real_vehicle/dynamic_1125/README_DEPLOY_1125.md) for the complete field safety checklist, preflight diagnostics, and live launch commands:

```bash
# Shadow-mode validation (never actuates DBW vehicle)
bash real_vehicle/dynamic_1125/run_real_rbflow_1125.sh --shadow

# Live closed-loop deployment (10.0 Hz Static CUDA Graph -> shield-free 10 Hz MPC)
bash real_vehicle/dynamic_1125/run_real_rbflow_1125.sh --live
```

---

## 6. Citation

If you find RBFlow, our survival calibration code, or the real-vehicle closed-loop field dataset useful in your research, please consider citing:

```bibtex
@article{zuo2026rbflow,
  author  = {Zuo, Zhiqiang and Zhao, Chongyang and Li, Zheng and Wang, Yijing and Wang, Haoyu and Li, Peng},
  title   = {Risk-Balanced Flow-Matching Control for Autonomous Vehicles Under Compound Traffic Conflicts},
  journal = {IEEE Transactions on Industrial Electronics},
  year    = {2026},
  note    = {Submitted / Under Review}
}
```

## License

This project is released under the [MIT License](LICENSE).
