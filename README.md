<div align="center">

# pi05-VLA-PostTrain

**Few-Shot Conditional Flow-Matching Post-Training & Closed-Loop Replanning Optimization for Long-Horizon Manipulation**

*长时序机器人操作的 VLA 策略后训练与闭环执行优化（π0.5 · LIBERO-Long）*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Policy: π0.5 / OpenPI](https://img.shields.io/badge/Policy-%CF%800.5%20%2F%20OpenPI-1D5B8C)](https://github.com/Physical-Intelligence/openpi)
[![Benchmark: LIBERO-Long](https://img.shields.io/badge/Benchmark-LIBERO--Long-0F766E)](https://lifelong-robot-learning.github.io/LIBERO/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-Interactive%20Demos-D96B27)](https://mmmmmzh.github.io/pi05-VLA-PostTrain/)

</div>

---

## Overview

**pi05-VLA-PostTrain** studies **few-shot conditional flow-matching (CFM) post-training** and **closed-loop action-chunk replanning frequency** for long-horizon robotic manipulation based on **π0.5** (`OpenPI` / `LIBERO-Long`), targeting the continuous dual-moka pot pick-and-place task.

Given synchronized **front-view + wrist-view RGB images**, a **natural language instruction**, and **robot proprioceptive state**, the policy predicts a **10-step future chunk** of 7-DoF end-effector and gripper actions, executes a fixed action prefix $k \in \{2, 5\}$, and re-observes to replan.

### Key Verified Results

| Experiment | Controlled Protocol | Headline Result |
| :--- | :--- | :--- |
| **Few-Shot CFM Post-Training (Target)** | Joint optimization of vision encoder, language backbone & action expert (3 seeds: 42/43/44, 50 initial states) | Dual-Moka success: **66.0% → 82.0%** (**+16.0 pp**; seeds `82% / 86% / 78%`) |
| **Multi-Task Retention (LIBERO-Long)** | 10-task LIBERO-Long suite (500 rollouts/model, 3 seeds) | **92.2% → 94.2%** (**+2.0 pp**; seeds `94.4% / 95.8% / 92.4%`) |
| **Closed-Loop Replanning Interval (`2 → 5` Steps)** | Fixed pre-post-train weights, $H = 10$ chunk horizon, 500 paired LIBERO-Long rollouts | Success **87.6% → 92.2% (+4.6 pp)** · Avg inference calls **149 → 56 / ep (−62.5%)** |
| **Hierarchical Frequency Analysis (`π1`)** | Multi-rate cadence alignment & curve threshold sensitivity check | Links `k = 5` (**4 Hz**) optimum to `π1` mid-rate motion refinement (~0.25 s) vs. low-rate planning (1–2 s) |

---

## 1. Model Architecture & Dual-Camera Closed-Loop Input

![π0.5 Few-Shot Conditional Flow-Matching Post-Training and Closed-Loop Execution Architecture](docs/figures/fig1_pi05_closedloop_arch.png)

### Synchronized Front + Wrist Camera Observation (Dual-Moka Task)

<p align="center">
  <a href="docs/demos/dual_view_input_demo.mp4">
    <img src="docs/demos/dual_view_input_demo.gif" width="76%" alt="Synchronized front-view and wrist-view demonstration on Dual-Moka task" />
  </a>
</p>
<p align="center"><em>Front-view RGB provides global stove/pot geometry while wrist-view RGB resolves fine handle alignment during sequential grasps. (<a href="docs/demos/dual_view_input_demo.mp4">Full MP4</a>)</em></p>

---

## 2. Few-Shot Conditional Flow-Matching Post-Training (`66% → 82%`, Long `94.2%`)

Using successful demonstrations of the continuous dual-moka pot task, we jointly optimize the **SigLIP visual encoder**, **PaliGemma language backbone (LoRA)**, and **Gemma-300M action expert (LoRA)** with a masked conditional flow-matching objective over 10-step action chunks.

![Few-Shot Conditional Flow-Matching Post-Training Performance](docs/figures/fig2_posttrain_performance.png)

| Policy | Seed | Dual-Moka (50 inits) | LIBERO-Long 10 Tasks (500 eps) |
| :--- | :---: | :---: | :---: |
| Frozen Baseline (Pre-Post-Train) | — | 33 / 50 (`66.0%`) | 461 / 500 (`92.2%`) |
| CFM Post-Trained | 42 | 41 / 50 (`82.0%`) | 472 / 500 (`94.4%`) |
| CFM Post-Trained | 43 | 43 / 50 (`86.0%`) | 479 / 500 (`95.8%`) |
| CFM Post-Trained | 44 | 39 / 50 (`78.0%`) | 462 / 500 (`92.4%`) |
| **CFM Post-Trained (3-Seed Mean)** | **Mean** | **82.0% (`+16.0 pp`)** | **94.2% (`+2.0 pp`)** |

---

## 3. Closed-Loop Replanning Interval Optimization (`2 Steps → 5 Steps`)

Holding the **pre-post-train π0.5 weights** and **10-step prediction horizon ($H = 10$)** fixed, we directly compared executing **$k = 2$ steps (10 Hz replanning)** vs. **$k = 5$ steps (4 Hz replanning)** before re-observing across all 500 paired LIBERO-Long rollouts.

![Closed-Loop Replanning Interval Comparison](docs/figures/fig3_replanning_interval.png)

| Replanning Interval | LIBERO-Long Success (500 eps) | Dual-Moka Success (50 eps) | Total Queries (Long) | Avg Queries / Episode |
| :--- | :---: | :---: | :---: | :---: |
| **Every 2 Steps** (`10 Hz`) | 438 / 500 (`87.6%`) | 25 / 50 (`50.0%`) | 74,402 | **149** (`148.8`) |
| **Every 5 Steps** (`4 Hz`) | **461 / 500 (`92.2%`, `+4.6 pp`)** | **33 / 50 (`66.0%`, `+16.0 pp`)** | **27,907** | **56** (`55.8`, **−62.5%**) |

More frequent 2-step replanning did **not** improve accuracy on this benchmark — instead, chunk-boundary re-sampling amplified adjacent translation (`+17.2%` Long / `+20.4%` Moka), rotation (`+25.6%` / `+28.4%`), and gripper (`+21.2%` Long) command switches while multiplying total policy calls by **2.67×**.

### Paired Side-by-Side Execution Demos (`5-Step` vs. `2-Step`, Identical Weights & Initial States)

*Click any preview GIF to open the full 20 Hz synchronized MP4.*

<table>
  <thead>
    <tr>
      <th width="50%">Init #6 — 5-Step PASS vs. 2-Step FAIL</th>
      <th width="50%">Init #5 — Both PASS (Smoothness & Query Cost)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="docs/demos/replan_5step_only_success.mp4"><img src="docs/demos/replan_5step_only_success.gif" width="100%" alt="Init 6: 5-step succeeds while 2-step fails"></a></td>
      <td><a href="docs/demos/replan_both_success.mp4"><img src="docs/demos/replan_both_success.gif" width="100%" alt="Init 5: both 5-step and 2-step succeed"></a></td>
    </tr>
    <tr>
      <td>5-step executes coherent pick-and-place chunks; 2-step suffers mid-grasp switching instability. <a href="docs/demos/replan_5step_only_success.mp4">Full MP4</a></td>
      <td>Both complete the dual-moka task, with 5-step requiring less than 40% of the inference calls. <a href="docs/demos/replan_both_success.mp4">Full MP4</a></td>
    </tr>
    <tr>
      <th>Init #0 — Counter-Example (2-Step PASS vs. 5-Step FAIL)</th>
      <th>Init #2 — Shared Failure Mode (Both FAIL)</th>
    </tr>
    <tr>
      <td><a href="docs/demos/replan_2step_only_success.mp4"><img src="docs/demos/replan_2step_only_success.gif" width="100%" alt="Init 0: 2-step succeeds while 5-step fails"></a></td>
      <td><a href="docs/demos/replan_both_failure.mp4"><img src="docs/demos/replan_both_failure.gif" width="100%" alt="Init 2: both 5-step and 2-step fail"></a></td>
    </tr>
    <tr>
      <td>Retained for balanced reporting: 2-step recovers on 6/50 Dual-Moka inits while losing 14/50 (−8 net). <a href="docs/demos/replan_2step_only_success.mp4">Full MP4</a></td>
      <td>Both cadences fail on the same difficult initial configuration, showing limits of cadence tuning alone. <a href="docs/demos/replan_both_failure.mp4">Full MP4</a></td>
    </tr>
  </tbody>
</table>

---

## 4. Hierarchical Inference Frequency Analysis (`π1` Perspective)

Connecting our closed-loop replanning findings with **Physical Intelligence's `π1` hierarchical inference design**:

- At 20 Hz control, **`k = 5` replanning runs at 4 Hz (0.25 s/cycle)** — matching `π1`'s mid-level motion refinement cadence (`~0.25 s`), whereas high-level task planning and memory update far slower (`~0.5–1.0 Hz`, every `1–2 s`).
- Forcing a monolithic VLA (`k = 2`, **10 Hz**) to re-run full vision-language-action inference every 0.10 s mixes slow semantic planning with fast local control, increasing command discontinuity without closing the real-time latency loop.
- Additionally, our threshold sensitivity re-read of the published `π1` vs. `π0.7` task-horizon curves shows that tightening the progress cutoff from `50%` to `70%` shifts the horizon ratio from **10.6×** (`39 s → 413 s`) to **5.3×** (`13.7 s → 71.7 s`), highlighting the importance of reporting strict end-to-end completion metrics.

![Hierarchical Update-Frequency Analysis and π1 Horizon Sensitivity](docs/figures/fig4_pi1_hierarchical_freq.png)

---

## Repository Structure

```text
pi05-VLA-PostTrain/
├── scripts/
│   ├── train_v100.py             # Dual-GPU V100 JAX/FSDP post-training entrypoint
│   ├── serve_v100.py             # Policy inference server wrapper
│   ├── eval_clean_v100.py        # LIBERO clean-suite evaluation harness
│   ├── closed_loop/              # Paired 2-step vs. 5-step closed-loop replanning evaluation & audit
│   └── render_figures.py         # Reproduces all figures in docs/figures/ directly from data/
├── configs/
│   ├── recipes/v100.json         # Frozen training & evaluation recipe contract
│   ├── upstream_pins.json        # Pinned OpenPI / LeRobot revisions
│   └── openpi_source_contract.json
├── patches/
│   ├── openpi_pi05_libero_adaptation.patch   # V100 + LIBERO adaptation diff for OpenPI
│   └── openpi_jax_cache.patch
├── data/                         # Verified CSV tables behind every chart
└── docs/
    ├── index.html                # Interactive GitHub Pages showcase
    ├── figures/                  # High-DPI architecture, training, replanning & π1 analysis figures
    └── demos/                    # Dual-camera rollout & 4 paired 5-step vs. 2-step GIF/MP4 demos
```

## Quickstart

```bash
# 1. Regenerate all verified figures from data/ CSVs
python scripts/render_figures.py

# 2. Dry-run the frozen V100 post-training plan (CPU, no GPU required)
python scripts/train_v100.py --recipe v100-5demo-5k-lr1 --seed 42 --devices 0,1
```

## Acknowledgments

Built upon [OpenPI (`π0.5`)](https://github.com/Physical-Intelligence/openpi) and the [LIBERO](https://lifelong-robot-learning.github.io/LIBERO/) benchmark. Architectural cadence comparisons reference Physical Intelligence's `π1` technical report (`pi.website/blog/pi1`).
