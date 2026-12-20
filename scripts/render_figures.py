#!/usr/bin/env python3
"""Render publication-grade figures for pi05-VLA-PostTrain from verified CSV data."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#FAFBF9"
plt.rcParams["axes.facecolor"] = "#FFFFFF"

BG = "#FAFBF9"
INK = "#162A2C"
MUTED = "#55686A"
GRID = "#E3E8E6"
BLUE = "#1D5B8C"
BLUE_LIGHT = "#E8F2FA"
TEAL = "#0F766E"
TEAL_LIGHT = "#E6F4F1"
ORANGE = "#D96B27"
ORANGE_LIGHT = "#FEF1E6"
SLATE = "#475569"
SLATE_LIGHT = "#EFF3F6"
PURPLE = "#6D28D9"
PURPLE_LIGHT = "#F3ECFF"


def resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    if (here.parent.parent / "data").is_dir():
        return here.parent.parent
    return Path(r"C:\Users\梅哲豪\.gemini\antigravity\brain\8cb04fcb-f379-4d28-bb16-d29354ca3521\scratch\repos\pi05-VLA-PostTrain")


def draw_fig1_arch(root: Path) -> Path:
    fig = plt.figure(figsize=(14.0, 6.8), dpi=220, facecolor=BG)
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(2.0, 52.6, "π0.5 Few-Shot Conditional Flow-Matching Post-Training & Closed-Loop Replanning",
            fontsize=17.0, fontweight="bold", color=INK)
    ax.text(2.0, 49.6, "Dual-Camera RGB + Language + Proprioception  →  10-Step Action Chunk  →  Execute k Steps & Re-Observe",
            fontsize=10.4, color=MUTED)
    ax.plot([2.0, 98.0], [48.0, 48.0], color="#D2DCD8", lw=1.2)

    # Box 1: Multimodal Observations
    b1 = FancyBboxPatch((2.2, 16.5), 22.0, 28.5, boxstyle="round,pad=0.3,rounding_size=1.2",
                        facecolor="white", edgecolor=SLATE, lw=1.8)
    ax.add_patch(b1)
    ax.add_patch(FancyBboxPatch((2.2, 39.8), 22.0, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor=SLATE_LIGHT, edgecolor=SLATE, lw=1.2))
    ax.text(3.3, 42.4, "01  Multimodal Input", fontsize=11.0, fontweight="bold", color=INK, va="center")

    sub_items = [
        (33.2, BLUE_LIGHT, BLUE, "Front-View RGB (224×224)", "Global workspace & stove layout"),
        (26.4, TEAL_LIGHT, TEAL, "Wrist-View RGB (224×224)", "Fine gripper–handle alignment"),
        (19.6, ORANGE_LIGHT, ORANGE, "Language + Robot State", '"put both moka pots on the stove"\n+ 7-DoF proprioceptive state'),
    ]
    for sy, sfc, sec, st, sd in sub_items:
        ax.add_patch(FancyBboxPatch((3.3, sy), 19.8, 5.4, boxstyle="round,pad=0.15,rounding_size=0.7",
                                    facecolor=sfc, edgecolor=sec, lw=1.1))
        ax.text(4.1, sy + 3.8, st, fontsize=8.8, fontweight="bold", color=INK, va="center")
        ax.text(4.1, sy + 1.5, sd, fontsize=7.8, color=MUTED, va="center", linespacing=1.15)

    # Box 2: Joint CFM Post-Training
    b2 = FancyBboxPatch((28.0, 16.5), 34.0, 28.5, boxstyle="round,pad=0.3,rounding_size=1.2",
                        facecolor="white", edgecolor=BLUE, lw=2.0)
    ax.add_patch(b2)
    ax.add_patch(FancyBboxPatch((28.0, 39.8), 34.0, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.2))
    ax.text(29.2, 42.4, "02  π0.5 Joint Conditional Flow-Matching (CFM)", fontsize=11.0, fontweight="bold", color=INK, va="center")

    mods = [
        (29.5, 29.0, 14.5, 9.2, TEAL_LIGHT, TEAL, "Vision Encoder", "SigLIP ViT\n(Jointly Adapted)"),
        (46.0, 29.0, 14.5, 9.2, PURPLE_LIGHT, PURPLE, "Language Backbone", "PaliGemma-2B\n(LoRA Fine-Tuned)"),
        (29.5, 18.2, 31.0, 8.8, BLUE_LIGHT, BLUE, "Action Expert  (Gemma-300M LoRA · Conditional Flow Matching)",
         "Velocity field v_θ(a_t, o_t, t) trained on successful dual-moka demonstrations\nMasks padding steps · Aligns multimodal context with 10-step 7-DoF trajectory"),
    ]
    for mx, my, mw, mh, mfc, mec, mt, md in mods:
        ax.add_patch(FancyBboxPatch((mx, my), mw, mh, boxstyle="round,pad=0.15,rounding_size=0.8",
                                    facecolor=mfc, edgecolor=mec, lw=1.2))
        ax.text(mx + mw / 2, my + mh - 2.2, mt, fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center")
        ax.text(mx + mw / 2, my + 2.8, md, fontsize=7.4, color=MUTED, ha="center", va="center", linespacing=1.32)

    ax.add_patch(FancyArrowPatch((36.8, 28.9), (39.5, 27.2), arrowstyle="-|>,head_length=5,head_width=3.5", color=BLUE, lw=1.6))
    ax.add_patch(FancyArrowPatch((53.2, 28.9), (50.5, 27.2), arrowstyle="-|>,head_length=5,head_width=3.5", color=BLUE, lw=1.6))

    # Box 3: Action Chunking & Closed-Loop Replanning
    b3 = FancyBboxPatch((65.8, 16.5), 32.0, 28.5, boxstyle="round,pad=0.3,rounding_size=1.2",
                        facecolor="white", edgecolor=TEAL, lw=2.0)
    ax.add_patch(b3)
    ax.add_patch(FancyBboxPatch((65.8, 39.8), 32.0, 5.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.2))
    ax.text(67.0, 42.4, "03  Closed-Loop Execution (H = 10)", fontsize=11.0, fontweight="bold", color=INK, va="center")

    ax.text(67.3, 37.3, "Predicted 10-Step Action Chunk (EEF Δpose + Gripper):", fontsize=8.8, fontweight="bold", color=INK)

    # 10 action chunk blocks: 5 executed vs 5 discarded
    for i in range(10):
        cx = 67.3 + i * 2.92
        executed = i < 5
        fc = TEAL if executed else "#E2E8F0"
        tc = "white" if executed else MUTED
        ax.add_patch(FancyBboxPatch((cx, 31.8), 2.55, 3.8, boxstyle="round,pad=0.05,rounding_size=0.4",
                                    facecolor=fc, edgecolor="none"))
        ax.text(cx + 1.275, 33.7, f"a{i+1}", fontsize=8.0, fontweight="bold", color=tc, ha="center", va="center")

    ax.text(74.4, 30.2, "Executed prefix (k = 5 steps)", fontsize=8.2, fontweight="bold", color=TEAL, ha="center")
    ax.text(89.0, 30.2, "Discarded on replan", fontsize=8.2, color=MUTED, ha="center")

    # Comparison card inside Box 3
    ax.add_patch(FancyBboxPatch((67.3, 18.2), 29.0, 10.3, boxstyle="round,pad=0.15,rounding_size=0.8",
                                facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=1.1))
    ax.text(68.4, 26.6, "Replanning Cadence Trade-Off (LIBERO-Long, 500 eps):", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(68.4, 23.6, "• k = 5 steps (4 Hz):   92.2% success  ·  56 queries/ep", fontsize=8.4, fontweight="bold", color=TEAL)
    ax.text(68.4, 20.6, "• k = 2 steps (10 Hz):  87.6% success  ·  149 queries/ep", fontsize=8.4, color=ORANGE, fontweight="bold")

    # Forward arrows
    ax.add_patch(FancyArrowPatch((24.5, 31.0), (27.7, 31.0), arrowstyle="-|>,head_length=7,head_width=4.5", color=BLUE, lw=2.2))
    ax.add_patch(FancyArrowPatch((62.3, 31.0), (65.5, 31.0), arrowstyle="-|>,head_length=7,head_width=4.5", color=TEAL, lw=2.2))

    # Closed-loop feedback arc from Box 3 back to Box 1
    loop_y = 9.5
    ax.plot([81.8, 81.8], [16.2, loop_y], color=TEAL, lw=2.0, ls="--", zorder=2)
    ax.plot([81.8, 13.2], [loop_y, loop_y], color=TEAL, lw=2.0, ls="--", zorder=2)
    ax.add_patch(FancyArrowPatch((13.2, loop_y), (13.2, 16.2), arrowstyle="-|>,head_length=7,head_width=4.5",
                                 color=TEAL, lw=2.0, linestyle="--", zorder=3))
    ax.add_patch(FancyBboxPatch((27.0, loop_y - 1.9), 45.0, 3.8, boxstyle="round,pad=0.2,rounding_size=1.3",
                                facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=1.3, zorder=5))
    ax.text(49.5, loop_y, "Closed-Loop Re-Observation after k Executed Steps (LIBERO 20 Hz Env)",
            fontsize=8.9, fontweight="bold", color=TEAL, ha="center", va="center", zorder=6)

    # Bottom metrics bar
    ax.text(2.2, 3.2,
            "Verified Outcomes (v26):   Dual-Moka Post-Training: 66.0% → 82.0% (50 inits, 3 seeds)   |   LIBERO-Long 10-Task Mean: 94.2%   |   Replan 2 → 5 Steps: +4.6 pp & −62.5% Queries",
            fontsize=9.0, fontweight="bold", color=INK)

    out = root / "docs/figures/fig1_pi05_closedloop_arch.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def draw_fig2_posttrain(root: Path) -> Path:
    rows = list(csv.DictReader((root / "data/posttrain_results.csv").open("r", encoding="utf-8")))

    def get_data(bench: str):
        base = [float(r["success_rate_pct"]) for r in rows if r["benchmark"] == bench and r["stage"] == "Frozen Baseline"][0]
        seeds = [(r["seed"], float(r["success_rate_pct"])) for r in rows if r["benchmark"] == bench and r["stage"] != "Frozen Baseline"]
        mean = float(np.mean([v for _, v in seeds]))
        return base, seeds, mean

    moka_base, moka_seeds, moka_mean = get_data("Dual-Moka")
    long_base, long_seeds, long_mean = get_data("LIBERO-Long (10 tasks)")

    fig = plt.figure(figsize=(13.6, 6.6), dpi=220, facecolor=BG)
    fig.suptitle("Few-Shot Conditional Flow-Matching Post-Training: Target Gain Without Forgetting",
                 x=0.04, y=0.962, ha="left", fontsize=16.0, fontweight="bold", color=INK)
    fig.text(0.04, 0.912,
             "Joint optimization of vision encoder, language backbone, and action expert  ·  3 independent training seeds (42, 43, 44)",
             fontsize=10.2, color=MUTED)

    panels = [
        (0.07, "A. Target Task: Dual-Moka Pick-and-Place", "50 Official Initial States / Model", moka_base, moka_seeds, moka_mean, 45, 102),
        (0.55, "B. Generalization Panel: LIBERO-Long (10 Tasks)", "500 Official Rollouts / Model (10 × 50)", long_base, long_seeds, long_mean, 78, 102),
    ]

    seed_colors = {"42": "#0F766E", "43": "#D97706", "44": "#7C3AED"}
    seed_offsets = {"42": -0.09, "43": 0.0, "44": 0.09}

    for left, title, sub, base, seeds, mean, ymin, ymax in panels:
        ax = fig.add_axes([left, 0.15, 0.39, 0.63])
        x = np.array([0, 1])
        bars = ax.bar(x, [base, mean], width=0.46, color=["#94A3B8", BLUE], edgecolor="none", zorder=3)

        # Baseline reference dashed line
        ax.axhline(base, color="#64748B", ls="--", lw=1.2, zorder=2)

        # Individual seed dots on post-trained bar
        for s_id, val in seeds:
            sx = 1.0 + seed_offsets[s_id]
            ax.scatter([sx], [val], s=75, color=seed_colors[s_id], edgecolor="white", linewidth=1.4, zorder=5,
                       label=f"Seed {s_id}: {val:.1f}%")

        # Bar value labels
        ax.text(0, base + (ymax - ymin) * 0.025, f"{base:.1f}%", ha="center", va="bottom",
                fontsize=12.0, fontweight="bold", color=SLATE)
        ax.text(1, max(mean, max(v for _, v in seeds)) + (ymax - ymin) * 0.035,
                f"{mean:.1f}%  (3-seed mean)", ha="center", va="bottom",
                fontsize=11.5, fontweight="bold", color=BLUE)

        delta = mean - base
        ax.annotate(f"+{delta:.1f} pp",
                    xy=(0.82, mean), xytext=(0.15, ymin + (ymax - ymin) * 0.84),
                    fontsize=11.0, fontweight="bold", color=TEAL,
                    bbox=dict(boxstyle="round,pad=0.35", fc=TEAL_LIGHT, ec=TEAL, lw=1.2),
                    arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.8, connectionstyle="arc3,rad=-0.12"))

        ax.set_xticks(x)
        ax.set_xticklabels(["Frozen Baseline\n(Pre-Post-Train)", "CFM Post-Trained\n(3-Seed Mean)"], fontsize=10.0, color=INK)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Task Success Rate (%)", fontsize=10.2, fontweight="bold", color=INK)
        ax.set_title(f"{title}\n{sub}", loc="left", fontsize=10.8, fontweight="bold", color=INK, pad=10)
        ax.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#B8C4C0")
        ax.legend(frameon=True, facecolor="white", edgecolor="#D8E0DE", fontsize=8.4, loc="lower right")

    fig.text(0.04, 0.04,
             "Protocol: Same frozen adapted π0.5 starting weights, H = 10 action horizon, k = 5 execution prefix. "
             "Individual seeds (42/43/44): Dual-Moka 82.0% / 86.0% / 78.0%; LIBERO-Long 94.4% / 95.8% / 92.4%.",
             fontsize=8.8, color=MUTED)

    out = root / "docs/figures/fig2_posttrain_performance.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def draw_fig3_replanning(root: Path) -> Path:
    r_rows = list(csv.DictReader((root / "data/replanning_interval_results.csv").open("r", encoding="utf-8")))
    d_rows = list(csv.DictReader((root / "data/replanning_command_deltas.csv").open("r", encoding="utf-8")))

    def lookup(bench: str, k: int):
        return [r for r in r_rows if r["benchmark"] == bench and int(r["replan_interval_steps"]) == k][0]

    long_2, long_5 = lookup("LIBERO-Long (10 tasks)", 2), lookup("LIBERO-Long (10 tasks)", 5)
    moka_2, moka_5 = lookup("Dual-Moka", 2), lookup("Dual-Moka", 5)

    fig = plt.figure(figsize=(14.4, 6.4), dpi=220, facecolor=BG)
    fig.suptitle("Closed-Loop Replanning Interval: Extending 2 Steps → 5 Steps Boosts Success & Cuts Queries 62.5%",
                 x=0.03, y=0.955, ha="left", fontsize=15.6, fontweight="bold", color=INK)
    fig.text(0.03, 0.903,
             "Fixed pre-post-train π0.5 weights  ·  H = 10 prediction horizon  ·  Paired on 500 LIBERO-Long & 50 Dual-Moka rollouts",
             fontsize=10.0, color=MUTED)

    # Panel A: Success Rate
    ax1 = fig.add_axes([0.055, 0.17, 0.27, 0.60])
    x = np.arange(2)
    w = 0.34
    s2 = [float(long_2["success_rate_pct"]), float(moka_2["success_rate_pct"])]
    s5 = [float(long_5["success_rate_pct"]), float(moka_5["success_rate_pct"])]

    b2 = ax1.bar(x - w / 2, s2, width=w, color=ORANGE, label="Replan every 2 steps (10 Hz)", zorder=3)
    b5 = ax1.bar(x + w / 2, s5, width=w, color=TEAL, label="Replan every 5 steps (4 Hz)", zorder=3)
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=ORANGE)
    for bar, d in zip(b5, [s5[0] - s2[0], s5[1] - s2[1]]):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%\n(+{d:.1f} pp)", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["LIBERO-Long\n(500 rollouts)", "Dual-Moka\n(50 rollouts)"], fontsize=9.2, color=INK)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Success Rate (%)", fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_title("A. Task Success Rate", loc="left", fontsize=11.2, fontweight="bold", color=INK, pad=10)
    ax1.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#B8C4C0")
    fig.legend(handles=[b2, b5], frameon=False, fontsize=9.2, ncol=2, loc="upper left", bbox_to_anchor=(0.05, 0.875))

    # Panel B: Queries per Episode
    ax2 = fig.add_axes([0.385, 0.17, 0.25, 0.60])
    q2 = [float(long_2["queries_per_episode"]), float(moka_2["queries_per_episode"])]
    q5 = [float(long_5["queries_per_episode"]), float(moka_5["queries_per_episode"])]

    qb2 = ax2.bar(x - w / 2, q2, width=w, color=ORANGE, zorder=3)
    qb5 = ax2.bar(x + w / 2, q5, width=w, color=TEAL, zorder=3)
    for bar in qb2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{round(h)}", ha="center", va="bottom",
                 fontsize=9.5, fontweight="bold", color=ORANGE)
    for bar, drop in zip(qb5, ["−62.5%", "−61.8%"]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 5, f"{round(h)}\n({drop})", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["LIBERO-Long\n(Avg / Episode)", "Dual-Moka\n(Avg / Episode)"], fontsize=9.2, color=INK)
    ax2.set_ylim(0, 275)
    ax2.set_ylabel("Policy Inference Calls / Episode", fontsize=9.8, fontweight="bold", color=INK)
    ax2.set_title("B. Inference Cost (149 → 56 on Long)", loc="left", fontsize=11.2, fontweight="bold", color=INK, pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.spines[["left", "bottom"]].set_color("#B8C4C0")

    # Panel C: Action command volatility (2-step relative to 5-step)
    ax3 = fig.add_axes([0.71, 0.17, 0.26, 0.60])
    labels = ["EEF Trans.\nAccel", "Gripper\nCmd Δ", "Rotation\nCmd Δ", "Translation\nCmd Δ"]
    # Reverse rows to put Translation at top
    d_rev = list(reversed(d_rows))
    long_d = [float(r["libero_long_2vs5_pct_delta"]) for r in d_rev]
    moka_d = [float(r["dual_moka_2vs5_pct_delta"]) for r in d_rev]
    y = np.arange(len(labels))
    h = 0.34

    ax3.axvline(0, color="#64748B", lw=1.1, zorder=2)
    ax3.barh(y + h / 2, long_d, height=h, color=BLUE, label="LIBERO-Long", zorder=3)
    ax3.barh(y - h / 2, moka_d, height=h, color=ORANGE, alpha=0.85, label="Dual-Moka", zorder=3)

    for yi, lv, mv in zip(y, long_d, moka_d):
        ax3.text(lv + (0.8 if lv >= 0 else -0.8), yi + h / 2, f"{lv:+.1f}%",
                 ha="left" if lv >= 0 else "right", va="center", fontsize=8.1, fontweight="bold", color=BLUE)
        ax3.text(mv + (0.8 if mv >= 0 else -0.8), yi - h / 2, f"{mv:+.1f}%",
                 ha="left" if mv >= 0 else "right", va="center", fontsize=8.1, fontweight="bold", color=ORANGE)

    ax3.set_yticks(y)
    ax3.set_yticklabels(labels, fontsize=8.8, color=INK)
    ax3.set_xlim(-14, 37)
    ax3.set_xlabel("2-Step Relative to 5-Step (%)", fontsize=9.2, fontweight="bold", color=INK)
    ax3.set_title("C. Command Switching Overhead", loc="left", fontsize=11.2, fontweight="bold", color=INK, pad=10)
    ax3.grid(axis="x", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax3.spines[["top", "right"]].set_visible(False)
    ax3.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax3.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.text(0.03, 0.04,
             "Total LIBERO-Long policy calls: 74,402 (2-step, 148.8/ep) vs. 27,907 (5-step, 55.8/ep). "
             "Frequent 2-step replanning amplifies inter-step translation/rotation command switches (+17% to +28%) without real-time latency advantage.",
             fontsize=8.6, color=MUTED)

    out = root / "docs/figures/fig3_replanning_interval.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def draw_fig4_pi1_freq(root: Path) -> Path:
    fig = plt.figure(figsize=(14.0, 6.6), dpi=220, facecolor=BG)
    fig.suptitle("Hierarchical Update-Frequency Analysis: Linking π0.5 Replanning with π1 Multi-Rate Inference",
                 x=0.035, y=0.955, ha="left", fontsize=15.6, fontweight="bold", color=INK)
    fig.text(0.035, 0.905,
             "Decoupling slow task planning from mid-rate local motion refinement explains why overly frequent full-model replanning degrades execution",
             fontsize=10.0, color=MUTED)

    # Left panel: Hierarchical frequency bands (log scale Hz) with clean left y-axis labels
    ax1 = fig.add_axes([0.20, 0.16, 0.36, 0.66])
    ax1.set_xscale("log")
    ax1.set_xlim(0.35, 36)
    ax1.set_ylim(-0.6, 4.6)

    tiers = [
        (3.6, 0.5, 1.0, PURPLE, "π1 Task Planning\n& Memory", "~0.5–1.0 Hz (1–2 s)\nSub-task & memory update"),
        (2.4, 3.5, 4.5, TEAL,   "π1 Motion Refinement\nLayer", "~4 Hz (~0.25 s)\nLocal trajectory correction"),
        (1.2, 3.5, 4.5, BLUE,   "π0.5 Replan k = 5\n(20 Hz Env)", "4.0 Hz (0.25 s) · 92.2% Long\nMatches local cadence"),
        (0.0, 9.0, 11.2, ORANGE, "π0.5 Replan k = 2\n(20 Hz Env)", "10.0 Hz (0.10 s) · 87.6% Long\nOver-replanning (+17–26% Δ)"),
    ]

    # Alignment vertical highlight at 4 Hz
    ax1.axvspan(3.3, 4.8, color=TEAL_LIGHT, alpha=0.65, zorder=1)
    ax1.axvline(4.0, color=TEAL, ls="--", lw=1.4, zorder=2)
    ax1.text(4.0, 4.38, "4 Hz Sweet Spot (0.25 s)", ha="center", va="top",
             fontsize=8.5, fontweight="bold", color=TEAL,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=TEAL, lw=0.9), zorder=6)

    for y, f0, f1, col, name, desc in tiers:
        ax1.barh(y, f1 - f0, left=f0, height=0.55, color=col, edgecolor="white", lw=1.2, zorder=4)
        if f1 < 6.0:
            ax1.text(f1 * 1.18, y, desc, fontsize=8.2, color=MUTED, va="center", ha="left", linespacing=1.25,
                     bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.90), zorder=5)
        else:
            ax1.text(f0 * 0.84, y, desc, fontsize=8.2, color=ORANGE, fontweight="bold", va="center", ha="right", linespacing=1.25,
                     bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92), zorder=5)

    ax1.set_yticks([t[0] for t in tiers])
    ax1.set_yticklabels([t[4] for t in tiers], fontsize=8.9, fontweight="bold", color=INK)
    ax1.tick_params(axis="y", length=0, pad=8)
    ax1.set_xticks([0.5, 1, 2, 4, 10, 20])
    ax1.set_xticklabels(["0.5 Hz\n(2.0 s)", "1 Hz\n(1.0 s)", "2 Hz\n(0.5 s)", "4 Hz\n(0.25 s)", "10 Hz\n(0.10 s)", "20 Hz\n(Step)"],
                        fontsize=8.5, color=INK)
    ax1.set_xlabel("Update / Replanning Frequency (Log Scale)", fontsize=9.8, fontweight="bold", color=INK)
    ax1.set_title("A. Multi-Rate Cadence: π1 Hierarchy vs. π0.5 Chunk Execution", loc="left", fontsize=10.8, fontweight="bold", color=INK, pad=10)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax1.spines[["top", "right", "left"]].set_visible(False)
    ax1.spines["bottom"].set_color("#B8C4C0")

    # Right panel: π1 vs π0.7 Horizon Sensitivity Re-Read (50% vs 70% threshold)
    ax2 = fig.add_axes([0.625, 0.16, 0.34, 0.66])
    cats = ["Published 50% Cutoff\n(Ratio: 10.6×)", "Stricter 70% Cutoff\n(Ratio: 5.3×)"]
    pi07 = [39.0, 13.65]
    pi1 = [413.0, 71.72]
    x = np.arange(2)
    w = 0.32

    b07 = ax2.bar(x - w / 2, pi07, width=w, color="#64748B", label="π0.7 Horizon (s)", zorder=3)
    b1 = ax2.bar(x + w / 2, pi1, width=w, color=BLUE, label="π1 Horizon (s)", zorder=3)

    for bar in b07:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f} s", ha="center", va="bottom",
                 fontsize=9.0, fontweight="bold", color=SLATE)
    for bar, ratio in zip(b1, ["10.6×", "5.3×"]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 10, f"{h:.1f} s\n({ratio})", ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9.2, color=INK)
    ax2.set_xlim(-0.48, 1.55)
    ax2.set_ylim(0, 505)
    ax2.set_ylabel("Expert Teleop Task Duration (seconds)", fontsize=9.6, fontweight="bold", color=INK)
    ax2.set_title("B. Horizon Sensitivity Check (π1 Blog Curve Re-Read)", loc="left", fontsize=10.8, fontweight="bold", color=INK, pad=10)
    ax2.grid(axis="y", color=GRID, linestyle="--", linewidth=0.9, zorder=0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.spines[["left", "bottom"]].set_color("#B8C4C0")
    ax2.legend(frameon=False, fontsize=8.8, loc="upper right")

    ax2.text(1.48, 255,
             "Long-Horizon VLA Design Note:\n"
             "• Slow planning (~1 Hz) tracks\n"
             "  sub-task state & memory\n"
             "• Mid-rate refinement (~4 Hz)\n"
             "  matches our k = 5 optimum\n"
             "• Stricter cutoffs (70% vs 50%)\n"
             "  prevent horizon over-estimation",
             ha="right", va="center", fontsize=8.0, color=INK, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#CBD7D3", lw=1.1))

    fig.text(0.035, 0.04,
             "Source note: Panel A combines our verified LIBERO-Long k∈{2,5} findings with π1 architectural cadence (pi.website/blog/pi1). "
             "Panel B is a threshold sensitivity re-read of the published π1/π0.7 fitted curves (no re-run of π1).",
             fontsize=8.4, color=MUTED)

    out = root / "docs/figures/fig4_pi1_hierarchical_freq.png"
    fig.savefig(out, dpi=220, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    root = resolve_repo_root()
    (root / "docs/figures").mkdir(parents=True, exist_ok=True)
    for fn in (draw_fig1_arch, draw_fig2_posttrain, draw_fig3_replanning, draw_fig4_pi1_freq):
        p = fn(root)
        print("Rendered:", p)


if __name__ == "__main__":
    main()
