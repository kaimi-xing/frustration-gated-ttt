"""Generate 3 publication-grade Phase 5 figures (300 DPI) for the paper."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results" / "phase5"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

d5a = json.loads((RES_DIR / "phase5a_noise_sweep_results.json").read_text(encoding="utf-8"))
d5b = json.loads((RES_DIR / "phase5b_jena_results.json").read_text(encoding="utf-8"))


def save_both(fig: plt.Figure, fname: str) -> None:
    p1 = FIG_DIR / fname
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {p1}")


# =============================================================================
# FIGURE 1: Phase 5A Noise-Ratio Curves, Retrained Frustration DiD, & Budget Exhaustion
# =============================================================================
def make_fig1() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.suptitle(
        "Phase 5A: Controlled Paired Block-Noise Sweep, Equal-Budget Frustration Ablation & Target-Rate Boundary",
        fontsize=12.2, fontweight="bold", y=0.98,
    )

    xs = np.array([0, 10, 25, 50, 75], dtype=float)
    lvls = ["00", "10", "25", "50", "75"]
    palette = {
        "B1_FixedInterval": ("#7f7f7f", "--", "s", "B1 FixedInterval"),
        "B6_PonderTTT_ValCal": ("#1f77b4", "-", "D", "B6 PonderTTT (3p, ValCal)"),
        "T2_B4_LP": ("#ff7f0e", "-.", "^", "T2 B4_LP (6p)"),
        "T2_A8_NoFrust_Retrain": ("#9467bd", "--", "v", "T2 A8_NoFrust_Retrain (8p)"),
        "T2_A8_Retrain": ("#d62728", "-", "o", "T2 A8 Full (11p)"),
        "ZeroShot_T1_A8": ("#e377c2", ":", "P", "ZeroShot T1->T2 A8 (11p)"),
        "Ref_PhaseAware": ("#2ca02c", ":", "*", "Ref PhaseAware (Non-Causal)"),
    }

    for ax, rkey, title in [
        (axes[0, 0], "track2_rho20", "A. Track 2 Discrete Recall (Budget rho = 0.20, N=60 groups)"),
        (axes[0, 1], "track2_rho35", "B. Track 2 Discrete Recall (Budget rho = 0.35, N=60 groups)"),
    ]:
        ev = d5a["evaluations"][rkey]
        for mkey, (col, ls, mk, lbl) in palette.items():
            ys = [ev["metrics_by_level"][l][mkey]["clean_mse_mean"] for l in lvls]
            ses = [ev["metrics_by_level"][l][mkey]["clean_mse_stream_se"] for l in lvls]
            lw = 2.4 if mkey in ("T2_A8_Retrain", "B6_PonderTTT_ValCal", "T2_A8_NoFrust_Retrain") else 1.6
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=5.5, linewidth=lw, label=lbl)
            if mkey in ("T2_A8_Retrain", "T2_A8_NoFrust_Retrain", "B6_PonderTTT_ValCal"):
                ax.fill_between(xs, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=col, alpha=0.10)

        ax.set_title(title)
        ax.set_xlabel("Contiguous Block-Noise Ratio p_noise (%)")
        ax.set_ylabel("CleanMSE (lower is better)")
        ax.set_xticks(xs)
        ax.set_xlim(-3, 78)
        if rkey == "track2_rho20":
            ax.annotate(
                "Zero-noise tax:\nA8_NF < A8", xy=(0, 0.5255), xytext=(7, 0.44),
                arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.1), fontsize=7.8, color="#5c3680", fontweight="bold",
            )
            ax.annotate(
                "OOD >=50%: PonderTTT\nbeats A8 (rate-tracking)", xy=(50, 0.8147), xytext=(4, 0.945),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.1, connectionstyle="arc3,rad=-0.12"),
                fontsize=7.8, color="#155787", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#1f77b4", alpha=0.85, lw=0.6),
            )
            ax.legend(loc="lower right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.5)
        else:
            ax.annotate(
                "Frustration gain at 25% (all 4 cells);\n50% wins at rho=0.35, 75% reverses at 0.20", xy=(25, 0.6536), xytext=(22, 0.44),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.1), fontsize=7.6, color="#a01b1b", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.88, lw=0.6),
            )

    # Panel C: Forest plot of Crossed-Bootstrap DiD (50% - 0%) across all 4 cells
    ax = axes[1, 0]
    rows = [
        ("T2 rho=0.20: A8_NoFrust - A8", "track2_rho20", "T2_A8_NoFrust_Retrain__vs__T2_A8_Retrain", "#9467bd"),
        ("T2 rho=0.35: A8_NoFrust - A8", "track2_rho35", "T2_A8_NoFrust_Retrain__vs__T2_A8_Retrain", "#9467bd"),
        ("T1 rho=0.20: A8_NoFrust - A8", "track1_rho20", "T1_A8_NoFrust_Retrain__vs__T1_A8", "#9467bd"),
        ("T1 rho=0.35: A8_NoFrust - A8", "track1_rho35", "T1_A8_NoFrust_Retrain__vs__T1_A8", "#9467bd"),
        ("T2 rho=0.20: B4_LP - A8 (Primary)", "track2_rho20", "T2_B4_LP__vs__T2_A8_Retrain", "#ff7f0e"),
        ("T2 rho=0.35: B4_LP - A8", "track2_rho35", "T2_B4_LP__vs__T2_A8_Retrain", "#ff7f0e"),
        ("T1 rho=0.20: B4_LP - A8", "track1_rho20", "T1_B4_LP__vs__T1_A8", "#ff7f0e"),
        ("T1 rho=0.35: B4_LP - A8", "track1_rho35", "T1_B4_LP__vs__T1_A8", "#ff7f0e"),
        ("T2 rho=0.20: PonderTTT - A8", "track2_rho20", "B6_PonderTTT_ValCal__vs__T2_A8_Retrain", "#1f77b4"),
        ("T2 rho=0.35: PonderTTT - A8", "track2_rho35", "B6_PonderTTT_ValCal__vs__T2_A8_Retrain", "#1f77b4"),
        ("T1 rho=0.20: PonderTTT - A8", "track1_rho20", "B6_PonderTTT_ValCal__vs__T1_A8", "#1f77b4"),
        ("T1 rho=0.35: PonderTTT - A8", "track1_rho35", "B6_PonderTTT_ValCal__vs__T1_A8", "#1f77b4"),
    ]
    y_pos = np.arange(len(rows))[::-1]
    ax.axvline(0.0, color="black", linewidth=1.1, linestyle="-")
    for idx, (lbl, rk, pk, col) in enumerate(rows):
        y = y_pos[idx]
        dd = d5a["evaluations"][rk]["did_contrasts_crossed_boot"][pk]["50_minus_00"]
        est = dd["did_hi_minus_lo"]
        lo, hi = dd["did_ci95"]
        pv = dd["p_did_crossed_boot"]
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color=col, capsize=3.5, elinewidth=1.8, markersize=5.5)
        sig = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
        txt_x = max(hi, 0.0) + 0.009
        ax.text(txt_x, y, f"{est:+.3f} ({sig}, p={pv:.4f})", va="center", ha="left", fontsize=7.6, color=col, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.set_xlim(-0.18, 0.38)
    ax.set_xlabel("DiD (50% - 0%) CleanMSE Gap Change  [ > 0 favors A8 as noise rises ]")
    ax.set_title("C. Direct Difference-in-Differences (Crossed Bootstrap 95% CI)")

    # Panel D: Mechanistic Budget Exhaustion & Late-Block Update Starvation (Verified from trace audit)
    ax = axes[1, 1]
    m_labels = ["PonderTTT\n(3p, Rate-Track)", "A8 Full\n(11p, No Rate-Track)", "A8_NoFrust\n(8p, No Rate-Track)", "B4_LP\n(6p, No Rate-Track)"]
    # Exact measured values from inspect_phase5_mechanisms.py on Track 2 rho=0.20 (N=60)
    exh_50 = [0.986, 0.754, 0.712, 0.665]
    exh_50m = [0.961, 0.359, 0.377, 0.326]
    late_50 = [0.181, 0.108, 0.088, 0.045]
    late_50m = [0.083, 0.001, 0.004, 0.000]

    x_bar = np.arange(len(m_labels)) * 1.15
    w = 0.40
    b1 = ax.bar(x_bar - w / 2, exh_50, width=w, color="#2b8cbe", edgecolor="black", linewidth=0.6, label="Exhaustion t/L (p=50%, B=120)")
    b2 = ax.bar(x_bar + w / 2, exh_50m, width=w, color="#f03b20", alpha=0.85, edgecolor="black", linewidth=0.6, label="Exhaustion t/L (50%_matched, B=60)")
    for b_idx, (bars, lates) in enumerate([(b1, late_50), (b2, late_50m)]):
        for i_bar, (bar, lp_v) in enumerate(zip(bars, lates)):
            h = bar.get_height()
            dx = -0.05 if (i_bar == 0 and b_idx == 0) else (0.05 if (i_bar == 0 and b_idx == 1) else 0.0)
            dy = 0.025 if not (i_bar == 0 and b_idx == 0) else 0.045
            ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + dy, f"{h:.2f}L\n(C2-3:{lp_v:.3f})", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.axhline(1.0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_bar)
    ax.set_xticklabels(m_labels, fontsize=8.3)
    ax.set_ylim(0.0, 1.30)
    ax.set_ylabel("Mean Episode Fraction at Budget Exhaustion (t / L)")
    ax.set_title("D. Mechanistic Correlate: Early Budget Exhaustion Audit")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_both(fig, "phase5a_fig1_noise_ratio_and_did.png")


# =============================================================================
# FIGURE 2: Phase 5B Real-World Jena Climate (Natural Primary + 28-Block + Stress20)
# =============================================================================
def make_fig2() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.suptitle(
        "Phase 5B: Real-World Online Forecasting on Jena Climate (2015-2016, 28 x 600h Continuous Blocks, Zero Reset)",
        fontsize=12.2, fontweight="bold", y=0.98,
    )

    # Panel A: Natural Primary Bar Comparison (rho=0.20 & rho=0.35)
    ax = axes[0, 0]
    ev20 = d5b["evaluations"]["natural_rho20"]["models"]
    ev35 = d5b["evaluations"]["natural_rho35"]["models"]
    show = [
        ("Naive_Persistence", "Naive Persistence (0%)"),
        ("B0_AllStep", "AllStep (100% upd)"),
        ("B2_OnlineRandom", "B2 OnlineRandom"),
        ("B1_FixedInterval", "B1 FixedInterval"),
        ("ZeroShot_T1_B4_LP", "ZeroShot T1 B4_LP (6p)"),
        ("Jena_B6_PonderTTT_ValCal", "Jena PonderTTT (3p)"),
        ("Jena_B4_LP", "Jena B4_LP (6p)"),
        ("ZeroShot_T1_A8", "ZeroShot T1 A8 (11p)"),
        ("Jena_A8_NoFrust_Retrain", "Jena A8_NoFrust (8p)"),
        ("Jena_A8_Retrain", "Jena A8 Retrain (11p)"),
    ]
    y = np.arange(len(show))[::-1]
    h = 0.36
    v20 = [ev20[k]["overall_clean_mse"] for k, _ in show]
    v35 = [ev35[k]["overall_clean_mse"] for k, _ in show]
    ax.barh(y + h / 2, v20, height=h, color="#3182bd", edgecolor="black", linewidth=0.5, label="rho = 0.20")
    ax.barh(y - h / 2, v35, height=h, color="#9ecae1", edgecolor="black", linewidth=0.5, label="rho = 0.35")
    for yi, a, b in zip(y, v20, v35):
        ax.text(a + 0.004, yi + h / 2, f"{a:.4f}", va="center", fontsize=7.5, color="#084594", fontweight="bold")
        ax.text(b + 0.004, yi - h / 2, f"{b:.4f}", va="center", fontsize=7.3, color="#333333")
    ax.axvline(ev20["B1_FixedInterval"]["overall_clean_mse"], color="#d62728", linestyle="--", linewidth=1.1, label="Fixed (0.20) = 0.7323")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in show], fontsize=8.3)
    ax.set_xlim(0.66, 0.99)
    ax.set_xlabel("Overall Natural Test MSE (16,800 post-burn-in hours; lower is better)")
    ax.set_title("A. PRIMARY: Natural Jena 2015-2016 (Simple Schedules Competitive)", fontsize=9.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: 28-Block Chronological Trajectory (Natural rho=0.20)
    ax = axes[0, 1]
    bm = np.load(RES_DIR / "phase5b_jena_block_matrices.npz")
    bx = np.arange(1, 29)
    ax.plot(bx, bm["jena_natural_rho20__Naive_Persistence"][0], color="#888888", linestyle=":", linewidth=1.5, label="Naive Persistence (0.9281)")
    ax.plot(bx, bm["jena_natural_rho20__B0_AllStep"][0], color="#2ca02c", linewidth=1.8, label="AllStep 100% (0.7169)")
    ax.plot(bx, bm["jena_natural_rho20__B1_FixedInterval"][0], color="#1f77b4", linewidth=2.0, marker="s", markersize=3.5, label="B1 FixedInterval 20% (0.7323)")
    ax.plot(bx, bm["jena_natural_rho20__Jena_B6_PonderTTT_ValCal"][0], color="#ff7f0e", linestyle="--", linewidth=1.4, label="Jena PonderTTT 20% (0.7356)")
    ax.plot(bx, bm["jena_natural_rho20__Jena_A8_Retrain"].mean(axis=0), color="#d62728", linewidth=1.6, marker="o", markersize=3.2, label="Jena A8 Retrain 20% (0.7433)")
    ax.set_title("B. 28-Block Continuous Trajectory (2015-2016, Zero Weight Reset)", fontsize=9.6)
    ax.set_xlabel("Consecutive 600-Hour Chronological Test Block (2015 -> 2016)")
    ax.set_ylabel("Block Pre-Update MSE")
    ax.set_xticks([1, 5, 10, 14, 19, 24, 28])
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # Panel C: Secondary Stress20 Clean MSE (Untouched 80% Natural Hours)
    ax = axes[1, 0]
    evs = d5b["evaluations"]["stress20_rho20"]["models"]
    show_s = [
        ("B0_AllStep", "AllStep (100% upd)", "#2ca02c"),
        ("ZeroShot_T1_A8_NoFrust", "ZeroShot T1 A8_NoFrust (8p)", "#9467bd"),
        ("ZeroShot_T1_A8", "ZeroShot T1 A8 (11p)", "#d62728"),
        ("B1_FixedInterval", "B1 FixedInterval (20%)", "#7f7f7f"),
        ("Jena_B4_LP", "Jena B4_LP (6p)", "#ff7f0e"),
        ("Jena_B6_PonderTTT_ValCal", "Jena PonderTTT (3p)", "#1f77b4"),
        ("Jena_A8_Retrain", "Jena A8 Retrain (11p)", "#e377c2"),
        ("Jena_A8_NoFrust_Retrain", "Jena A8_NoFrust (8p)", "#bcbd22"),
    ]
    ys = np.arange(len(show_s))[::-1]
    vals = [evs[k]["overall_clean_mse"] for k, _, _ in show_s]
    cols = [c for _, _, c in show_s]
    ax.barh(ys, vals, height=0.62, color=cols, alpha=0.88, edgecolor="black", linewidth=0.5)
    for yi, v in zip(ys, vals):
        ax.text(v + 0.0012, yi, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold")
    ax.axvline(evs["B1_FixedInterval"]["overall_clean_mse"], color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl for _, lbl, _ in show_s], fontsize=8.3)
    ax.set_xlim(0.725, 0.785)
    ax.set_xlabel("Untouched 80% Natural-Hour MSE (lower is better)")
    ax.set_title("C. SECONDARY Stress20: 20% Contiguous Sensor Faults (rho = 0.20)")

    # Panel D: Secondary Stress20 Update Selectivity P(g|natural) vs P(g|corrupt)
    ax = axes[1, 1]
    sel_models = [
        ("ZeroShot_T1_A8", "ZeroShot\nT1 A8"),
        ("ZeroShot_T1_A8_NoFrust", "ZeroShot\nT1 A8_NF"),
        ("B1_FixedInterval", "B1\nFixed"),
        ("Jena_B6_PonderTTT_ValCal", "Jena\nPonderTTT"),
        ("Jena_B4_LP", "Jena\nB4_LP"),
        ("Jena_A8_Retrain", "Jena A8\nRetrain"),
    ]
    x_s = np.arange(len(sel_models))
    w = 0.35
    pn = [evs[k]["p_g_natural"] * 100.0 for k, _ in sel_models]
    pc = [evs[k]["p_g_corrupt"] * 100.0 for k, _ in sel_models]
    b_n = ax.bar(x_s - w / 2, pn, width=w, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5, label="P(update | Natural Hour)")
    b_c = ax.bar(x_s + w / 2, pc, width=w, color="#d62728", alpha=0.85, edgecolor="black", linewidth=0.5, label="P(update | Sensor-Fault Hour)")
    for bars in (b_n, b_c):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.6, f"{hv:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels([lbl for _, lbl in sel_models], fontsize=8.2)
    ax.set_ylim(0, 31)
    ax.set_ylabel("Realized Update Rate (%)")
    ax.set_title("D. Stress20 Selectivity (ZeroShot T1 Rejects Magnitude Faults 4x)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    save_both(fig, "phase5b_fig2_jena_natural_and_stress.png")


# =============================================================================
# FIGURE 3: Single-Thread Wall-Clock Speedup & Controller-Overhead Audit
# =============================================================================
def make_fig3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7))
    fig.suptitle(
        "Phase 5B Systems Audit: Single-Thread Wall-Clock Speedup (OMP=1, 20% Budget; B4 Proxy Withdrawn)",
        fontsize=11.6, fontweight="bold", y=1.01,
    )
    wc = d5b["wallclock_audit"]

    # Panel A: Numba Minimal-Path (17,469 steps, hidden=32)
    ax = axes[0]
    nb = wc["numba_minimal_path_hidden32"]
    nb_keys = [
        ("AllStep_100pct", "AllStep\n(100%)"),
        ("B1_FixedInterval_20pct", "Fixed\n(20%)"),
        ("B6_PonderTTT_20pct", "Ponder\n(20%)"),
        ("A8_11p_20pct", "A8 11p\n(20%)"),
        ("A5_91p_20pct", "A5 91p\n(20%)"),
        ("Frozen_FwdOnly", "Frozen\n(0%)"),
    ]
    x = np.arange(len(nb_keys))
    fwd = np.array([nb[k]["est_fwd_ms"] for k, _ in nb_keys])
    bwd = np.array([nb[k]["est_bwd_ms"] for k, _ in nb_keys])
    ovh = np.array([nb[k]["est_ctrl_overhead_ms"] for k, _ in nb_keys])
    med = np.array([nb[k]["median_ms"] for k, _ in nb_keys])
    spd = [nb[k]["net_speedup_vs_allstep"] for k, _ in nb_keys]

    ax.bar(x, fwd, width=0.58, color="#6baed6", edgecolor="black", linewidth=0.5, label="Forward Pass")
    ax.bar(x, bwd, bottom=fwd, width=0.58, color="#fd8d3c", edgecolor="black", linewidth=0.5, label="Backward + SGD")
    ax.bar(x, ovh, bottom=fwd + bwd, width=0.58, color="#de2d26", edgecolor="black", linewidth=0.5, label="Residual (Decay+Misc)")
    for xi, m, s in zip(x, med, spd):
        ax.text(xi, m + 0.5, f"{m:.1f}ms\n({s:.2f}x)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in nb_keys], fontsize=7.9)
    ax.set_ylim(0, 25.0)
    ax.set_ylabel("Median Wall-Clock Time (ms, 17,469 steps)")
    ax.set_title("A. Numba C-Speed (hidden=32, 10x Interleaved)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel B: PyTorch CPU hidden=32 (4,000 steps)
    ax = axes[1]
    pt32 = wc["pytorch_cpu_scaling"]["hidden32_552p"]
    pt_keys = [
        ("AllStep", "AllStep\n(100%)"),
        ("B1_FixedInterval", "Fixed\n(20%)"),
        ("B6_PonderTTT", "Ponder\n(20%)"),
        ("A8_11p", "A8 11p\n(21.5%)"),
        ("A5_91p", "A5 91p\n(21.5%)"),
        ("Frozen", "Frozen\n(0%)"),
    ]
    x = np.arange(len(pt_keys))
    fwd_ng = np.array([pt32[k]["est_fwd_nograd_ms"] for k, _ in pt_keys])
    tape = np.array([0.0 if k == "Frozen" else (pt32[k]["est_fwd_tape_ms"] - pt32[k]["est_fwd_nograd_ms"]) for k, _ in pt_keys])
    bwd = np.array([pt32[k]["est_bwd_ms"] for k, _ in pt_keys])
    ovh = np.array([pt32[k]["est_ctrl_overhead_ms"] for k, _ in pt_keys])
    med = np.array([pt32[k]["median_ms"] for k, _ in pt_keys])
    spd = [pt32[k]["net_speedup_vs_allstep"] for k, _ in pt_keys]

    ax.bar(x, fwd_ng, width=0.58, color="#6baed6", edgecolor="black", linewidth=0.5, label="Fwd (no_grad)")
    ax.bar(x, tape, bottom=fwd_ng, width=0.58, color="#9e9ac8", edgecolor="black", linewidth=0.5, label="Autograd Tape")
    ax.bar(x, bwd, bottom=fwd_ng + tape, width=0.58, color="#fd8d3c", edgecolor="black", linewidth=0.5, label="Backward + SGD")
    ax.bar(x, ovh, bottom=fwd_ng + tape + bwd, width=0.58, color="#de2d26", edgecolor="black", linewidth=0.5, label="Residual (Decay+Misc)")
    for xi, m, s in zip(x, med, spd):
        ax.text(xi, m + 35, f"{m:.0f}ms\n({s:.2f}x)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in pt_keys], fontsize=7.8)
    ax.set_ylim(0, 1950)
    ax.set_ylabel("Median Wall-Clock Time (ms, 4,000 steps)")
    ax.set_title("B. PyTorch CPU (hidden=32, 10x Interleaved)")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True)

    # Panel C: PyTorch CPU Width Scaling (hidden = 32, 128, 512)
    ax = axes[2]
    cfgs = [("hidden32_552p", "H=32\n(552p)"), ("hidden128_2184p", "H=128\n(2.2Kp)"), ("hidden512_8712p", "H=512\n(8.7Kp)")]
    xc = np.arange(len(cfgs))
    for mk, lbl, col, mkr, ls in [
        ("AllStep", "AllStep (100%)", "#2ca02c", "s", "-"),
        ("B1_FixedInterval", "Fixed (20%)", "#7f7f7f", "^", "--"),
        ("A8_11p", "A8 11p (20%)", "#d62728", "o", "-"),
        ("A5_91p", "A5 91p (20%)", "#9467bd", "D", ":"),
        ("Frozen", "Frozen (0%)", "#1f77b4", "v", "-."),
    ]:
        us = [wc["pytorch_cpu_scaling"][c][mk]["us_per_step"] for c, _ in cfgs]
        ax.plot(xc, us, color=col, marker=mkr, linestyle=ls, linewidth=2.0, markersize=6.0, label=lbl)
    for xi, (c, _) in enumerate(cfgs):
        s_a8 = wc["pytorch_cpu_scaling"][c]["A8_11p"]["net_speedup_vs_allstep"]
        u_a8 = wc["pytorch_cpu_scaling"][c]["A8_11p"]["us_per_step"]
        ax.annotate(f"A8: {s_a8:.2f}x", xy=(xi, u_a8), xytext=(xi, u_a8 + 30), ha="center", fontsize=8.0, color="#a01b1b", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in cfgs], fontsize=8.5)
    ax.set_xlim(-0.32, 2.32)
    ax.set_ylim(0, 520)
    ax.set_ylabel("Per-Step Wall-Clock Latency (us / step)")
    ax.set_title("C. PyTorch Scaling (H=32:10x, H=128/512:6x)")
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.62), fontsize=7.6, frameon=True, framealpha=0.94)

    plt.tight_layout()
    save_both(fig, "phase5b_fig3_wallclock_and_control_tax.png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All 3 Phase 5 publication figures generated successfully!")
