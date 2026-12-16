"""Generate Publication-Quality Figures for Phase 4 (1D Frustration-Gain Curve + Track 2 Discrete Recall)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def _save_fig(fig: plt.Figure, name: str, art_dir: Optional[Path]) -> Path:
    out = ROOT / "results" / "phase4" / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=240)
    plt.close(fig)
    if art_dir is not None:
        shutil.copy2(out, art_dir / name)
    return out


def plot_gain_sweep(art_dir: Optional[Path]) -> Path:
    p = ROOT / "results" / "phase4" / "phase4a_gain_sweep.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    lams = np.array(d["meta"]["lambdas"], dtype=np.float64)

    plt.rcParams.update({"font.size": 9.1, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))

    # (0,0) CleanMSE U-curve on UnseenGeneral (rho=0.35 & 0.20, full frustration channel vs inter-only)
    ax = axes[0, 0]
    for tag, col, lbl_r in [("rho35", "#2980b9", "rho=0.35"), ("rho20", "#e67e22", "rho=0.20")]:
        rows_f = d["results"][tag]["full_frust_channel"]["UnseenGeneral"]
        rows_i = d["results"][tag]["inter_sfast_f_only"]["UnseenGeneral"]
        m_f = np.array([r["clean_mse_mean"] for r in rows_f])
        sd_f = np.array([r["clean_mse_seed_std"] for r in rows_f])
        m_i = np.array([r["clean_mse_mean"] for r in rows_i])
        ax.plot(lams, m_f, color=col, marker="o", linewidth=2.2, label=f"{lbl_r} Full Frust Channel [w2,w5,w8]")
        ax.fill_between(lams, m_f - sd_f, m_f + sd_f, color=col, alpha=0.14)
        ax.plot(lams, m_i, color=col, linestyle="--", marker="s", markersize=4, linewidth=1.3, alpha=0.75, label=f"{lbl_r} Inter-Only [w5: s_fast*f]")
    ax.axvline(1.0, color="#27ae60", linestyle="--", linewidth=1.3, label="Learned A8 Anchor (lam=1.0)")
    ax.axvline(0.0, color="#c0392b", linestyle=":", linewidth=1.2, label="Removed Channel (lam=0.0)")
    ax.axvspan(-4.2, 0.0, color="#c0392b", alpha=0.06)
    ax.axvspan(2.0, 6.2, color="#7f8c8d", alpha=0.08)
    ax.set_xlabel("Frustration Channel Gain Scaling Factor lambda_f")
    ax.set_ylabel("UnseenGeneral Clean-Phase Mean MSE (Lower = Better)")
    ax.set_title("1D Causal Dose-Response: Symmetric U-Shaped Optimum at lambda_f = 1.0")
    ax.set_xlim(-4.2, 6.2)
    ax.legend(loc="upper center", fontsize=7.2, ncol=2)
    ax.grid(True, linestyle="--")

    # (0,1) Reactivation Stress Test U-curve (CleanMSE & Reach Rate)
    ax = axes[0, 1]
    for tag, col, lbl_r in [("rho35", "#2980b9", "rho=0.35"), ("rho20", "#e67e22", "rho=0.20")]:
        rows_r = d["results"][tag]["full_frust_channel"]["Reactivation"]
        m_r = np.array([r["clean_mse_mean"] for r in rows_r])
        rc_r = np.array([r["adapt_reach_rate"] * 100.0 for r in rows_r])
        ax.plot(lams, m_r, color=col, marker="o", linewidth=2.2, label=f"{lbl_r} Reactivation CleanMSE")
    ax2 = ax.twinx()
    for tag, col, lbl_r in [("rho35", "#2980b9", "rho=0.35"), ("rho20", "#e67e22", "rho=0.20")]:
        rows_r = d["results"][tag]["full_frust_channel"]["Reactivation"]
        rc_r = np.array([r["adapt_reach_rate"] * 100.0 for r in rows_r])
        ax2.plot(lams, rc_r, color=col, linestyle=":", marker="^", markersize=4.5, linewidth=1.6, alpha=0.8, label=f"{lbl_r} Adapt Reach %")
    ax.axvline(1.0, color="#27ae60", linestyle="--", linewidth=1.3)
    ax.axvline(0.0, color="#c0392b", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Frustration Channel Gain Scaling Factor lambda_f")
    ax.set_ylabel("Reactivation CleanMSE (Solid, Lower = Better)")
    ax2.set_ylabel("New-Regime Adaptation Reach Rate % (Dotted, Higher = Better)")
    ax.set_title("Reactivation Stress: Under-Inhibited Burn vs. Over-Inhibited Withdrawal")
    ax.set_xlim(-4.2, 6.2)
    ax2.set_ylim(-5, 105)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=7.2)
    ax.grid(True, linestyle="--")

    # (1,0) Selectivity Curves: P(g|R) vs P(g|N) across lambda_f (rho=0.35 & 0.20)
    ax = axes[1, 0]
    for tag, col, lbl_r in [("rho35", "#2980b9", "rho=0.35"), ("rho20", "#e67e22", "rho=0.20")]:
        rows = d["results"][tag]["full_frust_channel"]["UnseenGeneral"]
        ax.plot(lams, [r["p_g_clean"] for r in rows], color=col, marker="o", linewidth=2.1, label=f"{lbl_r} P(g | Clean R)")
        ax.plot(lams, [r["p_g_noise"] for r in rows], color=col, linestyle="--", marker="x", linewidth=1.9, label=f"{lbl_r} P(g | Noisy-TV N)")
    ax.axvline(1.0, color="#27ae60", linestyle="--", linewidth=1.3)
    ax.axvline(0.0, color="#c0392b", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Frustration Channel Gain Scaling Factor lambda_f")
    ax.set_ylabel("Mean Update Rate P(g_t = 1)")
    ax.set_title("Mechanism of Both Failure Flanks: Noise Hijack (lam<=0) vs. Clean Starvation (lam>=2)")
    ax.set_xlim(-4.2, 6.2)
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(True, linestyle="--")

    # (1,1) Compute Budget Utilization (Bwd calls) & D_noise across lambda_f
    ax = axes[1, 1]
    for tag, col, lbl_r, bmax in [("rho35", "#2980b9", "rho=0.35", 199.2), ("rho20", "#e67e22", "rho=0.20", 117.6)]:
        rows = d["results"][tag]["full_frust_channel"]["UnseenGeneral"]
        b_pct = [r["bwd_calls_mean"] / bmax * 100.0 for r in rows]
        ax.plot(lams, b_pct, color=col, marker="s", linewidth=2.1, label=f"{lbl_r} Budget Used %")
    ax_dn = ax.twinx()
    for tag, col, lbl_r in [("rho35", "#2980b9", "rho=0.35"), ("rho20", "#e67e22", "rho=0.20")]:
        rows = d["results"][tag]["full_frust_channel"]["UnseenGeneral"]
        ax_dn.plot(lams, [r["d_noise_mean"] for r in rows], color=col, linestyle=":", marker="d", markersize=4.5, linewidth=1.6, alpha=0.85, label=f"{lbl_r} D_noise")
    ax.axvline(1.0, color="#27ae60", linestyle="--", linewidth=1.3)
    ax.axvline(0.0, color="#c0392b", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Frustration Channel Gain Scaling Factor lambda_f")
    ax.set_ylabel("Compute Budget Consumed % (Solid)")
    ax_dn.set_ylabel("Frozen-Probe D_noise (Dotted)")
    ax.set_title("Over-Inhibition Leaves >50% of Compute Budget Unused While Starving Learning")
    ax.set_xlim(-4.2, 6.2)
    ax.set_ylim(25, 108)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_dn.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.4)
    ax.grid(True, linestyle="--")

    fig.suptitle("IRPN-TTT Phase 4A: 1D Frustration-Gain Causal Response Curves on Locked A8 (Track 1 Held-Out Streams)", fontsize=12.8, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, "phase4a_fig1_frustration_gain_curve.png", art_dir)


def plot_track2(d35: Dict[str, Any], d20: Optional[Dict[str, Any]], art_dir: Optional[Path]) -> Path:
    plt.rcParams.update({"font.size": 9.0, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8))

    gcols = {
        "ref": "#7f8c8d",
        "baseline": "#3498db",
        "zeroshot": "#8e44ad",
        "retrain": "#16a085",
        "posthoc": "#95a5a6",
    }

    for row_idx, dat in enumerate([d35] + ([d20] if d20 is not None else [])):
        rho = dat["meta"]["rho"]
        su = dat["suites"]["T2_UnseenGeneral"]

        # Left: Full CleanMSE Leaderboard separating Zero-Shot vs Re-Trained
        ax = axes[row_idx, 0]
        show_order = sorted(su.keys(), key=lambda k: su[k]["clean_mse_mean"])
        y = np.arange(len(show_order))
        vals = [su[m]["clean_mse_mean"] for m in show_order]
        errs = [su[m]["clean_mse_seed_std"] for m in show_order]
        cols = [
            "#c0392b" if m in ("T2_Retrain_A8", "ZeroShot_T1_A8") else
            ("#e67e22" if m in ("T2_Retrain_A5_NoBudget", "ZeroShot_T1_A5_NoBudget") else gcols.get(su[m]["group"], "#34495e"))
            for m in show_order
        ]
        ax.barh(y, vals, xerr=errs, height=0.72, color=cols, alpha=0.88, edgecolor="#2c3e50", capsize=2.0)
        ax.set_yticks(y)
        ax.set_yticklabels(show_order, fontsize=7.7)
        ax.invert_yaxis()
        ax.set_xlabel("Track 2 UnseenGeneral Clean-Phase MSE (Lower = Better)")
        ax.set_title(f"Track 2 Discrete Associative Recall Leaderboard (N=60, S=8, rho={rho:.2f})")
        for yi, v, e in zip(y, vals, errs):
            ax.text(v + e + 0.012, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.2)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.grid(axis="x", linestyle="--")
        if row_idx == 0:
            leg = [
                Patch(facecolor="#c0392b", label="A8 (11p: Zero-Shot & Re-Trained)"),
                Patch(facecolor="#e67e22", label="A5_NoBudget (91p: Zero-Shot & Re-Trained)"),
                Patch(facecolor="#8e44ad", label="Other Zero-Shot T1->T2 Transfers"),
                Patch(facecolor="#16a085", label="Other Re-Trained T2 Models"),
                Patch(facecolor="#3498db", label="Fixed / Online Random Baselines"),
            ]
            ax.legend(handles=leg, loc="upper right", fontsize=7.0, framealpha=0.94)

        # Right: Discrete Bit-Sign Recall Accuracy % (clean bipolar {-1,+1}^8 recall)
        ax2 = axes[row_idx, 1]
        acc_models = [
            "Ref_PhaseAware", "B0_AllStep",
            "T2_Retrain_A8", "T2_Retrain_A5_NoBudget", "ZeroShot_T1_A8", "ZeroShot_T1_A5_NoBudget",
            "T2_Retrain_A7_GAM", "T2_Retrain_A2_NoFrust", "T2_Retrain_B4_LP", "T2_Retrain_B5_HistVar",
            "T2_Retrain_A3_Linear", "T2_Retrain_A4_BudTime", "B1_FixedInterval", "T2_Retrain_B3_Surp",
        ]
        xa = np.arange(len(acc_models))
        avals = [su[m]["bit_acc_mean"] * 100.0 for m in acc_models]
        acols = [
            "#c0392b" if "A8" in m else ("#e67e22" if "A5" in m else gcols.get(su[m]["group"], "#34495e"))
            for m in acc_models
        ]
        ax2.bar(xa, avals, color=acols, alpha=0.88, edgecolor="#2c3e50")
        ax2.axhline(50.0, color="#c0392b", linestyle="--", linewidth=1.0, label="Chance (50%)")
        ax2.set_xticks(xa)
        ax2.set_xticklabels([m.replace("T2_Retrain_", "Ret_").replace("ZeroShot_T1_", "ZS_").replace("_NoBudget", "") for m in acc_models], rotation=35, ha="right", fontsize=7.4)
        ax2.set_ylabel("Discrete Bipolar Bit-Recall Accuracy (%) [Higher = Better]")
        ax2.set_title(f"Track 2 Discrete Bit-Recall Accuracy (Zero-Shot vs. Re-Trained, rho={rho:.2f})")
        ax2.set_ylim(45, 98)
        for xi, av in zip(xa, avals):
            ax2.text(xi, av + 0.6, f"{av:.1f}%", ha="center", va="bottom", fontsize=6.7)
        ax2.grid(axis="y", linestyle="--")

    fig.suptitle("IRPN-TTT Phase 4B: Cross-Task Generalization on Track 2 Discrete Associative Key-Value Recall", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, "phase4b_fig2_track2_generalization.png", art_dir)


def main() -> None:
    art_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    fg1 = plot_gain_sweep(art_dir)
    print(f"Saved -> {fg1}")
    p35 = ROOT / "results" / "phase4" / "phase4b_track2_rho35_results.json"
    p20 = ROOT / "results" / "phase4" / "phase4b_track2_rho20_results.json"
    if p35.exists():
        d35 = json.loads(p35.read_text(encoding="utf-8"))
        d20 = json.loads(p20.read_text(encoding="utf-8")) if p20.exists() else None
        fg2 = plot_track2(d35, d20, art_dir)
        print(f"Saved -> {fg2}")


if __name__ == "__main__":
    main()
