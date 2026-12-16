"""Generate Publication-Quality Figures for IRPN-TTT Phase 1 Gate-Only Timing & Interaction Results.

Produces 3 crisp multi-panel figures (copied both to results/figures/ and optional artifact dir):
  1. phase1_{tag}_fig1_leaderboard.png:
       Left  : Full 18-model OOD-General Clean-Phase MSE leaderboard (mean ± seed SD)
       Right : H1 & H2 paired relative gains (%) with Stream 95% CI & Two-Way Crossed 95% CI
  2. phase1_{tag}_fig2_mechanism.png:
       Top-L : Cognitive Selectivity Scatter: P(g|Clean) vs P(g|Noise) (non-overlapping labels)
       Top-R : Direct Frozen Probe Noise Damage D_noise
       Bot-L : Generalization across OOD-General (60), OOD-Reactivation (40), OOD-LongNoise (40)
       Bot-R : Common-Reference-Trajectory Clean-Utility VoL AUROC vs Raw VoL AUROC
  3. phase1_fig3_anatomy_and_scarcity.png (generated when both rho=0.35 & rho=0.20 exist):
       Top-L : Temporal Update Anatomy on OOD-LongNoise (R0_e45 -> R0_late -> N_0..30 -> N_30..80 -> N_80+ -> R1_e45)
       Top-R : Learned Bilinear Interaction Law of A8_ExplicitInteraction (11p, 8 seeds)
       Bot-L : Main Budget (rho=0.35) vs Tight Budget (rho=0.20) CleanMSE comparison
       Bot-R : Budget Scarcity Effect: A5_NoBudget vs M_IRPN vs A8_ExplicitInteraction at rho=0.35 & rho=0.20
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from irpn_ttt.controllers import CONTROLLER_SPECS
from irpn_ttt.fast_rollout import DIM, TEACHER_H, pack_episode, run_episode_nb
from irpn_ttt.tasks import generate_stream_episode


GROUP_COLORS = {
    "ref": "#7f8c8d",
    "heuristic": "#3498db",
    "shortcut": "#9b59b6",
    "ablation": "#e67e22",
    "interaction": "#16a085",
    "irpn": "#c0392b",
    "posthoc": "#95a5a6",
}


def _save_fig(fig: plt.Figure, name: str, art_dir: Optional[Path]) -> Path:
    out = ROOT / "results" / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=240)
    plt.close(fig)
    if art_dir is not None:
        shutil.copy2(out, art_dir / name)
    return out


def plot_single_rho(data: Dict[str, Any], tag: str, art_dir: Optional[Path]) -> List[Path]:
    rho = data["meta"]["rho"]
    n_seeds = data["meta"]["n_seeds"]
    gen = data["ood_suites"]["OOD_General"]
    react = data["ood_suites"]["OOD_Reactivation"]
    longn = data["ood_suites"]["OOD_LongNoise"]
    h1 = data["h1_comparisons"]
    h2 = data["h2_comparisons"]
    vol = data["common_vol_audit"]["models"]

    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    paths: List[Path] = []

    # ------------------------------------------------------------------
    # Fig 1: Full Leaderboard + H1/H2 Paired Gain Forest Plot
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 7.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    models_ord = sorted(gen.keys(), key=lambda k: gen[k]["clean_mse_mean"])
    y = np.arange(len(models_ord))
    vals = [gen[m]["clean_mse_mean"] for m in models_ord]
    errs = [gen[m]["clean_mse_seed_std"] for m in models_ord]
    cols = [GROUP_COLORS.get(gen[m]["group"], "#34495e") for m in models_ord]
    lbls = [f"{m} ({gen[m]['n_params']}p)" if gen[m]["n_params"] > 0 else m for m in models_ord]

    ax1.barh(y, vals, xerr=errs, height=0.72, color=cols, alpha=0.88, edgecolor="#2c3e50", capsize=2.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("OOD-General Clean-Phase Mean MSE (Lower = Better; Mean ± Seed SD)")
    ax1.set_title(f"OOD-General Leaderboard (N=60 Unseen Streams, S={n_seeds} Seeds, rho={rho:.2f})")
    for yi, v, e in zip(y, vals, errs):
        ax1.text(v + e + 0.012, yi, f"{v:.4f}", va="center", ha="left", fontsize=7.8)
    ax1.set_xlim(0, max(vals) * 1.24)
    ax1.grid(axis="x", linestyle="--")

    leg_items = [
        Patch(facecolor=GROUP_COLORS["irpn"], label="M_IRPN (92p Full)"),
        Patch(facecolor=GROUP_COLORS["interaction"], label="Interaction (A3/A7/A8)"),
        Patch(facecolor=GROUP_COLORS["ablation"], label="Signal Ablations (A1/A2/A5)"),
        Patch(facecolor=GROUP_COLORS["heuristic"], label="Classical / Heuristic (B1-B5)"),
        Patch(facecolor=GROUP_COLORS["shortcut"], label="Budget/Time Shortcuts"),
        Patch(facecolor=GROUP_COLORS["ref"], label="References / PostHoc"),
    ]
    ax1.legend(handles=leg_items, loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)

    forest_rows = [
        ("vs B1_FixedInterval", h1["B1_FixedInterval"]),
        ("vs B2_OnlineRandom", h1["B2_OnlineRandom"]),
        ("vs PostHoc_MatchedRand", h1["PostHoc_MatchedRandom"]),
        ("vs B3_SurpriseThresh", h1["B3_SurpriseThresh"]),
        ("vs B4_LearningProgress", h1["B4_LearningProgress"]),
        ("vs B5_HistoryVariance", h1["B5_HistoryVariance"]),
        ("vs A4_BudgetTimeOnly", h1["A4_BudgetTimeOnly"]),
        ("vs A1_SurpriseFamily", h2["M_IRPN_vs_A1_SurpriseFamily"]),
        ("vs A5_NoBudget", h2["M_IRPN_vs_A5_NoBudget"]),
        ("vs A3_Linear (6p)", h2["M_IRPN_vs_A3_Linear"]),
        ("vs A8_ExplicitInter (11p)", h2["M_IRPN_vs_A8_ExplicitInteraction"]),
        ("vs A2_NoFrustration (91p)", h2["M_IRPN_vs_A2_NoFrustration"]),
        ("vs A7_AdditiveGAM (91p)", h2["M_IRPN_vs_A7_AdditiveGAM"]),
    ]
    yf = np.arange(len(forest_rows))
    ax2.axvline(0.0, color="#1a1a1a", linestyle="--", linewidth=1.2)
    for idx_f, (flbl, st) in enumerate(forest_rows):
        g_val = st["rel_gain_pct"]
        slo, shi = st["ci95_stream_pct"]
        clo, chi = st["ci95_crossed_pct"]
        is_sig_cross = (st.get("p_stream_wilcoxon_holm", st["p_stream_wilcoxon"]) < 0.05) and (clo > 0 or chi < 0)
        is_sig_stream = st.get("p_stream_wilcoxon_holm", st["p_stream_wilcoxon"]) < 0.05
        if g_val > 0 and is_sig_cross:
            col = "#27ae60"
        elif g_val > 0 and is_sig_stream:
            col = "#2980b9"
        elif g_val < 0 and is_sig_cross:
            col = "#c0392b"
        else:
            col = "#7f8c8d"
        ax2.plot([clo, chi], [idx_f, idx_f], color=col, linewidth=1.5, alpha=0.55)
        ax2.plot([slo, shi], [idx_f, idx_f], color=col, linewidth=3.6, alpha=0.92)
        ax2.scatter([g_val], [idx_f], color=col, s=44, zorder=5, edgecolor="#1a1a1a", linewidth=0.6)
        ax2.text(max(chi, shi, g_val) + 0.9, idx_f, f"{g_val:+.1f}% ({st['seed_wins']})", va="center", fontsize=7.6)

    ax2.set_yticks(yf)
    ax2.set_yticklabels([r[0] for r in forest_rows], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlabel("M_IRPN Relative MSE Reduction (%) [Positive = M_IRPN Better]\nGreen: Crossed Sig | Blue: Stream-Only Sig | Thick: Stream 95% CI | Thin: Crossed 95% CI")
    ax2.set_title("Paired Effect Sizes & Two-Way Crossed Confidence Intervals")
    lo_all = min(r[1]["ci95_crossed_pct"][0] for r in forest_rows)
    hi_all = max(r[1]["ci95_crossed_pct"][1] for r in forest_rows)
    ax2.set_xlim(min(-10.0, lo_all - 3.0), hi_all + 18.0)
    ax2.grid(axis="x", linestyle="--")

    fig.suptitle(f"IRPN-TTT Phase 1 Gate-Only Results (Budget rho={rho:.2f}, 17 Models + MatchedRandom)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    paths.append(_save_fig(fig, f"phase1_{tag}_fig1_leaderboard.png", art_dir))

    # ------------------------------------------------------------------
    # Fig 2: Mechanism Diagnostics (Selectivity, D_noise, Stress Suites, VoL)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.4))

    ax = axes[0, 0]
    ax.plot([0, 0.75], [0, 0.75], color="#7f8c8d", linestyle=":", linewidth=1.2, label="Unselective P(g|R)=P(g|N)")
    scatter_offsets = {
        "Ref_PhaseAware": (7, -2),
        "B1_FixedInterval": (-52, 8),
        "B2_OnlineRandom": (7, 9),
        "B3_SurpriseThresh": (-48, 8),
        "B4_LearningProgress": (7, -11),
        "B5_HistoryVariance": (-58, -11),
        "A4_BudgetTimeOnly": (-68, 12),
        "A1_SurpriseFamily": (-42, 9),
        "A2_NoFrustration": (7, -3),
        "A5_NoBudget": (-56, -2),
        "A3_Linear": (7, 5),
        "A7_AdditiveNonlinear": (7, 10),
        "A8_ExplicitInteraction": (-54, -12),
        "M_IRPN": (7, -14),
    }
    for m, offset in scatter_offsets.items():
        r = gen[m]
        c = GROUP_COLORS.get(r["group"], "#34495e")
        sz = 105 if m in ("M_IRPN", "A8_ExplicitInteraction", "A5_NoBudget", "Ref_PhaseAware") else 52
        mk = "*" if m == "M_IRPN" else ("D" if m == "Ref_PhaseAware" else ("s" if m in ("A8_ExplicitInteraction", "A5_NoBudget") else "o"))
        ax.scatter(r["p_g_noise"], r["p_g_clean"], color=c, s=sz, marker=mk, edgecolor="#1a1a1a", linewidth=0.7, zorder=4)
        short = m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_HistoryVariance", "_HistVar").replace("_BudgetTimeOnly", "_BudTime").replace("_SurpriseFamily", "_SurpFam").replace("_SurpriseThresh", "_SurpThr").replace("_NoFrustration", "_NoFrust").replace("_FixedInterval", "_Fixed").replace("_OnlineRandom", "_Rand")
        ax.annotate(short, (r["p_g_noise"], r["p_g_clean"]), textcoords="offset points", xytext=offset, fontsize=7.0,
                    arrowprops=dict(arrowstyle="-", color="#95a5a6", lw=0.6))
    ax.set_xlabel("Update Rate on Unlearnable Noisy-TV P(g | N)  [Lower = Better]")
    ax.set_ylabel("Update Rate on Learnable Clean Regimes P(g | R)  [Higher = Better]")
    ax.set_title("Cognitive Selectivity: Avoiding Noisy-TV While Investing in Clean Regimes")
    ax.set_xlim(-0.04, 0.75)
    ax.set_ylim(-0.02, 0.62)
    ax.grid(True, linestyle="--")

    ax = axes[0, 1]
    dn_models = [
        "Ref_PhaseAware", "A8_ExplicitInteraction", "A5_NoBudget", "M_IRPN", "A7_AdditiveNonlinear",
        "A2_NoFrustration", "A3_Linear", "B4_LearningProgress",
        "B5_HistoryVariance", "B3_SurpriseThresh", "B1_FixedInterval", "B0_AllStep",
    ]
    x_dn = np.arange(len(dn_models))
    dn_vals = [gen[m]["d_noise_mean"] for m in dn_models]
    dn_cols = [GROUP_COLORS.get(gen[m]["group"], "#34495e") for m in dn_models]
    ax.bar(x_dn, dn_vals, color=dn_cols, alpha=0.88, edgecolor="#2c3e50")
    ax.set_xticks(x_dn)
    ax.set_xticklabels([m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_HistoryVariance", "_HistVar").replace("_SurpriseThresh", "_Surp").replace("_NoFrustration", "_NoFrust").replace("_FixedInterval", "_Fixed") for m in dn_models], rotation=34, ha="right", fontsize=7.6)
    ax.set_ylabel("Frozen Probe Noise Damage D_noise (Lower = Better)")
    ax.set_title("Memory Retention Audit: Direct Probe Corruption During Noisy-TV")
    for xi, dv in zip(x_dn, dn_vals):
        ax.text(xi, dv + 0.015, f"{dv:+.2f}", ha="center", va="bottom", fontsize=7.1)
    ax.set_ylim(0, max(dn_vals) * 1.18)
    ax.grid(axis="y", linestyle="--")

    ax = axes[1, 0]
    st_models = [
        "Ref_PhaseAware", "A5_NoBudget", "A8_ExplicitInteraction", "M_IRPN",
        "A7_AdditiveNonlinear", "B4_LearningProgress", "A2_NoFrustration",
        "B5_HistoryVariance", "B1_FixedInterval", "B3_SurpriseThresh",
    ]
    xs = np.arange(len(st_models))
    w = 0.26
    ax.bar(xs - w, [gen[m]["clean_mse_mean"] for m in st_models], width=w, label="OOD-General (60)", color="#2980b9", alpha=0.9)
    ax.bar(xs, [react[m]["clean_mse_mean"] for m in st_models], width=w, label="OOD-Reactivation (40)", color="#e67e22", alpha=0.9)
    ax.bar(xs + w, [longn[m]["clean_mse_mean"] for m in st_models], width=w, label="OOD-LongNoise (40)", color="#8e44ad", alpha=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_HistoryVariance", "_HistVar").replace("_SurpriseThresh", "_Surp").replace("_NoFrustration", "_NoFrust").replace("_FixedInterval", "_Fixed") for m in st_models], rotation=32, ha="right", fontsize=7.6)
    ax.set_ylabel("Clean-Phase Mean MSE (Lower = Better)")
    ax.set_title("Generalization Across Stress Splits (Shutdown & Long-Noise Retention)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(axis="y", linestyle="--")

    ax = axes[1, 1]
    vm = [
        "A5_NoBudget", "A8_ExplicitInteraction", "M_IRPN", "A7_AdditiveNonlinear",
        "A2_NoFrustration", "B5_HistoryVariance", "A3_Linear", "B4_LearningProgress",
        "A1_SurpriseFamily", "A4_BudgetTimeOnly", "B3_SurpriseThresh",
    ]
    xv = np.arange(len(vm))
    w2 = 0.36
    vc = [vol[m]["clean_vol_auroc_mean"] for m in vm]
    vr = [vol[m]["raw_vol_auroc_mean"] for m in vm]
    ax.bar(xv - w2 / 2, vc, width=w2, label="Clean-Utility VoL AUROC (True Task Utility)", color="#27ae60", alpha=0.9, edgecolor="#2c3e50")
    ax.bar(xv + w2 / 2, vr, width=w2, label="Raw Stream VoL AUROC (Zero-Shrinkage Artifact)", color="#95a5a6", alpha=0.75, edgecolor="#2c3e50")
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.1)
    ax.set_xticks(xv)
    ax.set_xticklabels([m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_HistoryVariance", "_HistVar").replace("_BudgetTimeOnly", "_BudTime").replace("_SurpriseFamily", "_SurpFam").replace("_SurpriseThresh", "_Surp").replace("_NoFrustration", "_NoFrust") for m in vm], rotation=34, ha="right", fontsize=7.6)
    ax.set_ylabel("Common-Trajectory ROC-AUC")
    ax.set_title("Short-Term Clean Learning-Value Alignment (Shared Reference Trajectory)")
    ax.set_ylim(0.35, min(1.0, max(max(vc), max(vr)) + 0.10))
    for xi, a in zip(xv, vc):
        ax.text(xi - w2 / 2, a + 0.008, f"{a:.2f}", ha="center", va="bottom", fontsize=6.9)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.grid(axis="y", linestyle="--")

    fig.suptitle(f"IRPN-TTT Phase 1 Mechanism, Memory Retention, Stress Splits & VoL Alignment (rho={rho:.2f})", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    paths.append(_save_fig(fig, f"phase1_{tag}_fig2_mechanism.png", art_dir))
    return paths


def plot_anatomy_and_scarcity(d35: Dict[str, Any], d20: Dict[str, Any], art_dir: Optional[Path]) -> Path:
    """Fig 3: Temporal Update Anatomy + A8 Learned Interaction Law + Budget Scarcity Comparison (rho=0.35 vs 0.20)."""
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))

    # (0,0) Temporal Update Anatomy across OOD-LongNoise (rho=0.35)
    ax = axes[0, 0]
    eps = [pack_episode(generate_stream_episode(32000 + i, "ln", "long_noise", DIM, TEACHER_H), rhos=(0.35,)) for i in range(40)]
    ckpt35 = ROOT / "results" / "checkpoints_rho35"
    stages = ["R0\n(0-45)", "R0\n(60+)", "Noise\n(0-30)", "Noise\n(30-80)", "Noise\n(80+)", "R0\nRecur", "R1 New\n(0-45)"]
    curve_specs = [
        ("Ref_PhaseAware", "#2c3e50", "--", "o"),
        ("B3_SurpriseThresh", "#7f8c8d", ":", "x"),
        ("A2_NoFrustration", "#e67e22", "-.", "^"),
        ("A7_AdditiveNonlinear", "#3498db", "-", "v"),
        ("M_IRPN", "#c0392b", "-", "*"),
        ("A8_ExplicitInteraction", "#16a085", "-", "s"),
        ("A5_NoBudget", "#8e44ad", "-", "D"),
    ]
    x_st = np.arange(len(stages))
    for m, col, ls, mk in curve_specs:
        spec = CONTROLLER_SPECS[m]
        p_list = [np.array(json.loads((ckpt35 / f"{m}_s{s}.json").read_text(encoding="utf-8"))["params"]) for s in range(8)] if spec.trainable else [np.zeros(1)]
        bins = [[] for _ in range(len(stages))]
        for pv in p_list:
            for ep in eps:
                g = run_episode_nb(ep, spec.kind_id, pv, rho=0.35, compute_probes=False, record_traces=True)["g_trace"]
                s0, sn, srec, s1 = [(int(ep.seg_starts[k]), int(ep.seg_ends[k])) for k in range(4)]
                bins[0].append(float(g[s0[0] : s0[0] + 45].mean()))
                bins[1].append(float(g[s0[0] + 60 : s0[1]].mean()))
                bins[2].append(float(g[sn[0] : sn[0] + 30].mean()))
                bins[3].append(float(g[sn[0] + 30 : sn[0] + 80].mean()))
                bins[4].append(float(g[sn[0] + 80 : sn[1]].mean()))
                bins[5].append(float(g[srec[0] : srec[1]].mean()))
                bins[6].append(float(g[s1[0] : s1[0] + 45].mean()))
        means = [float(np.mean(b)) for b in bins]
        lbl = m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt (11p)").replace("_SurpriseThresh", "_SurpThr").replace("_NoFrustration", "_NoFrust")
        ax.plot(x_st, means, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6, label=lbl)
    ax.axvspan(1.6, 4.4, color="#c0392b", alpha=0.08, label="Noisy-TV Region")
    ax.set_xticks(x_st)
    ax.set_xticklabels(stages, fontsize=8.0)
    ax.set_ylabel("Mean Update Probability P(g_t = 1)")
    ax.set_title("Temporal Update Anatomy on OOD-LongNoise (rho=0.35)")
    ax.set_ylim(-0.04, 1.08)
    ax.legend(loc="upper right", fontsize=7.0, ncol=2)
    ax.grid(True, linestyle="--")

    # (0,1) Learned Unit-Norm Weights of A8_ExplicitInteraction (11p) across 8 seeds (both rho=0.35 & 0.20)
    ax = axes[0, 1]
    wnames = ["s_fast", "s_slow", "frust", "lp", "b_rem", "s_fast*f", "s_fast*lp", "s_fast*b", "f*b", "s_fast*s_slow", "bias"]
    W35, W20 = [], []
    for s in range(8):
        w1 = np.array(json.loads((ROOT / "results" / "checkpoints_rho35" / f"A8_ExplicitInteraction_s{s}.json").read_text())["params"])
        W35.append(w1 / (np.linalg.norm(w1) + 1e-12))
        w2 = np.array(json.loads((ROOT / "results" / "checkpoints_rho20" / f"A8_ExplicitInteraction_s{s}.json").read_text())["params"])
        W20.append(w2 / (np.linalg.norm(w2) + 1e-12))
    W35, W20 = np.array(W35), np.array(W20)
    xw = np.arange(len(wnames))
    wb = 0.36
    ax.axhline(0.0, color="#1a1a1a", linewidth=1.0)
    ax.bar(xw - wb / 2, W35.mean(axis=0), yerr=W35.std(axis=0), width=wb, color="#16a085", alpha=0.88, capsize=2.5, label="rho=0.35 (8 seeds)")
    ax.bar(xw + wb / 2, W20.mean(axis=0), yerr=W20.std(axis=0), width=wb, color="#e67e22", alpha=0.88, capsize=2.5, label="rho=0.20 (8 seeds)")
    ax.axvspan(4.5, 9.5, color="#16a085", alpha=0.07)
    ax.set_xticks(xw)
    ax.set_xticklabels(wnames, rotation=32, ha="right", fontsize=8.0)
    ax.set_ylabel("Unit-Norm Learned Weight (Mean ± Seed SD)")
    ax.set_title("Interpretable Interaction Law Learned by A8_ExplicitInteraction (11p)")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", linestyle="--")

    # (1,0) Budget Comparison: OOD-General CleanMSE at rho=0.35 vs rho=0.20
    ax = axes[1, 0]
    cmp_models = [
        "Ref_PhaseAware", "A5_NoBudget", "A8_ExplicitInteraction", "M_IRPN",
        "A7_AdditiveNonlinear", "B4_LearningProgress", "B5_HistoryVariance",
        "A2_NoFrustration", "A3_Linear", "B1_FixedInterval", "B3_SurpriseThresh",
    ]
    xc = np.arange(len(cmp_models))
    wc = 0.36
    g35 = d35["ood_suites"]["OOD_General"]
    g20 = d20["ood_suites"]["OOD_General"]
    v35 = [g35[m]["clean_mse_mean"] for m in cmp_models]
    v20 = [g20[m]["clean_mse_mean"] for m in cmp_models]
    ax.bar(xc - wc / 2, v35, width=wc, label="Main Budget rho=0.35", color="#2980b9", alpha=0.9, edgecolor="#2c3e50")
    ax.bar(xc + wc / 2, v20, width=wc, label="Tight Budget rho=0.20", color="#e67e22", alpha=0.9, edgecolor="#2c3e50")
    ax.set_xticks(xc)
    ax.set_xticklabels([m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_HistoryVariance", "_HistVar").replace("_SurpriseThresh", "_Surp").replace("_NoFrustration", "_NoFrust").replace("_FixedInterval", "_Fixed") for m in cmp_models], rotation=32, ha="right", fontsize=7.8)
    ax.set_ylabel("OOD-General Clean-Phase Mean MSE (Lower = Better)")
    ax.set_title("Main Budget (rho=0.35) vs. Tight Scarcity Budget (rho=0.20)")
    ax.legend(loc="upper left", fontsize=8.2)
    ax.grid(axis="y", linestyle="--")

    # (1,1) Relative Gain over B1_FixedInterval at rho=0.35 vs rho=0.20
    ax = axes[1, 1]
    gain_models = ["A5_NoBudget", "A8_ExplicitInteraction", "M_IRPN", "A7_AdditiveNonlinear", "B4_LearningProgress", "A2_NoFrustration", "A3_Linear", "B3_SurpriseThresh"]
    xg = np.arange(len(gain_models))
    base35 = g35["B1_FixedInterval"]["clean_mse_mean"]
    base20 = g20["B1_FixedInterval"]["clean_mse_mean"]
    rg35 = [(base35 - g35[m]["clean_mse_mean"]) / base35 * 100.0 for m in gain_models]
    rg20 = [(base20 - g20[m]["clean_mse_mean"]) / base20 * 100.0 for m in gain_models]
    ax.axhline(0.0, color="#1a1a1a", linestyle="--", linewidth=1.1)
    ax.bar(xg - wc / 2, rg35, width=wc, label="rho=0.35 Gain vs FixedInterval (%)", color="#2980b9", alpha=0.9, edgecolor="#2c3e50")
    ax.bar(xg + wc / 2, rg20, width=wc, label="rho=0.20 Gain vs FixedInterval (%)", color="#e67e22", alpha=0.9, edgecolor="#2c3e50")
    for xi, a, b in zip(xg, rg35, rg20):
        ax.text(xi - wc / 2, a + (1.0 if a >= 0 else -3.5), f"{a:+.1f}%", ha="center", va="bottom", fontsize=6.8)
        ax.text(xi + wc / 2, b + (1.0 if b >= 0 else -3.5), f"{b:+.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xg)
    ax.set_xticklabels([m.replace("_AdditiveNonlinear", "_GAM").replace("_ExplicitInteraction", "_ExplInt").replace("_LearningProgress", "_LP").replace("_SurpriseThresh", "_Surp").replace("_NoFrustration", "_NoFrust") for m in gain_models], rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel("Relative MSE Reduction vs. B1_FixedInterval (%)")
    ax.set_title("Does Tighter Scarcity Amplify Affective Gating & Budget Signals?")
    ax.legend(loc="lower left", fontsize=8.0)
    ax.grid(axis="y", linestyle="--")

    fig.suptitle("IRPN-TTT Mechanistic Anatomy, Interpretable Bilinear Law & Budget Scarcity Analysis", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, "phase1_fig3_anatomy_and_scarcity.png", art_dir)


def main() -> None:
    art_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    loaded = {}
    for tag in ("rho35", "rho20"):
        p = ROOT / "results" / f"phase1_{tag}_results.json"
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            loaded[tag] = data
            for fg in plot_single_rho(data, tag, art_dir):
                print(f"Saved -> {fg}")
    if "rho35" in loaded and "rho20" in loaded:
        fg3 = plot_anatomy_and_scarcity(loaded["rho35"], loaded["rho20"], art_dir)
        print(f"Saved -> {fg3}")


if __name__ == "__main__":
    main()
