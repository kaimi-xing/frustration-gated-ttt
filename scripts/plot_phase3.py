"""Generate Publication-Quality Figures for Phase 3A Adaptive Learning-Rate (eta_t) Probing Results."""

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
import numpy as np

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION
from irpn_ttt.fast_rollout import DIM, ETA0, TEACHER_H, pack_episode
from irpn_ttt.phase3_rollout import (
    ETA_KIND_BILINEAR,
    ETA_KIND_FIXED,
    ETA_KIND_LINEAR,
    ETA_KIND_ORACLE_PHASE,
    run_episode_p3_nb,
)
from irpn_ttt.tasks import generate_stream_episode


GROUP_COLS = {
    "ref": "#7f8c8d",
    "baseline": "#95a5a6",
    "anchor": "#2c3e50",
    "uniform_low": "#3498db",
    "locked_eta": "#e67e22",
    "joint": "#c0392b",
}


def _save_fig(fig: plt.Figure, name: str, art_dir: Optional[Path]) -> Path:
    out = ROOT / "results" / "phase3" / "figures" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=240)
    plt.close(fig)
    if art_dir is not None:
        shutil.copy2(out, art_dir / name)
    return out


def plot_phase3_summary(d35: Dict[str, Any], d20: Optional[Dict[str, Any]], art_dir: Optional[Path]) -> List[Path]:
    plt.rcParams.update({"font.size": 9.1, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.25})
    paths: List[Path] = []

    # ------------------------------------------------------------------
    # Fig 1: CleanMSE vs D_noise Pareto Frontier (General & LongNoise) + Dev Uniform Curve
    # ------------------------------------------------------------------
    pilot_path = ROOT / "results" / "phase3" / "phase3_dev_pilot.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))

    for col_idx, (suite_key, pilot_key, title_s) in enumerate([
        ("P3_UnseenGeneral", "Dev_General_40", "Brand-New Held-Out UnseenGeneral (N=60)"),
        ("P3_LongNoise", "Dev_LongNoise_30", "Brand-New Held-Out LongNoise Stress (N=40)"),
    ]):
        # Top row: rho=0.35, Bottom row: rho=0.20 (if available)
        datasets = [(0, "rho35", d35)]
        if d20 is not None:
            datasets.append((1, "rho20", d20))

        for row_idx, rtag, dat in datasets:
            ax = axes[row_idx, col_idx]
            su = dat["suites"][suite_key]
            rho = dat["meta"]["rho"]

            # Plot Uniform Low-LR Dev Pareto curve as dashed blue baseline reference
            if pilot is not None and rtag in pilot:
                prows = pilot[rtag][pilot_key]
                etas_u = [0.065, 0.045, 0.030, 0.020, 0.012, 0.006]
                ux = [prows[f"A8_FixedEta_{e:.3f}"]["d_noise"] for e in etas_u]
                uy = [prows[f"A8_FixedEta_{e:.3f}"]["clean_mse"] for e in etas_u]
                ax.plot(ux, uy, color="#3498db", linestyle="--", linewidth=1.6, alpha=0.65, label="Uniform Low-LR Curve (Dev)")

            plot_arms = [
                ("P3_Ref_PhaseAware", "Ref_PhaseAware", "D", 75, (6, 4)),
                ("P3_OracleEta_OnLockedA8", "OracleEta_OnA8", "P", 85, (7, 4)),
                ("P3_LockedA8_FixedEta0", "LockedA8 (0.065)", "s", 80, (-74, 14)),
                ("P3_LockedA8_UniformLow_0.030", "UnifLow 0.030", "o", 60, (6, 4)),
                ("P3_LockedA8_UniformLow_0.020", "UnifLow 0.020", "o", 60, (6, 4)),
                ("P3_RetunedA8_UniformLow_0.030", "Retuned 0.030", "^", 65, (6, 4)),
                ("P3_A5_FixedEta0", "A5 (0.065)", "v", 60, (-56, 18)),
                ("P3_LockedA8_EtaBilinear_Cap", "Lock+BiCap", "s", 85, (-68, -14)),
                ("P3_LockedA8_EtaBilinear_Flex", "Lock+BiFlex", "s", 85, (6, 6)),
                ("P3_Joint_A8_EtaCap", "Joint+BiCap", "*", 130, (-68, -24)),
                ("P3_Joint_A8_EtaFlex", "Joint+BiFlex", "*", 130, (6, -10)),
            ]
            for arm, short, mk, sz, offs in plot_arms:
                if arm not in su:
                    continue
                r = su[arm]
                c = GROUP_COLS.get(r["group"], "#34495e")
                ax.scatter(r["d_noise_mean"], r["clean_mse_mean"], color=c, marker=mk, s=sz, edgecolor="#1a1a1a", linewidth=0.7, zorder=5)
                ax.annotate(short, (r["d_noise_mean"], r["clean_mse_mean"]), textcoords="offset points", xytext=offs, fontsize=7.0,
                            arrowprops=dict(arrowstyle="-", color="#95a5a6", lw=0.6))

            ax.axvline(0.15, color="#27ae60", linestyle=":", linewidth=1.1, label="0.15 Exploratory D_noise Mark")
            ax.set_xlabel("Direct Frozen-Probe Noise Damage D_noise (Lower = Better)")
            ax.set_ylabel("Clean-Phase Mean MSE (Lower = Better)")
            ax.set_title(f"{title_s} | rho={rho:.2f}")
            ax.grid(True, linestyle="--")
            if row_idx == 0 and col_idx == 0:
                ax.legend(loc="upper right", fontsize=7.4)

    fig.suptitle("IRPN-TTT Phase 3A: CleanMSE vs. Noise Memory Damage Pareto Frontier (Lower-Left = Better)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    paths.append(_save_fig(fig, "phase3_fig1_pareto_frontier.png", art_dir))

    # ------------------------------------------------------------------
    # Fig 2: Temporal eta_t Trajectory + Learned eta_t Weights + Pre/Post Probe & Adapt Diagnostics (rho=0.35 & 0.20)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4))

    # (0,0) Temporal Mean eta_t across P3_LongNoise stages (rho=0.35)
    ax = axes[0, 0]
    eps_ln = [pack_episode(generate_stream_episode(51000 + i, "p3_ln", "long_noise", DIM, TEACHER_H), rhos=(0.35,)) for i in range(40)]
    ckpt35 = ROOT / "results" / "phase3" / "checkpoints_rho35"
    stages = ["R0\n(0-45)", "R0\n(60+)", "Noise\n(0-30)", "Noise\n(30-80)", "Noise\n(80+)", "R0\nRecur", "R1 New\n(0-45)"]
    x_st = np.arange(len(stages))
    eta_curves = [
        ("P3_LockedA8_EtaBilinear_Cap", ETA_KIND_BILINEAR, 0.004, ETA0, "#e67e22", "-", "s", "LockA8 + BiCap (<=0.065)"),
        ("P3_LockedA8_EtaBilinear_Flex", ETA_KIND_BILINEAR, 0.004, 0.100, "#d35400", "--", "^", "LockA8 + BiFlex (<=0.100)"),
        ("P3_Joint_A8_EtaCap", ETA_KIND_BILINEAR, 0.004, ETA0, "#c0392b", "-", "*", "Joint + BiCap (<=0.065)"),
        ("P3_Joint_A8_EtaFlex", ETA_KIND_BILINEAR, 0.004, 0.100, "#8e44ad", "--", "D", "Joint + BiFlex (<=0.100)"),
        ("P3_LockedA8_EtaLinear_Cap", ETA_KIND_LINEAR, 0.004, ETA0, "#16a085", ":", "o", "LockA8 + LinearCap"),
    ]
    ax.axhline(ETA0, color="#2c3e50", linestyle=":", linewidth=1.2, label="Fixed eta0 = 0.065")
    ax.axhline(0.030, color="#3498db", linestyle=":", linewidth=1.2, label="Uniform Low = 0.030")
    for m, ek, emin, emax, col, ls, mk, lbl in eta_curves:
        bins = [[] for _ in range(len(stages))]
        for s in range(8):
            ck = json.loads((ckpt35 / f"{m}_s{s}.json").read_text(encoding="utf-8"))
            gp = np.array(ck["gate_params"], dtype=np.float64)
            epv = np.array(ck["eta_params"], dtype=np.float64)
            for ep in eps_ln:
                out = run_episode_p3_nb(ep, KIND_A8_EXPLICIT_INTERACTION, gp, ek, epv, emin, emax, 0.35, False, True)
                gt, et = out["g_trace"], out["eta_trace"]
                s0, sn, srec, s1 = [(int(ep.seg_starts[k]), int(ep.seg_ends[k])) for k in range(4)]
                slices = [
                    (s0[0], s0[0] + 45), (s0[0] + 60, s0[1]),
                    (sn[0], sn[0] + 30), (sn[0] + 30, sn[0] + 80), (sn[0] + 80, sn[1]),
                    (srec[0], srec[1]), (s1[0], s1[0] + 45),
                ]
                for bi, (a, b) in enumerate(slices):
                    sub_g = gt[a:b]
                    sub_e = et[a:b]
                    if np.any(sub_g == 1):
                        bins[bi].append(float(sub_e[sub_g == 1].mean()))
        means = [float(np.mean(b)) if b else float("nan") for b in bins]
        ax.plot(x_st, means, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5, label=lbl)
    ax.axvspan(1.6, 4.4, color="#c0392b", alpha=0.08)
    ax.set_xticks(x_st)
    ax.set_xticklabels(stages, fontsize=8.0)
    ax.set_ylabel("Mean Active Learning Rate E[eta_t | g_t=1]")
    ax.set_title("Learned Temporal Learning-Rate Schedule on P3_LongNoise (rho=0.35)")
    ax.legend(loc="upper right", fontsize=6.9, ncol=2)
    ax.grid(True, linestyle="--")

    # (0,1) Pre-Noise vs Post-Noise Frozen Probe P0 on P3_LongNoise (rho=0.35)
    ax = axes[0, 1]
    probe_arms = [
        "P3_Ref_PhaseAware", "P3_OracleEta_OnLockedA8", "P3_LockedA8_FixedEta0",
        "P3_LockedA8_UniformLow_0.030", "P3_LockedA8_UniformLow_0.020",
        "P3_RetunedA8_UniformLow_0.030", "P3_LockedA8_EtaBilinear_Cap",
        "P3_LockedA8_EtaBilinear_Flex", "P3_Joint_A8_EtaCap", "P3_Joint_A8_EtaFlex",
    ]
    su_ln = d35["suites"]["P3_LongNoise"]
    xp = np.arange(len(probe_arms))
    w = 0.36
    pre_v = [su_ln[m]["pre_noise_probe_mse"] for m in probe_arms]
    post_v = [su_ln[m]["post_noise_probe_mse"] for m in probe_arms]
    ax.bar(xp - w / 2, pre_v, width=w, color="#2980b9", alpha=0.9, label="Pre-Noise Probe P0 (Lower = Better Learned)")
    ax.bar(xp + w / 2, post_v, width=w, color="#c0392b", alpha=0.85, label="Post-Noise Probe P0 (Lower = Better Retained)")
    ax.set_xticks(xp)
    ax.set_xticklabels([m.replace("P3_", "").replace("LockedA8_", "Lock_").replace("UniformLow_", "Unif").replace("RetunedA8_", "Ret_").replace("Bilinear_", "Bi") for m in probe_arms], rotation=34, ha="right", fontsize=7.4)
    ax.set_ylabel("Frozen Read-Only Probe P0 MSE")
    ax.set_title("Pre-Noise Learning Quality vs. Post-Noise Retention (P3_LongNoise, rho=0.35)")
    ax.legend(loc="upper left", fontsize=7.6)
    ax.grid(axis="y", linestyle="--")

    # (1,0) Learned eta_t weights of P3_Joint_A8_EtaCap (11p, rho=0.35 & rho=0.20)
    ax = axes[1, 0]
    wnames = ["s_fast", "s_slow", "frust", "lp", "b_rem", "s_fast*f", "s_fast*lp", "s_fast*b", "f*b", "s_fast*s_slow", "bias"]
    W35 = []
    for s in range(8):
        w1 = np.array(json.loads((ckpt35 / f"P3_Joint_A8_EtaCap_s{s}.json").read_text())["eta_params"], dtype=np.float64)
        W35.append(w1 / (np.linalg.norm(w1) + 1e-12))
    W35 = np.array(W35)
    xw = np.arange(len(wnames))
    ax.axhline(0.0, color="#1a1a1a", linewidth=1.0)
    if d20 is not None:
        ckpt20 = ROOT / "results" / "phase3" / "checkpoints_rho20"
        W20 = []
        for s in range(8):
            w2 = np.array(json.loads((ckpt20 / f"P3_Joint_A8_EtaCap_s{s}.json").read_text())["eta_params"], dtype=np.float64)
            W20.append(w2 / (np.linalg.norm(w2) + 1e-12))
        W20 = np.array(W20)
        ax.bar(xw - 0.18, W35.mean(axis=0), yerr=W35.std(axis=0), width=0.35, color="#c0392b", alpha=0.88, capsize=2.5, label="rho=0.35 (8 seeds)")
        ax.bar(xw + 0.18, W20.mean(axis=0), yerr=W20.std(axis=0), width=0.35, color="#e67e22", alpha=0.88, capsize=2.5, label="rho=0.20 (8 seeds)")
    else:
        ax.bar(xw, W35.mean(axis=0), yerr=W35.std(axis=0), width=0.55, color="#c0392b", alpha=0.88, capsize=2.5, label="rho=0.35 (8 seeds)")
    ax.set_xticks(xw)
    ax.set_xticklabels(wnames, rotation=32, ha="right", fontsize=7.8)
    ax.set_ylabel("Unit-Norm Learned eta_t Weight")
    ax.set_title("Learned Bilinear eta_t Modulation Weights (P3_Joint_A8_EtaCap)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(axis="y", linestyle="--")

    # (1,1) Adaptation Speed (RMST) & Reach Rate across P3_UnseenGeneral (rho=0.35)
    ax = axes[1, 1]
    ad_arms = [
        "P3_Ref_PhaseAware", "P3_LockedA8_FixedEta0", "P3_A5_FixedEta0",
        "P3_LockedA8_UniformLow_0.030", "P3_RetunedA8_UniformLow_0.030",
        "P3_LockedA8_EtaLinear_Cap", "P3_LockedA8_EtaBilinear_Cap",
        "P3_LockedA8_EtaBilinear_Flex", "P3_Joint_A8_EtaCap", "P3_Joint_A8_EtaFlex",
    ]
    su_g = d35["suites"]["P3_UnseenGeneral"]
    xa = np.arange(len(ad_arms))
    rmsts = [su_g[m]["adapt_rmst_mean"] for m in ad_arms]
    rates = [su_g[m]["adapt_reach_rate"] * 100.0 for m in ad_arms]
    cols_a = [GROUP_COLS.get(su_g[m]["group"], "#34495e") for m in ad_arms]
    ax.bar(xa, rmsts, color=cols_a, alpha=0.88, edgecolor="#2c3e50")
    for xi, rm, rt in zip(xa, rmsts, rates):
        ax.text(xi, rm + 1.5, f"{rm:.1f}\n({rt:.0f}%)", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xa)
    ax.set_xticklabels([m.replace("P3_", "").replace("LockedA8_", "Lock_").replace("UniformLow_", "Unif").replace("RetunedA8_", "Ret_").replace("Bilinear_", "Bi") for m in ad_arms], rotation=34, ha="right", fontsize=7.4)
    ax.set_ylabel("Restricted Mean Time-to-Adapt (Steps, Lower = Faster)\n(Label: Steps & Reach Rate %)")
    ax.set_title("New-Regime Adaptation Speed & Reach Rate (P3_UnseenGeneral, rho=0.35)")
    ax.set_ylim(0, max(rmsts) * 1.24)
    ax.grid(axis="y", linestyle="--")

    fig.suptitle("IRPN-TTT Phase 3A Mechanistic Diagnostics: Learned LR Schedule, Probe Retention & Adaptation Speed", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    paths.append(_save_fig(fig, "phase3_fig2_mechanism_and_schedule.png", art_dir))
    return paths


def main() -> None:
    art_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    p35 = ROOT / "results" / "phase3" / "phase3_rho35_results.json"
    p20 = ROOT / "results" / "phase3" / "phase3_rho20_results.json"
    d35 = json.loads(p35.read_text(encoding="utf-8"))
    d20 = json.loads(p20.read_text(encoding="utf-8")) if p20.exists() else None
    for fg in plot_phase3_summary(d35, d20, art_dir):
        print(f"Saved -> {fg}")


if __name__ == "__main__":
    main()
