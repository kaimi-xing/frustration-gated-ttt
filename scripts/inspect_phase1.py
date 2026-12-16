"""Deep forensic analysis of Phase 1 results JSON (per-seed, stress suites, A8 weights, VoL, extra paired tests)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from run_phase1 import paired_comparison_stats, apply_holm_bonferroni
from irpn_ttt.controllers import CONTROLLER_SPECS
from irpn_ttt.fast_rollout import DIM, TEACHER_H, pack_episode, run_episode_nb
from irpn_ttt.tasks import generate_stream_episode


def inspect(tag: str = "rho35") -> None:
    p = ROOT / "results" / f"phase1_{tag}_results.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    gen = d["ood_suites"]["OOD_General"]
    raw_mats = {k: np.array(v, dtype=np.float64) for k, v in d["raw_ood_general_mats"].items()}

    print(f"================ FORENSIC INSPECTION: {tag} ================")
    print("\n1) PER-SEED CLEAN MSEs ON OOD-GENERAL (N=60 streams):")
    order = ["A5_NoBudget", "A8_ExplicitInteraction", "M_IRPN", "A7_AdditiveNonlinear",
             "B4_LearningProgress", "B5_HistoryVariance", "A2_NoFrustration", "A3_Linear",
             "A1_SurpriseFamily", "A4_BudgetTimeOnly", "B3_SurpriseThresh", "A6_RemainingBudgetOnly"]
    for m in order:
        vals = gen[m]["seed_clean_mses"]
        s_str = " ".join(f"{v:.3f}" for v in vals)
        print(f"  {m:24s} | mean={np.mean(vals):.4f} med={np.median(vals):.4f} sd={np.std(vals, ddof=1):.4f} | [{s_str}]")

    print("\n2) EXTRA PAIRED COMPARISONS FOR TOP-2 (A5_NoBudget & A8_ExplicitInteraction):")
    extras = {
        "A5_NoBudget vs A7_AdditiveGAM": ("A5_NoBudget", "A7_AdditiveNonlinear"),
        "A5_NoBudget vs A2_NoFrustration": ("A5_NoBudget", "A2_NoFrustration"),
        "A5_NoBudget vs B5_HistoryVariance": ("A5_NoBudget", "B5_HistoryVariance"),
        "A5_NoBudget vs B4_LearningProgress": ("A5_NoBudget", "B4_LearningProgress"),
        "A8_ExplInt  vs A7_AdditiveGAM": ("A8_ExplicitInteraction", "A7_AdditiveNonlinear"),
        "A8_ExplInt  vs A2_NoFrustration": ("A8_ExplicitInteraction", "A2_NoFrustration"),
        "A8_ExplInt  vs B5_HistoryVariance": ("A8_ExplicitInteraction", "B5_HistoryVariance"),
        "A8_ExplInt  vs B4_LearningProgress": ("A8_ExplicitInteraction", "B4_LearningProgress"),
        "A8_ExplInt  vs A3_Linear": ("A8_ExplicitInteraction", "A3_Linear"),
        "A8_ExplInt  vs A5_NoBudget": ("A8_ExplicitInteraction", "A5_NoBudget"),
        "A7_GAM      vs A2_NoFrustration": ("A7_AdditiveNonlinear", "A2_NoFrustration"),
    }
    ex_res = {lbl: paired_comparison_stats(raw_mats[a], raw_mats[b], seed=400 + i) for i, (lbl, (a, b)) in enumerate(extras.items())}
    apply_holm_bonferroni(ex_res, "p_stream_wilcoxon")
    for lbl, st in ex_res.items():
        print(
            f"  {lbl:36s}: gain={st['rel_gain_pct']:+6.2f}% | str_CI=[{st['ci95_stream_pct'][0]:+.2f},{st['ci95_stream_pct'][1]:+.2f}] "
            f"| p_holm={st['p_stream_wilcoxon_holm']:.2e} | seeds={st['seed_wins']} (p_seed={st['p_seed_wilcoxon']:.4f}) | cross_CI=[{st['ci95_crossed_pct'][0]:+.1f},{st['ci95_crossed_pct'][1]:+.1f}] cross_p={st['p_crossed_boot']:.4f}"
        )

    for sname in ("OOD_Reactivation", "OOD_LongNoise"):
        print(f"\n3) STRESS SUITE: {sname} (N=40):")
        su = d["ood_suites"][sname]
        for m in sorted(su.keys(), key=lambda k: su[k]["clean_mse_mean"]):
            r = su[m]
            rm = r["react_mse_mean"] if r["react_mse_mean"] is not None else float("nan")
            print(
                f"  {m:24s} | CleanMSE={r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} "
                f"| D_noise={r['d_noise_mean']:+.4f} (pre={r['pre_noise_probe_mse']:.3f}->post={r['post_noise_probe_mse']:.3f}) "
                f"| P(g|R)={r['p_g_clean']:.3f} P(g|N)={r['p_g_noise']:.3f} | Bwd={r['bwd_calls_mean']:5.1f} | ReactMSE={rm:.4f}"
            )

    print("\n4) STRESS SUITE STATISTICAL TESTS:")
    for k, st in d["stress_comparisons"].items():
        print(
            f"  {k:36s}: gain={st['rel_gain_pct']:+6.2f}% | str_CI=[{st['ci95_stream_pct'][0]:+.2f},{st['ci95_stream_pct'][1]:+.2f}] "
            f"| p_str={st['p_stream_wilcoxon']:.2e} | seeds={st['seed_wins']} (p_seed={st['p_seed_wilcoxon']:.4f}) | cross_p={st['p_crossed_boot']:.4f}"
        )

    print("\n5) LEARNED UNIT-NORM WEIGHTS OF A8_ExplicitInteraction (11p, 8 seeds):")
    names = ["s_fast", "s_slow", "frust", "lp", "b_rem", "s_fast*f", "s_fast*lp", "s_fast*b", "f*b", "s_fast*s_slow", "bias"]
    W = []
    ckpt_dir = ROOT / "results" / f"checkpoints_{tag}"
    for s in range(8):
        ck = json.loads((ckpt_dir / f"A8_ExplicitInteraction_s{s}.json").read_text(encoding="utf-8"))
        w = np.array(ck["params"], dtype=np.float64)
        w = w / (np.linalg.norm(w) + 1e-12)
        W.append(w)
    W = np.array(W)
    for i, nm in enumerate(names):
        print(f"  {nm:14s}: mean={W[:,i].mean():+.3f} ± {W[:,i].std():.3f} | signs: {int(np.sum(W[:,i]>0))}+ / {int(np.sum(W[:,i]<0))}-")

    print("\n6) COMMON-REFERENCE-TRAJECTORY VoL AUDIT:")
    va = d["common_vol_audit"]
    print(f"  n_valid_clean={va['n_valid_clean_vol']} (pos_rate={va['pos_rate_clean_vol']:.3f}) | pos_rate_raw={va['pos_rate_raw_vol']:.3f}")
    for m, r in sorted(va["models"].items(), key=lambda kv: -kv[1]["clean_vol_auroc_mean"]):
        print(
            f"  {m:24s} | CleanVoL_AUC={r['clean_vol_auroc_mean']:.3f}±{r['clean_vol_auroc_std']:.3f} "
            f"| PR_AUC={r['clean_vol_auprc_mean']:.3f} | RawVoL_AUC={r['raw_vol_auroc_mean']:.3f} | CleanVsNoise_AUC={r['clean_vs_noise_auroc_mean']:.3f}"
        )

    # 7) Temporal Anatomy on OOD-LongNoise (R0_early, R0_late, N_0..30, N_30..80, N_80+, R_recur, R1_early)
    rho = d["meta"]["rho"]
    print(f"\n7) TEMPORAL UPDATE ANATOMY ON OOD-LONGNOISE (N=40, rho={rho:.2f}):")
    eps = [pack_episode(generate_stream_episode(32000 + i, "ln", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(40)]
    models = [
        "Ref_PhaseAware", "B1_FixedInterval", "B3_SurpriseThresh", "A1_SurpriseFamily",
        "B4_LearningProgress", "A2_NoFrustration", "A7_AdditiveNonlinear",
        "M_IRPN", "A8_ExplicitInteraction", "A5_NoBudget",
    ]
    print(f"  {'Model':24s} | {'R0_e45':>7s} | {'R0_l60+':>7s} | {'N_0..30':>7s} | {'N_30..80':>8s} | {'N_80+':>7s} | {'R_rec':>7s} | {'R1_e45':>7s} | {'Brem@R1':>7s}")
    print("  " + "-" * 100)
    for m in models:
        spec = CONTROLLER_SPECS[m]
        p_list = [np.array(json.loads((ckpt_dir / f"{m}_s{s}.json").read_text(encoding="utf-8"))["params"]) for s in range(8)] if spec.trainable else [np.zeros(1)]
        r0e, r0l, n1, n2, n3, rrec, r1e, b_at_r1 = [], [], [], [], [], [], [], []
        for pv in p_list:
            for ep in eps:
                out = run_episode_nb(ep, spec.kind_id, pv, rho=rho, compute_probes=False, record_traces=True)
                g = out["g_trace"]
                s0, sn, srec, s1 = [(int(ep.seg_starts[k]), int(ep.seg_ends[k])) for k in range(4)]
                r0e.append(float(g[s0[0] : s0[0] + 45].mean()))
                r0l.append(float(g[s0[0] + 60 : s0[1]].mean()))
                n1.append(float(g[sn[0] : sn[0] + 30].mean()))
                n2.append(float(g[sn[0] + 30 : sn[0] + 80].mean()))
                n3.append(float(g[sn[0] + 80 : sn[1]].mean()))
                rrec.append(float(g[srec[0] : srec[1]].mean()))
                r1e.append(float(g[s1[0] : s1[0] + 45].mean()))
                B_init = int(np.rint(rho * ep.length))
                b_at_r1.append(float(max(0, B_init - int(g[: s1[0]].sum()))))
        print(
            f"  {m:24s} | {np.mean(r0e):7.3f} | {np.mean(r0l):7.3f} | {np.mean(n1):7.3f} | {np.mean(n2):8.3f} "
            f"| {np.mean(n3):7.3f} | {np.mean(rrec):7.3f} | {np.mean(r1e):7.3f} | {np.mean(b_at_r1):7.1f}"
        )


if __name__ == "__main__":
    inspect(sys.argv[1] if len(sys.argv) > 1 else "rho35")
