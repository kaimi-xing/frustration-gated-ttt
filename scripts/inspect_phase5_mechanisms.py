"""Inspect full Phase 5B Jena stats + verify Phase 5A budget-exhaustion & late-block mechanism."""
import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))
sys.path.insert(0, str(ROOT / "src"))

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION, KIND_B4_LEARNING_PROGRESS
from irpn_ttt.fast_rollout import ETA0, pack_episode
from irpn_ttt.phase5_controllers import KIND_A8_NOFRUST, KIND_B6_PONDERTTT, KIND_B6B_PONDERTTT_SMOOTH, run_episode_p5_nb
from irpn_ttt.phase5_tasks import generate_paired_noise_group

print("=== 1. PHASE 5B JENA FULL COMPARISON & STRESS20 DIAGNOSTICS ===")
d5b = json.loads((ROOT / "results" / "phase5" / "phase5b_jena_results.json").read_text(encoding="utf-8"))
for key in ("natural_rho20", "natural_rho35", "stress20_rho20"):
    ev = d5b["evaluations"][key]
    print(f"\n--- {key} (eval_nat={ev['eval_natural_hours']}, eval_cor={ev['eval_corrupt_hours']}) ---")
    for m, mm in ev["models"].items():
        pgc = f"{mm['p_g_corrupt']:.3f}" if mm["p_g_corrupt"] is not None else "  -  "
        print(
            f"  {m:34s} | MSE={mm['overall_clean_mse']:.4f} (blkSE={mm['block_mse_se']:.4f}, min={mm['block_mse_min']:.3f}, max={mm['block_mse_max']:.3f}) "
            f"| upd={mm['bwd_ratio_eval']*100:5.1f}% | pgNat={mm['p_g_natural']:.3f} pgCor={pgc}"
        )
    print(f"  [Comparisons for {key}]")
    for pk, cb in ev["comparisons_crossed_boot"].items():
        print(
            f"    {pk:54s} | diff(A-B)={cb['diff_A_minus_B']:+.4f} ({cb['rel_pct_gain_B_over_A']:+.2f}%) "
            f"95%CI=[{cb['ci95'][0]:+.4f},{cb['ci95'][1]:+.4f}] p_boot={cb['p_crossed_boot']:.4f} "
            f"| blkWin={cb['block_win_rate_B_over_A']} (Wilc p={cb['block_wilcoxon_p']:.4f})"
        )

# Also compute ZeroShot_T1_A8_NoFrust vs ZeroShot_T1_A8 on stress20_rho20 from saved block matrices!
bm = np.load(ROOT / "results" / "phase5" / "phase5b_jena_block_matrices.npz")
sys.path.insert(0, str(ROOT / "scripts"))
from run_phase5a import crossed_point_bootstrap
from scipy.stats import wilcoxon

print("\n--- Extra Stress20 Crossed Bootstrap Checks (from saved block matrices) ---")
for mA, mB, sh in [
    ("B1_FixedInterval", "ZeroShot_T1_A8", False),
    ("Jena_B6_PonderTTT_ValCal", "ZeroShot_T1_A8", False),
    ("Jena_A8_Retrain", "ZeroShot_T1_A8", False),
    ("ZeroShot_T1_A8_NoFrust", "ZeroShot_T1_A8", True),
    ("ZeroShot_T1_B4_LP", "ZeroShot_T1_A8", True),
    ("B0_AllStep", "ZeroShot_T1_A8", False),
]:
    a = bm[f"jena_stress20_rho20__{mA}"]
    b = bm[f"jena_stress20_rho20__{mB}"]
    cb = crossed_point_bootstrap(a, b, shared_seeds=sh, n_boot=10000, rng_seed=20261215)
    bd = a.mean(axis=0) - b.mean(axis=0)
    wp = float(wilcoxon(bd).pvalue)
    print(
        f"  {mA:28s} vs {mB:18s} | diff={cb['diff_A_minus_B']:+.4f} ({cb['rel_pct_gain_B_over_A']:+.2f}%) "
        f"CI=[{cb['ci95'][0]:+.4f},{cb['ci95'][1]:+.4f}] p={cb['p_crossed_boot']:.4f} "
        f"| blkWin={int(np.sum(bd>0))}/28 Wilc p={wp:.4f}"
    )

print("\n=== 2. PHASE 5A MECHANISTIC BUDGET-EXHAUSTION AUDIT (Track 2 rho=0.20, p=50% & 50_matched) ===")
t2_c20 = ROOT / "results" / "phase4" / "checkpoints_t2_rho20"
p5_c20 = ROOT / "results" / "phase5" / "checkpoints_5a_track2_rho20"

def _load8(d, n):
    return [np.asarray(json.loads((d / f"{n}_s{s}.json").read_text(encoding="utf-8"))["params"], dtype=np.float64) for s in range(8)]

p_models = [
    ("B6_PonderTTT_ValCal", KIND_B6_PONDERTTT, [np.asarray(json.loads((p5_c20 / "B6_PonderTTT_ValCal.json").read_text())["params"])]),
    ("B6b_PonderTTT_Smooth_ValCal", KIND_B6B_PONDERTTT_SMOOTH, [np.asarray(json.loads((p5_c20 / "B6b_PonderTTT_Smooth_ValCal.json").read_text())["params"])]),
    ("T2_B4_LP", KIND_B4_LEARNING_PROGRESS, _load8(t2_c20, "B4_LearningProgress")),
    ("T2_A8_NoFrust_Retrain", KIND_A8_NOFRUST, _load8(p5_c20, "A8_NoFrust_Retrain")),
    ("T2_A8_Retrain", KIND_A8_EXPLICIT_INTERACTION, _load8(t2_c20, "A8_ExplicitInteraction")),
]

eps50 = [pack_episode(generate_paired_noise_group(80000 + i, track="track2", split="p5a_test")[0.50], rhos=(0.20,)) for i in range(60)]
for cond, matched in [("p=50% (B_init=120)", False), ("p=50_matched (B_init=60)", True)]:
    print(f"\n--- {cond} ---")
    for mname, kid, plist in p_models:
        exh_fracs = []
        early_clean_pg = []
        late_clean_pg = []
        early_clean_mse_approx = []
        for p in plist:
            for ep in eps50:
                n_cl = int(np.sum(ep.is_noise == 0))
                b_ovr = max(1, int(np.rint(0.20 * n_cl))) if matched else 0
                b_tot = b_ovr if matched else max(1, int(np.rint(0.20 * ep.length)))
                res = run_episode_p5_nb(ep, kid, p, rho=0.20, eta_const=ETA0, b_init_override=b_ovr, compute_probes=False, record_traces=True)
                gt = res["g_trace"]
                csum = np.cumsum(gt)
                hit = np.where(csum >= b_tot)[0]
                exh_t = float(hit[0]) / float(ep.length) if len(hit) > 0 else 1.0
                exh_fracs.append(exh_t)
                # First 2 clean blocks vs last 2 clean blocks
                c_segs = [(int(ep.seg_starts[s]), int(ep.seg_ends[s])) for s in range(len(ep.seg_starts)) if ep.seg_is_noise[s] == 0]
                e_upd = sum(int(gt[a:b].sum()) for a, b in c_segs[:2])
                e_len = sum(b - a for a, b in c_segs[:2])
                l_upd = sum(int(gt[a:b].sum()) for a, b in c_segs[2:])
                l_len = sum(b - a for a, b in c_segs[2:])
                early_clean_pg.append(e_upd / max(1, e_len))
                late_clean_pg.append(l_upd / max(1, l_len))
        print(
            f"  {mname:28s} | mean_exhaust_t/L={np.mean(exh_fracs):.3f} (pct<0.75={np.mean(np.array(exh_fracs)<0.75)*100:5.1f}%) "
            f"| P(g|early_clean C0-C1)={np.mean(early_clean_pg):.3f} | P(g|late_clean C2-C3)={np.mean(late_clean_pg):.3f}"
        )
