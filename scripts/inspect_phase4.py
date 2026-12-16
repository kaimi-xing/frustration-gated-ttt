"""Inspect Phase 4A sensitivity & Phase 4B Track 2 stress splits, denominators, and learned A8 weights."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 1) Check Phase 4A inter-only sensitivity highlights
d4a = json.loads((ROOT / "results" / "phase4" / "phase4a_gain_sweep.json").read_text(encoding="utf-8"))
print("=== PHASE 4A: INTER-ONLY [w5: s_fast*f] SENSITIVITY (UnseenGeneral) ===")
for tag in ("rho35", "rho20"):
    rows = d4a["results"][tag]["inter_sfast_f_only"]["UnseenGeneral"]
    pts = {r["lambda"]: r for r in rows}
    print(f"  {tag}: lam=-2:{pts[-2.0]['clean_mse_mean']:.4f} | lam=0:{pts[0.0]['clean_mse_mean']:.4f} | lam=1:{pts[1.0]['clean_mse_mean']:.4f} | lam=2:{pts[2.0]['clean_mse_mean']:.4f} | lam=4:{pts[4.0]['clean_mse_mean']:.4f}")

# 2) Track 2 Stress Suites & Valid Denominators + Learned A8 Weights on Track 2
names = ["s_fast", "s_slow", "frust", "lp", "b_rem", "s_fast*f", "s_fast*lp", "s_fast*b", "f*b", "s_fast*s_slow", "bias"]
for tag in ("rho35", "rho20"):
    d = json.loads((ROOT / "results" / "phase4" / f"phase4b_track2_{tag}_results.json").read_text(encoding="utf-8"))
    su_g = d["suites"]["T2_UnseenGeneral"]["T2_Retrain_A8"]
    print(f"\n=== TRACK 2 ({tag}) DENOMINATORS: General N={su_g['n_streams']}, N_dn={su_g['n_dnoise_streams']} ===")
    for sn in ("T2_LongNoise", "T2_Reactivation"):
        su = d["suites"][sn]
        print(f"  [{sn}] N={su['T2_Retrain_A8']['n_streams']}, N_dn={su['T2_Retrain_A8']['n_dnoise_streams']}")
        for m in ["Ref_PhaseAware", "ZeroShot_T1_A8", "T2_Retrain_A8", "ZeroShot_T1_A5_NoBudget", "T2_Retrain_A5_NoBudget", "T2_Retrain_A7_GAM", "T2_Retrain_A2_NoFrust", "T2_Retrain_B4_LP", "B1_FixedInterval", "T2_Retrain_B3_Surp"]:
            r = su[m]
            print(f"    {m:26s} | MSE={r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} | BitAcc={r['bit_acc_mean']*100:5.2f}% | D_n={r['d_noise_mean']:+.3f} | Bwd={r['bwd_calls_mean']:5.1f}")

    W = []
    for s in range(8):
        w = np.array(json.loads((ROOT / "results" / "phase4" / f"checkpoints_t2_{tag}" / f"A8_ExplicitInteraction_s{s}.json").read_text(encoding="utf-8"))["params"])
        W.append(w / (np.linalg.norm(w) + 1e-12))
    W = np.array(W)
    print(f"  [T2_Retrain_A8 unit weights ({tag})]:")
    for i, nm in enumerate(names):
        print(f"    {nm:14s}: {W[:,i].mean():+.3f}±{W[:,i].std():.3f} ({int(np.sum(W[:,i]>0))}+/{int(np.sum(W[:,i]<0))}-)")
