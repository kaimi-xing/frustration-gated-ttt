"""Phase 3A Dev Pilot (ZERO test-set contact!): Uniform Low-LR Pareto Curve & Oracle_Eta Headroom.

Runs ONLY on Dev streams (25000..25039 random_markov; 26000..26029 long_noise) using locked Phase 1 A8 gates.
Purpose (per 005 Section 2):
  1. Establish exact empirical Uniform Low-LR tradeoff (CleanMSE, pre_noise_probe, post_noise_probe,
     D_noise, adapt_rmst, adapt_rate, react_mse) across eta in {0.065, 0.045, 0.030, 0.020, 0.012, 0.006}.
  2. Measure non-causal Oracle_Eta headroom on locked A8 gates (eta=0.065 on clean, eta=0.004 on noise)
     to confirm how much D_noise reduction & CleanMSE gain is physically achievable by LR-only modulation!
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION, KIND_REF_PHASE_AWARE
from irpn_ttt.fast_rollout import DIM, ETA0, TEACHER_H, PackedEpisode, pack_episode
from irpn_ttt.phase3_rollout import ETA_KIND_FIXED, ETA_KIND_ORACLE_PHASE, run_episode_p3_nb
from irpn_ttt.tasks import generate_stream_episode


def eval_config(
    eps: List[PackedEpisode],
    gate_list: List[np.ndarray],
    gate_kind: int,
    eta_kind: int,
    eta_min: float,
    eta_max: float,
    rho: float,
) -> dict:
    cm, pre, post, dn, adm, adr, reac, bwd = [], [], [], [], [], [], [], []
    for gp in gate_list:
        for ep in eps:
            r = run_episode_p3_nb(ep, gate_kind, gp, eta_kind, np.zeros(1), eta_min, eta_max, rho, True, False)
            cm.append(r["clean_mse"])
            bwd.append(r["bwd_calls"])
            if r["d_noise"] is not None:
                dn.append(r["d_noise"])
                pre.append(r["pre_noise_mse"])
                post.append(r["post_noise_mse"])
            if r["adapt_rmst"] is not None:
                adm.append(r["adapt_rmst"])
                adr.append(r["adapt_rate"])
            if r["react_mse"] is not None:
                reac.append(r["react_mse"])
    return {
        "clean_mse": float(np.mean(cm)),
        "pre_noise": float(np.mean(pre)) if pre else 0.0,
        "post_noise": float(np.mean(post)) if post else 0.0,
        "d_noise": float(np.mean(dn)) if dn else 0.0,
        "adapt_rmst": float(np.mean(adm)) if adm else 0.0,
        "adapt_rate": float(np.mean(adr)) if adr else 0.0,
        "react_mse": float(np.mean(reac)) if reac else 0.0,
        "bwd": float(np.mean(bwd)),
    }


def main() -> None:
    out_all = {}
    for rho in (0.35, 0.20):
        tag = f"rho{int(round(rho*100)):02d}"
        ckpt_dir = ROOT / "results" / f"checkpoints_{tag}"
        a8_gates = [
            np.array(json.loads((ckpt_dir / f"A8_ExplicitInteraction_s{s}.json").read_text(encoding="utf-8"))["params"], dtype=np.float64)
            for s in range(8)
        ]

        dev_gen = [pack_episode(generate_stream_episode(25000 + i, "p3_dev_gen", "random_markov", DIM, TEACHER_H), rhos=(rho,)) for i in range(40)]
        dev_ln = [pack_episode(generate_stream_episode(26000 + i, "p3_dev_ln", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(30)]

        out_all[tag] = {}
        for sname, eps in [("Dev_General_40", dev_gen), ("Dev_LongNoise_30", dev_ln)]:
            print(f"\n=== PHASE 3A DEV PILOT | {tag} | {sname} (8 Locked Phase-1 A8 Gates) ===")
            print(f"{'Setting':28s} | {'CleanMSE':>8s} | {'Pre_P0':>7s} | {'Post_P0':>7s} | {'D_noise':>8s} | {'Adapt':>6s} | {'Reach':>6s} | {'ReactMSE':>8s} | {'Bwd':>5s}")
            print("-" * 106)
            rows = {}
            for eta_c in (0.065, 0.045, 0.030, 0.020, 0.012, 0.006):
                lbl = f"A8_FixedEta_{eta_c:.3f}"
                r = eval_config(eps, a8_gates, KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_FIXED, eta_c, eta_c, rho)
                rows[lbl] = r
                print(f"{lbl:28s} | {r['clean_mse']:8.4f} | {r['pre_noise']:7.4f} | {r['post_noise']:7.4f} | {r['d_noise']:+8.4f} | {r['adapt_rmst']:6.1f} | {r['adapt_rate']:6.2f} | {r['react_mse']:8.4f} | {r['bwd']:5.1f}")
            for e_hi in (0.065, 0.100):
                lbl = f"OracleEta_OnA8 (0.004/{e_hi:.3f})"
                r = eval_config(eps, a8_gates, KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_ORACLE_PHASE, 0.004, e_hi, rho)
                rows[lbl] = r
                print(f"{lbl:28s} | {r['clean_mse']:8.4f} | {r['pre_noise']:7.4f} | {r['post_noise']:7.4f} | {r['d_noise']:+8.4f} | {r['adapt_rmst']:6.1f} | {r['adapt_rate']:6.2f} | {r['react_mse']:8.4f} | {r['bwd']:5.1f}")
            r_ref = eval_config(eps, [np.zeros(1)], KIND_REF_PHASE_AWARE, ETA_KIND_FIXED, ETA0, ETA0, rho)
            rows["Ref_PhaseAware_Eta0"] = r_ref
            print(f"{'Ref_PhaseAware_Eta0':28s} | {r_ref['clean_mse']:8.4f} | {r_ref['pre_noise']:7.4f} | {r_ref['post_noise']:7.4f} | {r_ref['d_noise']:+8.4f} | {r_ref['adapt_rmst']:6.1f} | {r_ref['adapt_rate']:6.2f} | {r_ref['react_mse']:8.4f} | {r_ref['bwd']:5.1f}")
            out_all[tag][sname] = rows

    p_out = ROOT / "results" / "phase3" / "phase3_dev_pilot.json"
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nSaved Dev Pilot -> {p_out}")


if __name__ == "__main__":
    main()
