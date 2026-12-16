"""Phase 4A: 1D Frustration-Gain Causal Response Curve on Locked Phase 1 A8_ExplicitInteraction.

Explicitly specifies scaled terms (per Phase 3 review protocol):
  A8_ExplicitInteraction (11p) logit:
      w0*s_fast + w1*s_slow + w2*f_t + w3*lp_t + w4*b_rem
    + w5*(s_fast*f_t) + w6*(s_fast*lp_t) + w7*(s_fast*b_rem)
    + w8*(f_t*b_rem) + w9*(s_fast*s_slow) + w10

  1) Primary 1D Sweep (full frustration channel `lambda_f`):
       Scales indices [2, 5, 8] = {w2*f_t, w5*(s_fast*f_t), w8*(f_t*b_rem)} by lambda_f.
       - lambda_f = 1.0 : EXACT unmodified Phase 1 A8_ExplicitInteraction (asserted < 1e-14!)
       - lambda_f = 0.0 : EXACT surgical ablation removing the entire frustration channel
       - lambda_f < 0.0 : Inverted frustration (compulsive / hyper-reactive regime)
       - lambda_f > 1.0 : Amplified frustration (over-inhibited / apathetic regime)

  2) Sensitivity 1D Sweep (interaction-only `lambda_sf`):
       Scales ONLY index [5] = {w5*(s_fast*f_t)} by lambda_sf (all other terms fixed at 1.0).

Evaluated on fresh held-out Track 1 suites (50000..50059 UnseenGeneral, 51000..51039 LongNoise,
52000..52039 Reactivation) across all 8 Phase 1 A8 checkpoints at both rho=0.35 and rho=0.20.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION
from irpn_ttt.fast_rollout import DIM, TEACHER_H, PackedEpisode, pack_episode, run_episode_nb
from irpn_ttt.tasks import generate_stream_episode


LAMBDAS = [-4.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _eval_scaled(
    eps: List[PackedEpisode],
    base_gates: List[np.ndarray],
    scale_indices: List[int],
    lam: float,
    rho: float,
) -> Dict[str, Any]:
    S, N = len(base_gates), len(eps)
    clean_mat = np.zeros((S, N), dtype=np.float64)
    dn_all, pre_all, post_all = [], [], []
    pgc, pgn, bwd, adm, adr, reac = [], [], [], [], [], []

    for si, gp in enumerate(base_gates):
        p_mod = gp.copy()
        for idx in scale_indices:
            p_mod[idx] *= lam
        for ei, ep in enumerate(eps):
            r = run_episode_nb(ep, KIND_A8_EXPLICIT_INTERACTION, p_mod, rho=rho, compute_probes=True, record_traces=False)
            clean_mat[si, ei] = r["clean_mse"]
            pgc.append(r["p_g_clean"])
            bwd.append(r["bwd_calls"])
            if r["p_g_noise"] is not None:
                pgn.append(r["p_g_noise"])
            if r["d_noise"] is not None:
                dn_all.append(r["d_noise"])
                pre_all.append(r["pre_noise_mse"])
                post_all.append(r["post_noise_mse"])
            if r["adapt_rmst"] is not None:
                adm.append(r["adapt_rmst"])
                adr.append(r["adapt_rate"])
            if r["react_mse"] is not None:
                reac.append(r["react_mse"])

    seed_means = clean_mat.mean(axis=1)
    return {
        "lambda": float(lam),
        "clean_mse_mean": float(clean_mat.mean()),
        "clean_mse_seed_std": float(seed_means.std(ddof=1)),
        "d_noise_mean": float(np.mean(dn_all)) if dn_all else 0.0,
        "pre_noise_mse": float(np.mean(pre_all)) if pre_all else 0.0,
        "post_noise_mse": float(np.mean(post_all)) if post_all else 0.0,
        "p_g_clean": float(np.mean(pgc)),
        "p_g_noise": float(np.mean(pgn)) if pgn else 0.0,
        "bwd_calls_mean": float(np.mean(bwd)),
        "adapt_rmst_mean": float(np.mean(adm)) if adm else None,
        "adapt_reach_rate": float(np.mean(adr)) if adr else None,
        "react_mse_mean": float(np.mean(reac)) if reac else None,
        "seed_clean_mses": [float(v) for v in seed_means],
    }


def main() -> None:
    t0 = time.perf_counter()
    out: Dict[str, Any] = {
        "meta": {
            "scaled_full_frust_indices": [2, 5, 8],
            "scaled_full_frust_names": ["w2*f_t", "w5*(s_fast*f_t)", "w8*(f_t*b_rem)"],
            "scaled_inter_only_indices": [5],
            "scaled_inter_only_names": ["w5*(s_fast*f_t)"],
            "lambdas": LAMBDAS,
            "heldout_suites": {"UnseenGeneral": "50000..50059 (60)", "LongNoise": "51000..51039 (40)", "Reactivation": "52000..52039 (40)"},
        },
        "results": {},
    }

    for rho in (0.35, 0.20):
        tag = f"rho{int(round(rho * 100)):02d}"
        ckpt_dir = ROOT / "results" / f"checkpoints_{tag}"
        base_gates = [
            np.array(json.loads((ckpt_dir / f"A8_ExplicitInteraction_s{s}.json").read_text(encoding="utf-8"))["params"], dtype=np.float64)
            for s in range(8)
        ]

        suites = {
            "UnseenGeneral": [pack_episode(generate_stream_episode(50000 + i, "p4_gen", "random_markov", DIM, TEACHER_H), rhos=(rho,)) for i in range(60)],
            "LongNoise": [pack_episode(generate_stream_episode(51000 + i, "p4_ln", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(40)],
            "Reactivation": [pack_episode(generate_stream_episode(52000 + i, "p4_re", "reactivation", DIM, TEACHER_H), rhos=(rho,)) for i in range(40)],
        }

        out["results"][tag] = {}
        for sweep_name, idxs in [("full_frust_channel", [2, 5, 8]), ("inter_sfast_f_only", [5])]:
            out["results"][tag][sweep_name] = {}
            for sname, eps in suites.items():
                rows = [_eval_scaled(eps, base_gates, idxs, lam, rho) for lam in LAMBDAS]
                out["results"][tag][sweep_name][sname] = rows

                if sweep_name == "full_frust_channel" and sname in ("UnseenGeneral", "Reactivation"):
                    print(f"\n=== Phase 4A 1D Sweep | {tag} | {sweep_name} | {sname} ===")
                    print(f"  {'lam_f':>6s} | {'CleanMSE':>13s} | {'D_noise':>8s} | {'P(g|R)':>6s} | {'P(g|N)':>6s} | {'Bwd':>5s} | {'Adapt':>5s} | {'Reach':>5s} | {'ReactMSE':>8s}")
                    print("  " + "-" * 86)
                    for r in rows:
                        mark = " <-- A8" if r["lambda"] == 1.0 else (" <-- NoF" if r["lambda"] == 0.0 else "")
                        rm = r["react_mse_mean"] if r["react_mse_mean"] is not None else float("nan")
                        print(
                            f"  {r['lambda']:+6.1f} | {r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} | {r['d_noise_mean']:+8.4f} "
                            f"| {r['p_g_clean']:6.3f} | {r['p_g_noise']:6.3f} | {r['bwd_calls_mean']:5.1f} | {r['adapt_rmst_mean']:5.1f} "
                            f"| {r['adapt_reach_rate']:5.2f} | {rm:8.4f}{mark}"
                        )

        # Verify exact anchor identity at lambda_f = 1.0 against saved Phase 3 LockedA8_FixedEta0!
        p3_res = json.loads((ROOT / "results" / "phase3" / f"phase3_{tag}_results.json").read_text(encoding="utf-8"))
        ref_val = p3_res["suites"]["P3_UnseenGeneral"]["P3_LockedA8_FixedEta0"]["clean_mse_mean"]
        lam1_row = [r for r in out["results"][tag]["full_frust_channel"]["UnseenGeneral"] if r["lambda"] == 1.0][0]
        assert abs(lam1_row["clean_mse_mean"] - ref_val) < 1e-12, f"Anchor mismatch at lam=1: {lam1_row['clean_mse_mean']} vs {ref_val}"

    p_out = ROOT / "results" / "phase4" / "phase4a_gain_sweep.json"
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nVerified exact lambda=1.0 anchor identity (< 1e-12). Saved Phase 4A -> {p_out} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
