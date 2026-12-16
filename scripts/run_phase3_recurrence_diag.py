"""Exploratory Diagnostic 3B: Separating Incentive Failure vs. Exploration-Destruction Barrier.

NOT part of primary locked Phase 3A (strictly separated in results/phase3/diag_longnoise_incentive.json).
Question:
  In locked Phase 3A (trained on random_markov), adaptive eta_t pinned to eta_max because even
  OracleEta_OnLockedA8 had slightly worse CleanMSE on random_markov (0.479 vs 0.463).
  What if we train LockedA8 + Bilinear eta_t AND Joint (A8_gate + A8_eta) directly on 100%-recurrence
  long_noise streams (where OracleEta_OnLockedA8 beats FixedEta0 by -14.1% on CleanMSE: 0.371 vs 0.431)?
  Still 100% pure online CleanMSE fitness (ZERO probe visibility!).
  - If adaptive eta_t STILL cannot reduce D_noise cleanly while preserving Pre_P0 and CleanMSE,
    that confirms a fundamental causal Exploration-Destruction Barrier in single-matrix TTT.
  - If it DOES drop D_noise and beat FixedEta0 on CleanMSE, then Phase 3A's null result was
    driven by the low recurrence incentive of random_markov.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))

import cma
import numpy as np

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION
from irpn_ttt.fast_rollout import DIM, ETA0, TEACHER_H, pack_episode
from irpn_ttt.phase3_rollout import (
    ETA_KIND_BILINEAR,
    ETA_KIND_FIXED,
    ETA_KIND_ORACLE_PHASE,
    run_batch_p3_clean_mse_nb,
    run_episode_p3_nb,
)
from irpn_ttt.tasks import generate_stream_episode


def _load_a8(rho: float, seed_idx: int) -> np.ndarray:
    tag = f"rho{int(round(rho*100)):02d}"
    p = ROOT / "results" / f"checkpoints_{tag}" / f"A8_ExplicitInteraction_s{seed_idx}.json"
    return np.array(json.loads(p.read_text(encoding="utf-8"))["params"], dtype=np.float64)


def _train_diag(args: Tuple[str, int, float]) -> Dict[str, Any]:
    mode, seed_idx, rho = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    # Fresh long_noise train (43000+) & val (46000+) -- ZERO overlap with P3_LongNoise test (51000..51039)!
    tr = [pack_episode(generate_stream_episode(43000 + seed_idx * 100 + i, "d_tr", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(20)]
    va = [pack_episode(generate_stream_episode(46000 + i, "d_va", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(20)]
    base_g = _load_a8(rho, seed_idx)
    rng = np.random.default_rng(91000 + seed_idx * 37 + (0 if mode == "locked_eta" else 500))

    dim = 11 if mode == "locked_eta" else 22
    best_va = float("inf")
    best_x = np.zeros(dim, dtype=np.float64)

    for r_idx in range(2):
        x0 = rng.normal(0.0, 0.12, size=dim)
        if mode == "joint" and r_idx == 0:
            x0[:11] = base_g + rng.normal(0.0, 0.08, size=11)
        es = cma.CMAEvolutionStrategy(x0, 0.50, {"popsize": 24, "seed": 92000 + seed_idx * 19 + r_idx * 7 + (0 if mode == "locked_eta" else 300), "verbose": -9})
        for gen in range(1, 76):
            xs = es.ask()
            fits = []
            for x in xs:
                gp = base_g if mode == "locked_eta" else x[:11]
                epv = x if mode == "locked_eta" else x[11:]
                fits.append(run_batch_p3_clean_mse_nb(tr, KIND_A8_EXPLICIT_INTERACTION, gp, ETA_KIND_BILINEAR, epv, 0.004, ETA0, rho) + 1e-4 * float(np.mean(x * x)))
            es.tell(xs, fits)
            if gen % 15 == 0 or gen == 75:
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    gp = base_g if mode == "locked_eta" else cand[:11]
                    epv = cand if mode == "locked_eta" else cand[11:]
                    vm = run_batch_p3_clean_mse_nb(va, KIND_A8_EXPLICIT_INTERACTION, gp, ETA_KIND_BILINEAR, epv, 0.004, ETA0, rho)
                    if vm < best_va:
                        best_va = float(vm)
                        best_x = np.asarray(cand, dtype=np.float64).copy()

    gp_b = base_g if mode == "locked_eta" else best_x[:11]
    ep_b = best_x if mode == "locked_eta" else best_x[11:]
    return {"mode": mode, "seed_idx": seed_idx, "best_val": best_va, "gate_params": gp_b.tolist(), "eta_params": ep_b.tolist()}


def main() -> None:
    rho = 0.35
    t0 = time.perf_counter()
    print("=== Exploratory Diagnostic 3B: High-Recurrence Incentive Test (Train on LongNoise, Eval on P3_LongNoise 51000+ & P3_UnseenGeneral 50000+) ===", flush=True)
    jobs = [(m, s, rho) for m in ("locked_eta", "joint") for s in range(8)]
    res = {"locked_eta": [], "joint": []}
    with cf.ProcessPoolExecutor(max_workers=8) as ex:
        for r in ex.map(_train_diag, jobs):
            res[r["mode"]].append(r)

    test_ln = [pack_episode(generate_stream_episode(51000 + i, "p3_ln", "long_noise", DIM, TEACHER_H), rhos=(rho,)) for i in range(40)]
    test_gn = [pack_episode(generate_stream_episode(50000 + i, "p3_gn", "random_markov", DIM, TEACHER_H), rhos=(rho,)) for i in range(60)]
    a8_list = [_load_a8(rho, s) for s in range(8)]

    out = {"meta": {"rho": rho, "wall_sec": 0.0}, "suites": {}}
    for sname, eps in [("P3_LongNoise_40", test_ln), ("P3_UnseenGeneral_60", test_gn)]:
        print(f"\n--- {sname} ---")
        print(f"{'Model':30s} | {'CleanMSE':>8s} | {'PreP0':>6s} | {'PostP0':>6s} | {'D_noise':>8s} | {'Eta_R':>6s} | {'Eta_N':>6s} | {'P(g|R)':>6s} | {'P(g|N)':>6s} | {'Adapt':>5s}")
        print("-" * 110)
        s_out = {}
        configs = [
            ("LockedA8_FixedEta0", [(g, np.zeros(1)) for g in a8_list], ETA_KIND_FIXED, ETA0, ETA0),
            ("OracleEta_OnLockedA8", [(g, np.zeros(1)) for g in a8_list], ETA_KIND_ORACLE_PHASE, 0.004, ETA0),
            ("Diag3B_LongNoiseTr_LockEta", [(np.array(r["gate_params"]), np.array(r["eta_params"])) for r in sorted(res["locked_eta"], key=lambda x: x["seed_idx"])], ETA_KIND_BILINEAR, 0.004, ETA0),
            ("Diag3B_LongNoiseTr_Joint", [(np.array(r["gate_params"]), np.array(r["eta_params"])) for r in sorted(res["joint"], key=lambda x: x["seed_idx"])], ETA_KIND_BILINEAR, 0.004, ETA0),
        ]
        for lbl, plist, ek, emin, emax in configs:
            cm, pre, post, dn, er, en, pgr, pgn, ad = [], [], [], [], [], [], [], [], []
            for gp, epv in plist:
                for ep in eps:
                    o = run_episode_p3_nb(ep, KIND_A8_EXPLICIT_INTERACTION, gp, ek, epv, emin, emax, rho, True, False)
                    cm.append(o["clean_mse"])
                    pgr.append(o["p_g_clean"])
                    if o["p_g_noise"] is not None: pgn.append(o["p_g_noise"])
                    if o["d_noise"] is not None:
                        dn.append(o["d_noise"]); pre.append(o["pre_noise_mse"]); post.append(o["post_noise_mse"])
                    if o["eta_clean_mean"] is not None: er.append(o["eta_clean_mean"])
                    if o["eta_noise_mean"] is not None: en.append(o["eta_noise_mean"])
                    if o["adapt_rmst"] is not None: ad.append(o["adapt_rmst"])
            row = {
                "clean_mse": float(np.mean(cm)), "pre_p0": float(np.mean(pre)), "post_p0": float(np.mean(post)),
                "d_noise": float(np.mean(dn)), "eta_clean": float(np.mean(er)), "eta_noise": float(np.mean(en)),
                "p_g_clean": float(np.mean(pgr)), "p_g_noise": float(np.mean(pgn)), "adapt_rmst": float(np.mean(ad)),
            }
            s_out[lbl] = row
            print(f"{lbl:30s} | {row['clean_mse']:8.4f} | {row['pre_p0']:6.3f} | {row['post_p0']:6.3f} | {row['d_noise']:+8.4f} | {row['eta_clean']:6.4f} | {row['eta_noise']:6.4f} | {row['p_g_clean']:6.3f} | {row['p_g_noise']:6.3f} | {row['adapt_rmst']:5.1f}")
        out["suites"][sname] = s_out

    out["meta"]["wall_sec"] = time.perf_counter() - t0
    p_out = ROOT / "results" / "phase3" / "diag_longnoise_incentive.json"
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Diagnostic 3B -> {p_out} ({out['meta']['wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
