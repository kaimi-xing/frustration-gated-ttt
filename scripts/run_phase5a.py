"""Phase 5A: Controlled Paired Block-Noise Ratio Sweep, PonderTTT & Equal-Budget Retrained Frustration Ablation.

Locked Protocol: PROTOCOL_PHASE5_LOCKED.md (IRPN-P5-20261215-01)
  - Trains ONLY the newly required Phase 5A controllers (NEVER alters Phase 1/4 checkpoints!):
      * A8_NoFrust_Retrain (8p): exact structural ablation of A8 removing [frust, s_fast*f, f*b],
        retrained from scratch with IDENTICAL training streams, val streams, and CMA-ES budget!
      * B6_PonderTTT (3p) & B6b_PonderTTT_Smooth (3p): dynamic loss threshold adapted from
        PonderTTT (arXiv:2601.00894), BOTH Val-only calibrated (ValCal, 1 profile) AND
        equal-budget 8-seed Train/Val calibrated (_8s).
  - Evaluates ALL models (ZERO per-noise-level tuning!) across p_noise in {0%, 10%, 25%, 50%, 75%}
    at rho in {0.20, 0.35} on fresh held-out paired stream groups:
      * Primary     : Track 2 Discrete Whole-Codebook Recall (N=60 groups, seeds 80000..80059)
      * Replication : Track 1 Continuous Homologous Regression (N=60 groups, seeds 85000..85059)
      * Sensitivity : Clean-step-matched budget control at p_noise=50%, rho=0.20 (B_init = round(0.20*N_clean))
  - Computes pre-registered direct Difference-in-Differences (DiD) crossed bootstrap (B=10,000,
    shared stream groups, shared seed rows iff same training source else independent seed rows).
"""

from __future__ import annotations

import argparse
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
from scipy.optimize import minimize

from irpn_ttt.controllers import (
    CONTROLLER_SPECS,
    KIND_A5_NO_BUDGET,
    KIND_A8_EXPLICIT_INTERACTION,
    KIND_ALLSTEP,
    KIND_B3_SURPRISE_THRESH,
    KIND_B4_LEARNING_PROGRESS,
    KIND_FIXED_INTERVAL,
    KIND_FROZEN,
    KIND_ONLINE_RANDOM,
    KIND_REF_PHASE_AWARE,
)
from irpn_ttt.fast_rollout import DIM, ETA0, TEACHER_H, PackedEpisode, pack_episode
from irpn_ttt.phase5_controllers import (
    KIND_A8_NOFRUST,
    KIND_B6_PONDERTTT,
    KIND_B6B_PONDERTTT_SMOOTH,
    _ponder_params_nb,
    run_batch_p5_clean_mse_nb,
    run_episode_p5_nb,
)
from irpn_ttt.phase5_tasks import NOISE_LEVELS, generate_paired_noise_group
from irpn_ttt.tasks import generate_stream_episode
from irpn_ttt.tasks_track2 import generate_track2_episode

N_KEYS = 12
N_SEEDS = 8
N_GROUPS = 60
POPSIZE = 24
VAL_EVERY = 15
L2_REG = 1e-4

P5A_NEW_SPECS = {
    "A8_NoFrust_Retrain": (KIND_A8_NOFRUST, 8),
    "B6_PonderTTT_8s": (KIND_B6_PONDERTTT, 3),
    "B6b_PonderTTT_Smooth_8s": (KIND_B6B_PONDERTTT_SMOOTH, 3),
}

P5A_VALCAL_SPECS = {
    "B6_PonderTTT_ValCal": (KIND_B6_PONDERTTT, 3),
    "B6b_PonderTTT_Smooth_ValCal": (KIND_B6B_PONDERTTT_SMOOTH, 3),
}


def _build_train_val(track: str, seed_idx: int, rho: float) -> Tuple[List[PackedEpisode], List[PackedEpisode]]:
    if track == "track2":
        tr = [
            pack_episode(
                generate_track2_episode(seed=62000 + seed_idx * 100 + i, split=f"t2_tr_s{seed_idx}", pattern="random_markov", dim=DIM, n_keys=N_KEYS),
                rhos=(rho,),
            )
            for i in range(24)
        ]
        va = [
            pack_episode(
                generate_track2_episode(seed=65000 + i, split="t2_val", pattern="random_markov", dim=DIM, n_keys=N_KEYS),
                rhos=(rho,),
            )
            for i in range(30)
        ]
    else:
        tr = [
            pack_episode(
                generate_stream_episode(seed=10000 + seed_idx * 100 + i, split=f"tr_s{seed_idx}", pattern="random_markov", dim=DIM, teacher_hidden=TEACHER_H),
                rhos=(rho,),
            )
            for i in range(24)
        ]
        va = [
            pack_episode(
                generate_stream_episode(seed=20000 + i, split="val", pattern="random_markov", dim=DIM, teacher_hidden=TEACHER_H),
                rhos=(rho,),
            )
            for i in range(30)
        ]
    return tr, va


def train_p5a_seed_worker(args: Tuple[str, str, int, float, str]) -> Dict[str, Any]:
    """Train one (track, model_name, seed_idx, rho) with exact Phase 1/4 CMA-ES budget."""
    track, model_name, seed_idx, rho, ckpt_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    ckpt_path = Path(ckpt_dir_str) / f"{model_name}_s{seed_idx}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    kind_id, n_params = P5A_NEW_SPECS[model_name]
    t0 = time.perf_counter()
    tr_eps, va_eps = _build_train_val(track, seed_idx, rho)

    # Identical CMA-ES eval budget to Phase 4 (3,600 on T2) and Phase 1 (4,320 on T1)
    n_gens = 150 if track == "track2" else 180
    n_restarts = 2
    gens_per = n_gens // 2

    best_val = float("inf")
    best_tr = float("inf")
    best_params = np.zeros(n_params, dtype=np.float64)
    seed_base = 75000 if track == "track2" else 70000
    rng_init = np.random.default_rng(seed_base + seed_idx * 97 + kind_id * 13)

    for r_idx in range(n_restarts):
        x0 = rng_init.normal(0.0, 0.15 if n_params <= 3 else 0.08, size=n_params)
        opts: Dict[str, Any] = {
            "popsize": POPSIZE,
            "seed": (66000 if track == "track2" else 50000) + seed_idx * 313 + kind_id * 19 + r_idx * 7,
            "verbose": -9,
        }
        es = cma.CMAEvolutionStrategy(x0, 0.55, opts)
        for gen in range(1, gens_per + 1):
            xs = es.ask()
            fits = [run_batch_p5_clean_mse_nb(tr_eps, kind_id, x, rho, ETA0) + L2_REG * float(np.mean(x * x)) for x in xs]
            es.tell(xs, fits)
            if (gen % VAL_EVERY == 0) or (gen == gens_per):
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    vm = run_batch_p5_clean_mse_nb(va_eps, kind_id, cand, rho, ETA0)
                    if vm < best_val:
                        best_val = float(vm)
                        best_params = np.asarray(cand, dtype=np.float64).copy()
                        best_tr = float(run_batch_p5_clean_mse_nb(tr_eps, kind_id, cand, rho, ETA0))

    rec: Dict[str, Any] = {
        "track": track,
        "model": model_name,
        "kind_id": kind_id,
        "seed_idx": seed_idx,
        "rho": rho,
        "n_params": n_params,
        "eval_budget": n_gens * POPSIZE,
        "best_val_mse": best_val,
        "best_train_mse": best_tr,
        "elapsed_sec": time.perf_counter() - t0,
        "params": best_params.tolist(),
    }
    if kind_id in (KIND_B6_PONDERTTT, KIND_B6B_PONDERTTT_SMOOTH):
        tau0, gam, kap = _ponder_params_nb(best_params)
        rec["ponder_decoded"] = {"tau0": float(tau0), "gamma_ema": float(gam), "kappa": float(kap)}

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(ckpt_path)
    return rec


def calibrate_ponderttt_valonly(track: str, model_name: str, rho: float, ckpt_dir: Path) -> Dict[str, Any]:
    """Calibrate PonderTTT (3 scalars) EXCLUSIVELY on the 30 Dev/Val streams (zero test contact!)."""
    ckpt_path = ckpt_dir / f"{model_name}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    kind_id, n_params = P5A_VALCAL_SPECS[model_name]
    t0 = time.perf_counter()
    _, va_eps = _build_train_val(track, 0, rho)

    # Structured 3D grid over unconstrained logits (5 x 4 x 4 = 80 points) + Nelder-Mead polish
    grid_t = [-2.0, -1.0, -0.2, 0.6, 1.5]
    grid_g = [-2.2, -1.0, 0.0, 1.2]
    grid_k = [-2.2, -1.0, 0.0, 1.2]

    best_val = float("inf")
    best_x = np.zeros(3, dtype=np.float64)
    n_evals = 0
    for a in grid_t:
        for b in grid_g:
            for c in grid_k:
                x = np.array([a, b, c], dtype=np.float64)
                vm = run_batch_p5_clean_mse_nb(va_eps, kind_id, x, rho, ETA0)
                n_evals += 1
                if vm < best_val:
                    best_val = float(vm)
                    best_x = x.copy()

    def _obj(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        return run_batch_p5_clean_mse_nb(va_eps, kind_id, np.asarray(x, dtype=np.float64), rho, ETA0)

    res = minimize(_obj, best_x, method="Nelder-Mead", options={"maxfev": 100, "xatol": 1e-2, "fatol": 1e-4})
    if float(res.fun) < best_val:
        best_val = float(res.fun)
        best_x = np.asarray(res.x, dtype=np.float64).copy()

    tau0, gam, kap = _ponder_params_nb(best_x)
    rec = {
        "track": track,
        "model": model_name,
        "kind_id": kind_id,
        "rho": rho,
        "n_params": n_params,
        "calibration": "val_only_grid_plus_nelder_mead",
        "n_val_evals": n_evals,
        "best_val_mse": best_val,
        "elapsed_sec": time.perf_counter() - t0,
        "params": best_x.tolist(),
        "ponder_decoded": {"tau0": float(tau0), "gamma_ema": float(gam), "kappa": float(kap)},
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp.replace(ckpt_path)
    return rec


def _load_ckpt_params(ckpt_dir: Path, model_name: str, n_seeds: int = N_SEEDS) -> List[np.ndarray]:
    out = []
    for s in range(n_seeds):
        p = ckpt_dir / f"{model_name}_s{s}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        out.append(np.asarray(rec["params"], dtype=np.float64))
    return out


def crossed_point_bootstrap(
    matA: np.ndarray,
    matB: np.ndarray,
    shared_seeds: bool,
    n_boot: int = 10000,
    rng_seed: int = 20261215,
) -> Dict[str, Any]:
    """Paired crossed bootstrap for diff = mean(matA) - mean(matB) (positive => B has lower MSE than A!)."""
    rng = np.random.default_rng(rng_seed)
    sA, N = matA.shape
    sB, N2 = matB.shape
    assert N == N2
    meanA = float(matA.mean())
    meanB = float(matB.mean())
    diff = meanA - meanB
    rel_pct = 100.0 * diff / meanA if abs(meanA) > 1e-12 else 0.0

    # Vectorized bootstrap in chunks for speed and low memory
    boots = np.empty(n_boot, dtype=np.float64)
    boots_rel = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        col_idx = rng.integers(0, N, size=(m, N))
        rowA = rng.integers(0, sA, size=(m, sA)) if sA > 1 else np.zeros((m, 1), dtype=np.int64)
        if shared_seeds and sA == sB and sA > 1:
            rowB = rowA
        else:
            rowB = rng.integers(0, sB, size=(m, sB)) if sB > 1 else np.zeros((m, 1), dtype=np.int64)
        for bi in range(m):
            c = col_idx[bi]
            mA = matA[rowA[bi]][:, c].mean()
            mB = matB[rowB[bi]][:, c].mean()
            d = mA - mB
            boots[start + bi] = d
            boots_rel[start + bi] = 100.0 * d / mA if abs(mA) > 1e-12 else 0.0

    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    rel_lo, rel_hi = float(np.percentile(boots_rel, 2.5)), float(np.percentile(boots_rel, 97.5))
    # Finite-sample conservative two-sided p-value (>= 2 / (n_boot + 1))
    p_le = (int(np.sum(boots <= 0.0)) + 1.0) / float(n_boot + 1)
    p_ge = (int(np.sum(boots >= 0.0)) + 1.0) / float(n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_A": meanA,
        "mean_B": meanB,
        "diff_A_minus_B": diff,
        "ci95": [ci_lo, ci_hi],
        "rel_pct_gain_B_over_A": rel_pct,
        "rel_ci95_pct": [rel_lo, rel_hi],
        "p_crossed_boot": p_val,
        "shared_seeds": bool(shared_seeds and sA == sB and sA > 1),
        "sA": int(sA),
        "sB": int(sB),
        "N_streams": int(N),
    }


def crossed_did_bootstrap(
    matA_hi: np.ndarray,
    matB_hi: np.ndarray,
    matA_lo: np.ndarray,
    matB_lo: np.ndarray,
    shared_seeds: bool,
    n_boot: int = 10000,
    rng_seed: int = 20261215,
) -> Dict[str, Any]:
    """Direct Difference-in-Differences (DiD) crossed bootstrap:
       DiD = [mean(A_hi) - mean(B_hi)] - [mean(A_lo) - mean(B_lo)]
       Positive DiD => B's advantage over A INCREASES at hi noise relative to lo noise!
    """
    rng = np.random.default_rng(rng_seed)
    sA, N = matA_hi.shape
    sB, N2 = matB_hi.shape
    assert N == N2 == matA_lo.shape[1] == matB_lo.shape[1]
    assert sA == matA_lo.shape[0] and sB == matB_lo.shape[0]

    gap_hi = float(matA_hi.mean() - matB_hi.mean())
    gap_lo = float(matA_lo.mean() - matB_lo.mean())
    did = gap_hi - gap_lo

    dA = matA_hi - matA_lo  # (sA, N)
    dB = matB_hi - matB_lo  # (sB, N)
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        col_idx = rng.integers(0, N, size=(m, N))
        rowA = rng.integers(0, sA, size=(m, sA)) if sA > 1 else np.zeros((m, 1), dtype=np.int64)
        if shared_seeds and sA == sB and sA > 1:
            rowB = rowA
        else:
            rowB = rng.integers(0, sB, size=(m, sB)) if sB > 1 else np.zeros((m, 1), dtype=np.int64)
        for bi in range(m):
            c = col_idx[bi]
            boots[start + bi] = dA[rowA[bi]][:, c].mean() - dB[rowB[bi]][:, c].mean()

    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    p_le = (int(np.sum(boots <= 0.0)) + 1.0) / float(n_boot + 1)
    p_ge = (int(np.sum(boots >= 0.0)) + 1.0) / float(n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "gap_hi_A_minus_B": gap_hi,
        "gap_lo_A_minus_B": gap_lo,
        "did_hi_minus_lo": did,
        "did_ci95": [ci_lo, ci_hi],
        "p_did_crossed_boot": p_val,
        "shared_seeds": bool(shared_seeds and sA == sB and sA > 1),
        "sA": int(sA),
        "sB": int(sB),
        "N_streams": int(N),
    }


def _eval_model_on_episodes(
    eps: List[PackedEpisode],
    kind_id: int,
    param_list: List[np.ndarray],
    rho: float,
    matched_clean_budget: bool = False,
) -> Dict[str, Any]:
    S = len(param_list)
    N = len(eps)
    clean_mat = np.empty((S, N), dtype=np.float64)
    bit_mat = np.empty((S, N), dtype=np.float64)
    bwd_mat = np.empty((S, N), dtype=np.float64)
    pgc_mat = np.empty((S, N), dtype=np.float64)
    pgn_vals: List[float] = []
    dn_vals: List[float] = []
    dn_valid_per_seed: List[int] = []

    for si, params in enumerate(param_list):
        s_dn_cnt = 0
        for ni, ep in enumerate(eps):
            b_ovr = 0
            if matched_clean_budget:
                n_cl = int(np.sum(ep.is_noise == 0))
                b_ovr = max(1, int(np.rint(rho * n_cl)))
            res = run_episode_p5_nb(ep, kind_id, params, rho=rho, eta_const=ETA0, b_init_override=b_ovr, compute_probes=True, record_traces=False)
            clean_mat[si, ni] = res["clean_mse"]
            bit_mat[si, ni] = res["bit_acc"]
            bwd_mat[si, ni] = res["bwd_calls"]
            pgc_mat[si, ni] = res["p_g_clean"]
            if res["p_g_noise"] is not None:
                pgn_vals.append(res["p_g_noise"])
            if res["d_noise"] is not None:
                dn_vals.append(res["d_noise"])
                s_dn_cnt += 1
        dn_valid_per_seed.append(s_dn_cnt)

    seed_means = clean_mat.mean(axis=1)
    return {
        "clean_mse_mean": float(clean_mat.mean()),
        "clean_mse_seed_std": float(seed_means.std(ddof=1)) if S > 1 else 0.0,
        "clean_mse_stream_se": float(clean_mat.mean(axis=0).std(ddof=1) / np.sqrt(N)),
        "clean_mse_seed_means": [float(v) for v in seed_means],
        "bit_acc_mean": float(bit_mat.mean()),
        "bwd_calls_mean": float(bwd_mat.mean()),
        "p_g_clean_mean": float(pgc_mat.mean()),
        "p_g_noise_mean": float(np.mean(pgn_vals)) if pgn_vals else None,
        "d_noise_mean": float(np.mean(dn_vals)) if dn_vals else None,
        "n_dn_valid_per_seed": int(dn_valid_per_seed[0]),
        "n_seeds": S,
        "_clean_mat": clean_mat,
    }


def run_track_eval(track: str, rho: float, raw_mats_out: Dict[str, np.ndarray]) -> Dict[str, Any]:
    rho_tag = f"rho{int(round(rho * 100))}"
    p5_ckpt_dir = ROOT / "results" / "phase5" / f"checkpoints_5a_{track}_{rho_tag}"
    t1_ckpt_dir = ROOT / "results" / f"checkpoints_{rho_tag}"
    t2_ckpt_dir = ROOT / "results" / "phase4" / f"checkpoints_t2_{rho_tag}"
    p5_t1_ckpt_dir = ROOT / "results" / "phase5" / f"checkpoints_5a_track1_{rho_tag}"

    # Build fresh held-out paired groups
    seed_start = 80000 if track == "track2" else 85000
    packed_by_lvl: Dict[str, List[PackedEpisode]] = {f"{int(round(p*100)):02d}": [] for p in NOISE_LEVELS}
    lvl_meta: Dict[str, Dict[str, Any]] = {}

    for i in range(N_GROUPS):
        grp = generate_paired_noise_group(seed_start + i, track=track, split="p5a_test")
        for p_n in NOISE_LEVELS:
            key = f"{int(round(p_n * 100)):02d}"
            packed_by_lvl[key].append(pack_episode(grp[p_n], rhos=(rho,)))

    for p_n in NOISE_LEVELS:
        key = f"{int(round(p_n * 100)):02d}"
        eps = packed_by_lvl[key]
        Ls = [e.length for e in eps]
        n_cl = [int(np.sum(e.is_noise == 0)) for e in eps]
        n_ns = [int(np.sum(e.is_noise == 1)) for e in eps]
        bs = [max(1, int(np.rint(rho * e.length))) for e in eps]
        lvl_meta[key] = {
            "target_noise_pct": int(round(p_n * 100)),
            "empirical_noise_frac_mean": float(np.mean([ns / l for ns, l in zip(n_ns, Ls)])),
            "length_mean": float(np.mean(Ls)),
            "n_clean_mean": float(np.mean(n_cl)),
            "b_init_mean": float(np.mean(bs)),
            "b_init_over_n_clean_mean": float(np.mean([b / max(1, c) for b, c in zip(bs, n_cl)])),
        }

    # Assemble model roster: (display_name, kind_id, param_list, source_group)
    z1 = [np.zeros(1, dtype=np.float64)]
    roster: List[Tuple[str, int, List[np.ndarray], str]] = [
        ("B0_Frozen", KIND_FROZEN, z1, "fixed"),
        ("B0_AllStep", KIND_ALLSTEP, z1, "fixed"),
        ("Ref_PhaseAware", KIND_REF_PHASE_AWARE, z1, "fixed"),
        ("B1_FixedInterval", KIND_FIXED_INTERVAL, z1, "fixed"),
        ("B2_OnlineRandom", KIND_ONLINE_RANDOM, z1, "fixed"),
    ]

    # ValCal PonderTTT (1 profile)
    for mname, (kid, _) in P5A_VALCAL_SPECS.items():
        rec = json.loads((p5_ckpt_dir / f"{mname}.json").read_text(encoding="utf-8"))
        roster.append((mname, kid, [np.asarray(rec["params"], dtype=np.float64)], f"valcal_{track}"))

    if track == "track2":
        roster.extend([
            ("T2_B3_Surp", KIND_B3_SURPRISE_THRESH, _load_ckpt_params(t2_ckpt_dir, "B3_SurpriseThresh"), "t2"),
            ("T2_B4_LP", KIND_B4_LEARNING_PROGRESS, _load_ckpt_params(t2_ckpt_dir, "B4_LearningProgress"), "t2"),
            ("T2_B6_PonderTTT_8s", KIND_B6_PONDERTTT, _load_ckpt_params(p5_ckpt_dir, "B6_PonderTTT_8s"), "t2"),
            ("T2_B6b_PonderTTT_Smooth_8s", KIND_B6B_PONDERTTT_SMOOTH, _load_ckpt_params(p5_ckpt_dir, "B6b_PonderTTT_Smooth_8s"), "t2"),
            ("T2_A8_NoFrust_Retrain", KIND_A8_NOFRUST, _load_ckpt_params(p5_ckpt_dir, "A8_NoFrust_Retrain"), "t2"),
            ("T2_A8_Retrain", KIND_A8_EXPLICIT_INTERACTION, _load_ckpt_params(t2_ckpt_dir, "A8_ExplicitInteraction"), "t2"),
            ("T2_A5_Retrain", KIND_A5_NO_BUDGET, _load_ckpt_params(t2_ckpt_dir, "A5_NoBudget"), "t2"),
            # Zero-shot direct gating transfers from Track 1 (explicitly separated!)
            ("ZeroShot_T1_B4_LP", KIND_B4_LEARNING_PROGRESS, _load_ckpt_params(t1_ckpt_dir, "B4_LearningProgress"), "t1_zs"),
            ("ZeroShot_T1_A8_NoFrust", KIND_A8_NOFRUST, _load_ckpt_params(p5_t1_ckpt_dir, "A8_NoFrust_Retrain"), "t1_zs"),
            ("ZeroShot_T1_A8", KIND_A8_EXPLICIT_INTERACTION, _load_ckpt_params(t1_ckpt_dir, "A8_ExplicitInteraction"), "t1_zs"),
            ("ZeroShot_T1_A5", KIND_A5_NO_BUDGET, _load_ckpt_params(t1_ckpt_dir, "A5_NoBudget"), "t1_zs"),
        ])
    else:
        roster.extend([
            ("T1_B3_Surp", KIND_B3_SURPRISE_THRESH, _load_ckpt_params(t1_ckpt_dir, "B3_SurpriseThresh"), "t1"),
            ("T1_B4_LP", KIND_B4_LEARNING_PROGRESS, _load_ckpt_params(t1_ckpt_dir, "B4_LearningProgress"), "t1"),
            ("T1_B6_PonderTTT_8s", KIND_B6_PONDERTTT, _load_ckpt_params(p5_ckpt_dir, "B6_PonderTTT_8s"), "t1"),
            ("T1_B6b_PonderTTT_Smooth_8s", KIND_B6B_PONDERTTT_SMOOTH, _load_ckpt_params(p5_ckpt_dir, "B6b_PonderTTT_Smooth_8s"), "t1"),
            ("T1_A8_NoFrust_Retrain", KIND_A8_NOFRUST, _load_ckpt_params(p5_ckpt_dir, "A8_NoFrust_Retrain"), "t1"),
            ("T1_A8", KIND_A8_EXPLICIT_INTERACTION, _load_ckpt_params(t1_ckpt_dir, "A8_ExplicitInteraction"), "t1"),
            ("T1_A5", KIND_A5_NO_BUDGET, _load_ckpt_params(t1_ckpt_dir, "A5_NoBudget"), "t1"),
        ])

    src_map = {name: src for name, _, _, src in roster}
    results_by_lvl: Dict[str, Dict[str, Any]] = {}
    mats: Dict[str, Dict[str, np.ndarray]] = {}

    eval_conditions = [(f"{int(round(p*100)):02d}", packed_by_lvl[f"{int(round(p*100)):02d}"], False) for p in NOISE_LEVELS]
    if abs(rho - 0.20) < 1e-6:
        eval_conditions.append(("50_matched", packed_by_lvl["50"], True))
        eps50 = packed_by_lvl["50"]
        lvl_meta["50_matched"] = {
            "target_noise_pct": 50,
            "budget_mode": "clean_step_matched_0.20_x_N_clean",
            "empirical_noise_frac_mean": lvl_meta["50"]["empirical_noise_frac_mean"],
            "length_mean": lvl_meta["50"]["length_mean"],
            "n_clean_mean": lvl_meta["50"]["n_clean_mean"],
            "b_init_mean": float(np.mean([max(1, int(np.rint(0.20 * int(np.sum(e.is_noise == 0))))) for e in eps50])),
            "b_init_over_n_clean_mean": 0.20,
        }

    for cond_key, eps, matched_flag in eval_conditions:
        results_by_lvl[cond_key] = {}
        mats[cond_key] = {}
        for mname, kid, plist, _ in roster:
            ev = _eval_model_on_episodes(eps, kid, plist, rho=rho, matched_clean_budget=matched_flag)
            cmat = ev.pop("_clean_mat")
            results_by_lvl[cond_key][mname] = ev
            mats[cond_key][mname] = cmat
            raw_mats_out[f"{track}_{rho_tag}_{cond_key}__{mname}"] = cmat

    # Direct paired & DiD crossed bootstrap contrasts
    a8_main = "T2_A8_Retrain" if track == "track2" else "T1_A8"
    a8_nf = "T2_A8_NoFrust_Retrain" if track == "track2" else "T1_A8_NoFrust_Retrain"
    b4_main = "T2_B4_LP" if track == "track2" else "T1_B4_LP"
    b6s_8s = "T2_B6b_PonderTTT_Smooth_8s" if track == "track2" else "T1_B6b_PonderTTT_Smooth_8s"
    b6r_8s = "T2_B6_PonderTTT_8s" if track == "track2" else "T1_B6_PonderTTT_8s"

    compare_pairs = [
        (b4_main, a8_main),
        (a8_nf, a8_main),
        ("B6b_PonderTTT_Smooth_ValCal", a8_main),
        ("B6_PonderTTT_ValCal", a8_main),
        (b6s_8s, a8_main),
        (b6r_8s, a8_main),
        ("B1_FixedInterval", a8_main),
        ("T2_B3_Surp" if track == "track2" else "T1_B3_Surp", a8_main),
        (b4_main, a8_nf),
    ]
    if track == "track2":
        compare_pairs.extend([
            ("T2_B4_LP", "ZeroShot_T1_A8"),
            ("ZeroShot_T1_B4_LP", "ZeroShot_T1_A8"),
            ("ZeroShot_T1_A8_NoFrust", "ZeroShot_T1_A8"),
            ("T2_A8_NoFrust_Retrain", "ZeroShot_T1_A8"),
            ("B6b_PonderTTT_Smooth_ValCal", "ZeroShot_T1_A8"),
            ("ZeroShot_T1_A8", "T2_A8_Retrain"),
        ])

    point_diffs: Dict[str, Dict[str, Any]] = {}
    did_contrasts: Dict[str, Dict[str, Any]] = {}

    for mA, mB in compare_pairs:
        sh = (src_map[mA] == src_map[mB]) and (src_map[mA] in ("t2", "t1", "t1_zs"))
        pk = f"{mA}__vs__{mB}"
        point_diffs[pk] = {}
        for cond_key, _, _ in eval_conditions:
            point_diffs[pk][cond_key] = crossed_point_bootstrap(
                mats[cond_key][mA], mats[cond_key][mB], shared_seeds=sh, n_boot=10000, rng_seed=20261215
            )
        did_contrasts[pk] = {}
        for hi_key in [c[0] for c in eval_conditions if c[0] != "00"]:
            did_contrasts[pk][f"{hi_key}_minus_00"] = crossed_did_bootstrap(
                mats[hi_key][mA], mats[hi_key][mB], mats["00"][mA], mats["00"][mB],
                shared_seeds=sh, n_boot=10000, rng_seed=20261215,
            )

    return {
        "track": track,
        "rho": rho,
        "n_groups": N_GROUPS,
        "group_seed_start": seed_start,
        "level_metadata": lvl_meta,
        "metrics_by_level": results_by_lvl,
        "point_diffs_crossed_boot": point_diffs,
        "did_contrasts_crossed_boot": did_contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("=== PHASE 5A: Training A8_NoFrust_Retrain & PonderTTT (ValCal + 8-Seed) ===", flush=True)

    # 1) Launch parallel CMA-ES jobs for all (track, rho, model, seed)
    jobs: List[Tuple[str, str, int, float, str]] = []
    for track in ("track2", "track1"):
        for rho in (0.20, 0.35):
            rho_tag = f"rho{int(round(rho * 100))}"
            cdir = str(ROOT / "results" / "phase5" / f"checkpoints_5a_{track}_{rho_tag}")
            for mname in P5A_NEW_SPECS:
                for s in range(N_SEEDS):
                    jobs.append((track, mname, s, rho, cdir))

    print(f"Dispatching {len(jobs)} CMA-ES training jobs across {args.workers} workers...", flush=True)
    t_tr = time.perf_counter()
    done_cnt = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_p5a_seed_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            rec = fut.result()
            done_cnt += 1
            if done_cnt % 12 == 0 or done_cnt == len(jobs):
                print(
                    f"  [{done_cnt:2d}/{len(jobs)}] {rec['track']} rho={rec['rho']:.2f} "
                    f"{rec['model']} s{rec['seed_idx']} val={rec['best_val_mse']:.4f} ({time.perf_counter()-t_tr:.1f}s)",
                    flush=True,
                )

    # 2) Val-only calibration of PonderTTT (zero test contact!)
    valcal_summary: Dict[str, Any] = {}
    for track in ("track2", "track1"):
        for rho in (0.20, 0.35):
            rho_tag = f"rho{int(round(rho * 100))}"
            cdir = ROOT / "results" / "phase5" / f"checkpoints_5a_{track}_{rho_tag}"
            for mname in P5A_VALCAL_SPECS:
                rec = calibrate_ponderttt_valonly(track, mname, rho, cdir)
                valcal_summary[f"{track}_{rho_tag}_{mname}"] = rec
                print(
                    f"  [ValCal] {track} {rho_tag} {mname}: val={rec['best_val_mse']:.4f} "
                    f"decoded={rec['ponder_decoded']} ({rec['n_val_evals']} evals)",
                    flush=True,
                )

    # 3) Held-Out Paired Block-Noise Ratio Evaluation & DiD Crossed Bootstrap
    print("\n=== PHASE 5A: Evaluating Held-Out Paired Noise Sweep (N=60 groups/track) ===", flush=True)
    raw_mats: Dict[str, np.ndarray] = {}
    out: Dict[str, Any] = {
        "run_id": "IRPN-P5-20261215-01",
        "protocol_file": "PROTOCOL_PHASE5_LOCKED.md",
        "protocol_sha256_file": "results/phase5/protocol_phase5_sha256.txt",
        "valcal_ponderttt_profiles": valcal_summary,
        "evaluations": {},
    }

    for track in ("track2", "track1"):
        for rho in (0.20, 0.35):
            rho_tag = f"rho{int(round(rho * 100))}"
            key = f"{track}_{rho_tag}"
            t_ev = time.perf_counter()
            ev = run_track_eval(track, rho, raw_mats)
            out["evaluations"][key] = ev
            print(f"\n--- Summary: {key} ({time.perf_counter()-t_ev:.1f}s) ---", flush=True)
            a8_k = "T2_A8_Retrain" if track == "track2" else "T1_A8"
            nf_k = "T2_A8_NoFrust_Retrain" if track == "track2" else "T1_A8_NoFrust_Retrain"
            b4_k = "T2_B4_LP" if track == "track2" else "T1_B4_LP"
            for lvl in ("00", "10", "25", "50", "75", "50_matched"):
                if lvl not in ev["metrics_by_level"]:
                    continue
                ml = ev["metrics_by_level"][lvl]
                print(
                    f"  p={lvl:10s} | Fix={ml['B1_FixedInterval']['clean_mse_mean']:.4f} "
                    f"PndS={ml['B6b_PonderTTT_Smooth_ValCal']['clean_mse_mean']:.4f} "
                    f"B4={ml[b4_k]['clean_mse_mean']:.4f} "
                    f"A8_NF={ml[nf_k]['clean_mse_mean']:.4f} "
                    f"A8={ml[a8_k]['clean_mse_mean']:.4f}",
                    flush=True,
                )
            for pair_name in (f"{b4_k}__vs__{a8_k}", f"{nf_k}__vs__{a8_k}", f"B6b_PonderTTT_Smooth_ValCal__vs__{a8_k}"):
                d50 = ev["did_contrasts_crossed_boot"][pair_name]["50_minus_00"]
                print(
                    f"  [DiD 50-0] {pair_name}: DiD={d50['did_hi_minus_lo']:+.4f} "
                    f"95%CI=[{d50['did_ci95'][0]:+.4f}, {d50['did_ci95'][1]:+.4f}] p={d50['p_did_crossed_boot']:.4f}",
                    flush=True,
                )

    out["total_elapsed_sec"] = time.perf_counter() - t_all
    res_dir = ROOT / "results" / "phase5"
    res_dir.mkdir(parents=True, exist_ok=True)
    json_path = res_dir / "phase5a_noise_sweep_results.json"
    npz_path = res_dir / "phase5a_raw_clean_mse_matrices.npz"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(npz_path, **raw_mats)
    print(f"\nSaved {json_path} and {npz_path} (total {out['total_elapsed_sec']:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
