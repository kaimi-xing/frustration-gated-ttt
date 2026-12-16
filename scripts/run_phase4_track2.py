"""Phase 4B: Track 2 Discrete Associative Key-Value Recall — Zero-Shot Transfer & Same-Architecture Re-Training.

Strictly follows Phase 3 review protocol:
  - Explicitly separates:
      1) Zero-Shot Direct Parameter Transfer from Track 1 (ZERO Track 2 training!)
         [T1toT2_ZeroShot_A8 (11p), A5 (91p), M_IRPN (92p), A7_GAM (91p), A3_Linear (6p)]
      2) Same-Architecture Re-Trained on Track 2 (8 seeds each, identical 3,600 CMA-ES evals)
         [A8 (11p), A5 (91p), A7_GAM (91p), A3_Linear (6p), A2_NoFrust (91p),
          B4_LP (6p), B5_HistVar (92p), B3_Surp (2p), A4_BudTime (89p)]
         (Explicitly interpreted as structural/inductive-bias reusability, distinct from zero-shot transfer!)
  - Disjoint Track 2 seed ranges (M=12 discrete keys, d=8 bipolar {-1,+1}^8 codewords):
      * Carrier audit (done): 60000..61999
      * Track 2 Train       : 62000 + seed*100 .. +23 (24 fresh discrete random_markov streams/seed)
      * Track 2 Val         : 65000 .. 65029 (30 streams for checkpoint selection)
      * T2_UnseenGeneral    : 70000 .. 70059 (60 locked discrete random_markov streams)
      * T2_LongNoise        : 71000 .. 71039 (40 locked discrete long_noise streams)
      * T2_Reactivation     : 72000 .. 72039 (40 locked discrete reactivation streams)
  - Reports BOTH CleanMSE AND Discrete Bit-Sign Recall Accuracy (BitAcc %), plus Pre/Post Codebook Probe,
    D_noise (with exact valid-stream denominator N_dn), Adaptation Speed, and Paired-Seed Crossed Bootstrap!
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cma
import numpy as np
from numba import njit

from irpn_ttt.controllers import CONTROLLER_SPECS, eval_controller_logit_nb
from irpn_ttt.fast_rollout import (
    ALPHA0,
    BETA0,
    CARRIER_VERSION,
    DIM,
    ETA0,
    GRAD_CLIP,
    PackedEpisode,
    pack_episode,
    run_batch_clean_mse_nb,
    run_episode_nb,
    run_matched_random_nb,
)
from irpn_ttt.tasks_track2 import generate_track2_episode
from run_phase3 import apply_holm, paired_stats_p3

N_KEYS = 12
N_TRAIN = 24
N_VAL = 30
POPSIZE = 24
N_GENS = 150    # 3,600 fitness evals per seed across ALL trainable Track 2 models
VAL_EVERY = 15
L2_REG = 1e-4

RETRAIN_MODELS = [
    "B3_SurpriseThresh",
    "B4_LearningProgress",
    "B5_HistoryVariance",
    "A4_BudgetTimeOnly",
    "A2_NoFrustration",
    "A3_Linear",
    "A7_AdditiveNonlinear",
    "A8_ExplicitInteraction",
    "A5_NoBudget",
]

ZEROSHOT_MODELS = [
    "A8_ExplicitInteraction",
    "A5_NoBudget",
    "M_IRPN",
    "A7_AdditiveNonlinear",
    "A3_Linear",
]

FIXED_MODELS = [
    "B0_Frozen",
    "B0_AllStep",
    "Ref_PhaseAware",
    "B1_FixedInterval",
    "B2_OnlineRandom",
]


@njit(cache=True)
def _eval_bit_recall_acc_nb(
    X: np.ndarray,
    Y: np.ndarray,
    is_noise: np.ndarray,
    W1_init: np.ndarray,
    b1_init: np.ndarray,
    W2_init: np.ndarray,
    b2_init: np.ndarray,
    g_trace: np.ndarray,
) -> float:
    """Replay exact g_trace to compute pre-update discrete Bit-Sign Recall Accuracy on clean steps."""
    L, d = X.shape
    h = W1_init.shape[1]
    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = b2_init.copy()
    SW1 = np.zeros_like(W1)
    Sb1 = np.zeros_like(b1)
    SW2 = np.zeros_like(W2)
    Sb2 = np.zeros_like(b2)

    a1 = np.empty(h, dtype=np.float64)
    da1 = np.empty(h, dtype=np.float64)
    err = np.empty(d, dtype=np.float64)
    d_err = np.empty(d, dtype=np.float64)
    d_h1 = np.empty(h, dtype=np.float64)
    gW1 = np.empty((d, h), dtype=np.float64)
    gW2 = np.empty((h, d), dtype=np.float64)

    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0
    correct_bits = 0
    total_bits = 0

    for t in range(L):
        for j in range(h):
            val = b1[j]
            for i in range(d):
                val += X[t, i] * W1[i, j]
            vc = 30.0 if val > 30.0 else (-30.0 if val < -30.0 else val)
            sig = 1.0 / (1.0 + np.exp(-vc))
            a1[j] = val * sig
            da1[j] = sig * (1.0 + val * (1.0 - sig))

        for k in range(d):
            pk = b2[k]
            for j in range(h):
                pk += a1[j] * W2[j, k]
            err[k] = pk - Y[t, k]
            if is_noise[t] == 0:
                if (pk >= 0.0 and Y[t, k] > 0.0) or (pk < 0.0 and Y[t, k] < 0.0):
                    correct_bits += 1
                total_bits += 1

        if g_trace[t] == 1:
            for k in range(d):
                d_err[k] = err[k] * two_inv_d
            gn2 = 0.0
            for k in range(d):
                gn2 += d_err[k] * d_err[k]
            for j in range(h):
                aj = a1[j]
                da_acc = 0.0
                for k in range(d):
                    gv = aj * d_err[k]
                    gW2[j, k] = gv
                    gn2 += gv * gv
                    da_acc += W2[j, k] * d_err[k]
                dh = da_acc * da1[j]
                d_h1[j] = dh
                gn2 += dh * dh
                for i in range(d):
                    gv1 = X[t, i] * dh
                    gW1[i, j] = gv1
                    gn2 += gv1 * gv1
            gnorm = np.sqrt(gn2)
            eff_eta = ETA0 * (GRAD_CLIP / (gnorm + 1e-12)) if gnorm > GRAD_CLIP else ETA0
            for i in range(d):
                for j in range(h):
                    sv = BETA0 * SW1[i, j] - eff_eta * gW1[i, j]
                    SW1[i, j] = sv
                    W1[i, j] = keep * W1[i, j] + sv
            for j in range(h):
                sb = BETA0 * Sb1[j] - eff_eta * d_h1[j]
                Sb1[j] = sb
                b1[j] = keep * b1[j] + sb
                for k in range(d):
                    s2 = BETA0 * SW2[j, k] - eff_eta * gW2[j, k]
                    SW2[j, k] = s2
                    W2[j, k] = keep * W2[j, k] + s2
            for k in range(d):
                sb2 = BETA0 * Sb2[k] - eff_eta * d_err[k]
                Sb2[k] = sb2
                b2[k] = keep * b2[k] + sb2
        else:
            for i in range(d):
                for j in range(h):
                    SW1[i, j] *= BETA0
            for j in range(h):
                Sb1[j] *= BETA0
                for k in range(d):
                    SW2[j, k] *= BETA0
            for k in range(d):
                Sb2[k] *= BETA0

    return float(correct_bits) / float(max(1, total_bits))


def _build_t2_split(seed_start: int, n: int, split: str, pattern: str, rho: float) -> List[PackedEpisode]:
    return [
        pack_episode(
            generate_track2_episode(seed=seed_start + i, split=split, pattern=pattern, dim=DIM, n_keys=N_KEYS),
            rhos=(rho,),
        )
        for i in range(n)
    ]


def train_t2_seed(args: Tuple[str, int, float, str]) -> Dict[str, Any]:
    model_name, seed_idx, rho, ckpt_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    ckpt_path = Path(ckpt_dir_str) / f"{model_name}_s{seed_idx}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    spec = CONTROLLER_SPECS[model_name]
    t0 = time.perf_counter()

    tr_eps = _build_t2_split(62000 + seed_idx * 100, N_TRAIN, f"t2_tr_s{seed_idx}", "random_markov", rho)
    va_eps = _build_t2_split(65000, N_VAL, "t2_val", "random_markov", rho)

    if spec.n_params <= 12:
        n_restarts, gens_per = 2, N_GENS // 2
    else:
        n_restarts, gens_per = 1, N_GENS

    best_val = float("inf")
    best_params = np.zeros(spec.n_params, dtype=np.float64)
    best_tr = float("inf")
    rng_init = np.random.default_rng(75000 + seed_idx * 97 + spec.kind_id * 13)

    for r_idx in range(n_restarts):
        x0 = rng_init.normal(0.0, 0.08, size=spec.n_params)
        if model_name == "B3_SurpriseThresh":
            x0 = np.array([0.45, 0.25], dtype=np.float64) + rng_init.normal(0.0, 0.12, size=2)
        opts: Dict[str, Any] = {
            "popsize": POPSIZE,
            "seed": 66000 + seed_idx * 313 + spec.kind_id * 19 + r_idx * 7,
            "verbose": -9,
        }
        if spec.n_params >= 30:
            opts["CMA_diagonal"] = 30
        es = cma.CMAEvolutionStrategy(x0, 0.55, opts)
        for gen in range(1, gens_per + 1):
            xs = es.ask()
            fits = [run_batch_clean_mse_nb(tr_eps, spec.kind_id, x, rho) + L2_REG * float(np.mean(x * x)) for x in xs]
            es.tell(xs, fits)
            if (gen % VAL_EVERY == 0) or (gen == gens_per):
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    vm = run_batch_clean_mse_nb(va_eps, spec.kind_id, cand, rho)
                    if vm < best_val:
                        best_val = float(vm)
                        best_params = np.asarray(cand, dtype=np.float64).copy()
                        best_tr = float(run_batch_clean_mse_nb(tr_eps, spec.kind_id, cand, rho))

    rec = {
        "model": model_name,
        "seed_idx": seed_idx,
        "rho": rho,
        "n_params": spec.n_params,
        "best_val_mse": best_val,
        "best_train_mse": best_tr,
        "elapsed_sec": time.perf_counter() - t0,
        "params": best_params.tolist(),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    tmp.replace(ckpt_path)
    return rec


def eval_t2_suite(
    episodes: List[PackedEpisode],
    entries: List[Tuple[str, str, int, int, List[np.ndarray]]],
    rho: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate all Track 2 entries (fixed, zero-shot from T1, re-trained on T2, plus MatchedRandom)."""
    N = len(episodes)
    valid_dn = np.zeros(N, dtype=bool)
    for ei, ep in enumerate(episodes):
        seen_c = False
        for si in range(len(ep.seg_starts)):
            if ep.seg_is_noise[si] == 0:
                seen_c = True
            elif seen_c:
                valid_dn[ei] = True
                break
    valid_idx = np.where(valid_dn)[0]
    N_dn = len(valid_idx)
    dn_pos = {int(ei): k for k, ei in enumerate(valid_idx)}

    summary: Dict[str, Any] = {}
    mse_mats: Dict[str, np.ndarray] = {}
    acc_mats: Dict[str, np.ndarray] = {}
    dn_mats: Dict[str, np.ndarray] = {}
    a8_bwd_mat: Optional[np.ndarray] = None

    for label, group, kind_id, n_params, plist in entries:
        S = len(plist)
        cm_mat = np.zeros((S, N), dtype=np.float64)
        ac_mat = np.zeros((S, N), dtype=np.float64)
        dm_mat = np.zeros((S, max(1, N_dn)), dtype=np.float64)
        bwd_mat = np.zeros((S, N), dtype=np.int32)
        pre_all, post_all, dn_all, pgc_all, pgn_all, adm_all, adr_all, reac_all = [], [], [], [], [], [], [], []

        for si, pv in enumerate(plist):
            for ei, ep in enumerate(episodes):
                r = run_episode_nb(ep, kind_id, pv, rho=rho, compute_probes=True, record_traces=True)
                cm_mat[si, ei] = r["clean_mse"]
                bwd_mat[si, ei] = r["bwd_calls"]
                ac_mat[si, ei] = _eval_bit_recall_acc_nb(
                    ep.X, ep.Y, ep.is_noise, ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init, r["g_trace"]
                )
                pgc_all.append(r["p_g_clean"])
                if r["p_g_noise"] is not None:
                    pgn_all.append(r["p_g_noise"])
                if r["d_noise"] is not None:
                    dn_all.append(r["d_noise"])
                    pre_all.append(r["pre_noise_mse"])
                    post_all.append(r["post_noise_mse"])
                    if ei in dn_pos:
                        dm_mat[si, dn_pos[ei]] = r["d_noise"]
                if r["adapt_rmst"] is not None:
                    adm_all.append(r["adapt_rmst"])
                    adr_all.append(r["adapt_rate"])
                if r["react_mse"] is not None:
                    reac_all.append(r["react_mse"])

        if label == "T2_Retrain_A8":
            a8_bwd_mat = bwd_mat.copy()

        mse_mats[label] = cm_mat
        acc_mats[label] = ac_mat
        dn_mats[label] = dm_mat
        s_mses = cm_mat.mean(axis=1)
        s_accs = ac_mat.mean(axis=1)
        summary[label] = {
            "group": group,
            "n_params": n_params,
            "n_seeds": S,
            "n_streams": N,
            "n_dnoise_streams": int(N_dn),
            "clean_mse_mean": float(cm_mat.mean()),
            "clean_mse_seed_std": float(s_mses.std(ddof=1)) if S > 1 else 0.0,
            "bit_acc_mean": float(ac_mat.mean()),
            "bit_acc_seed_std": float(s_accs.std(ddof=1)) if S > 1 else 0.0,
            "pre_noise_probe_mse": float(np.mean(pre_all)) if pre_all else 0.0,
            "post_noise_probe_mse": float(np.mean(post_all)) if post_all else 0.0,
            "d_noise_mean": float(np.mean(dn_all)) if dn_all else 0.0,
            "p_g_clean": float(np.mean(pgc_all)),
            "p_g_noise": float(np.mean(pgn_all)) if pgn_all else 0.0,
            "bwd_calls_mean": float(bwd_mat.mean()),
            "adapt_rmst_mean": float(np.mean(adm_all)) if adm_all else None,
            "adapt_reach_rate": float(np.mean(adr_all)) if adr_all else None,
            "react_mse_mean": float(np.mean(reac_all)) if reac_all else None,
            "seed_clean_mses": [float(v) for v in s_mses],
        }

    # PostHoc_MatchedRandom matching T2_Retrain_A8 exact per-episode update count
    assert a8_bwd_mat is not None
    S_m = a8_bwd_mat.shape[0]
    mr_mat = np.zeros((S_m, N), dtype=np.float64)
    mr_bwd = []
    for si in range(S_m):
        for ei, ep in enumerate(episodes):
            u_t = int(a8_bwd_mat[si, ei])
            draws = [run_matched_random_nb(ep, target_updates=u_t, rho=rho, seed=si * 10 + di)["clean_mse"] for di in range(3)]
            mr_mat[si, ei] = float(np.mean(draws))
            mr_bwd.append(u_t)
    mse_mats["PostHoc_MatchedRandom"] = mr_mat
    summary["PostHoc_MatchedRandom"] = {
        "group": "posthoc", "n_params": 0, "n_seeds": S_m, "n_streams": N, "n_dnoise_streams": int(N_dn),
        "clean_mse_mean": float(mr_mat.mean()), "clean_mse_seed_std": float(mr_mat.mean(axis=1).std(ddof=1)),
        "bit_acc_mean": 0.0, "bit_acc_seed_std": 0.0,
        "pre_noise_probe_mse": 0.0, "post_noise_probe_mse": 0.0, "d_noise_mean": 0.0,
        "p_g_clean": 0.0, "p_g_noise": 0.0, "bwd_calls_mean": float(np.mean(mr_bwd)),
        "adapt_rmst_mean": None, "adapt_reach_rate": None, "react_mse_mean": None,
        "seed_clean_mses": [float(v) for v in mr_mat.mean(axis=1)],
    }

    return summary, mse_mats, acc_mats, dn_mats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    rho, n_seeds, workers = float(args.rho), int(args.seeds), int(args.workers)
    tag = f"rho{int(round(rho * 100)):02d}"
    out_dir = ROOT / "results" / "phase4"
    ckpt_dir = out_dir / f"checkpoints_t2_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t1_ckpt_dir = ROOT / "results" / f"checkpoints_{tag}"

    t0 = time.perf_counter()
    print(f"=== IRPN-TTT Phase 4B Track 2 Discrete Associative Recall | M={N_KEYS} | rho={rho:.2f} | S={n_seeds} | workers={workers} ===", flush=True)

    # Warm up JIT
    _w = _build_t2_split(62000, 1, "warm", "random_markov", rho)
    for m in RETRAIN_MODELS:
        sp = CONTROLLER_SPECS[m]
        r = run_episode_nb(_w[0], sp.kind_id, np.zeros(sp.n_params), rho=rho, compute_probes=True, record_traces=True)
        _eval_bit_recall_acc_nb(_w[0].X, _w[0].Y, _w[0].is_noise, _w[0].W1_init, _w[0].b1_init, _w[0].W2_init, _w[0].b2_init, r["g_trace"])

    jobs = [(m, s, rho, str(ckpt_dir)) for m in RETRAIN_MODELS for s in range(n_seeds)]
    print(f"Numba JIT ready ({time.perf_counter()-t0:.1f}s). Launching {len(jobs)} parallel Track 2 training jobs...", flush=True)
    recs_by_m: Dict[str, List[Dict[str, Any]]] = {m: [] for m in RETRAIN_MODELS}
    done = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(train_t2_seed, jobs):
            recs_by_m[rec["model"]].append(rec)
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print(f"  Progress: {done:2d}/{len(jobs)} | latest={rec['model']:23s} s{rec['seed_idx']} val={rec['best_val_mse']:.4f} ({rec['elapsed_sec']:.1f}s) | wall={time.perf_counter()-t0:.0f}s", flush=True)

    # Assemble evaluation entries with CRYSTAL-CLEAR Zero-Shot vs Re-Trained separation!
    short_map = {
        "B3_SurpriseThresh": "B3_Surp", "B4_LearningProgress": "B4_LP", "B5_HistoryVariance": "B5_HistVar",
        "A4_BudgetTimeOnly": "A4_BudTime", "A2_NoFrustration": "A2_NoFrust", "A3_Linear": "A3_Linear",
        "A7_AdditiveNonlinear": "A7_GAM", "A8_ExplicitInteraction": "A8", "A5_NoBudget": "A5_NoBudget", "M_IRPN": "M_IRPN",
    }
    entries: List[Tuple[str, str, int, int, List[np.ndarray]]] = []
    for fm in FIXED_MODELS:
        sp = CONTROLLER_SPECS[fm]
        entries.append((fm, "ref" if fm in ("B0_Frozen", "B0_AllStep", "Ref_PhaseAware") else "baseline", sp.kind_id, 0, [np.zeros(1)]))
    for zm in ZEROSHOT_MODELS:
        sp = CONTROLLER_SPECS[zm]
        plist = [np.array(json.loads((t1_ckpt_dir / f"{zm}_s{s}.json").read_text(encoding="utf-8"))["params"], dtype=np.float64) for s in range(n_seeds)]
        entries.append((f"ZeroShot_T1_{short_map[zm]}", "zeroshot", sp.kind_id, sp.n_params, plist))
    for rm in RETRAIN_MODELS:
        sp = CONTROLLER_SPECS[rm]
        recs = sorted(recs_by_m[rm], key=lambda x: x["seed_idx"])
        plist = [np.array(r["params"], dtype=np.float64) for r in recs]
        entries.append((f"T2_Retrain_{short_map[rm]}", "retrain", sp.kind_id, sp.n_params, plist))

    print("\nBuilding locked Track 2 held-out test suites (General=60, LongNoise=40, Reactivation=40)...", flush=True)
    t2_gen = _build_t2_split(70000, 60, "t2_test_gen", "random_markov", rho)
    t2_ln = _build_t2_split(71000, 40, "t2_test_ln", "long_noise", rho)
    t2_re = _build_t2_split(72000, 40, "t2_test_re", "reactivation", rho)

    suites_out: Dict[str, Any] = {}
    mse_by_s, acc_by_s = {}, {}
    for sname, eps in [("T2_UnseenGeneral", t2_gen), ("T2_LongNoise", t2_ln), ("T2_Reactivation", t2_re)]:
        su, mm, am, _ = eval_t2_suite(eps, entries, rho)
        suites_out[sname] = su
        mse_by_s[sname] = mm
        acc_by_s[sname] = am

    # Key Confirmatory Comparisons on T2_UnseenGeneral (separating Zero-Shot vs Re-Trained!)
    gm = mse_by_s["T2_UnseenGeneral"]
    comp_pairs = [
        # Zero-Shot Transfer Comparisons (direct unmodified Track-1 parameters!)
        ("ZeroShot_A8_vs_B1_Fixed", "ZeroShot_T1_A8", "B1_FixedInterval"),
        ("ZeroShot_A8_vs_B2_OnlineRand", "ZeroShot_T1_A8", "B2_OnlineRandom"),
        ("ZeroShot_A8_vs_ZeroShot_A3", "ZeroShot_T1_A8", "ZeroShot_T1_A3_Linear"),
        ("ZeroShot_A8_vs_ZeroShot_A7", "ZeroShot_T1_A8", "ZeroShot_T1_A7_GAM"),
        ("ZeroShot_A5_vs_B1_Fixed", "ZeroShot_T1_A5_NoBudget", "B1_FixedInterval"),
        ("ZeroShot_A8_vs_T2_Retrain_B4_LP", "ZeroShot_T1_A8", "T2_Retrain_B4_LP"),
        # Same-Architecture Re-Trained Comparisons (structural reusability!)
        ("T2_A8_vs_B1_Fixed", "T2_Retrain_A8", "B1_FixedInterval"),
        ("T2_A8_vs_PostHoc_MatchedRand", "T2_Retrain_A8", "PostHoc_MatchedRandom"),
        ("T2_A8_vs_T2_B3_Surp", "T2_Retrain_A8", "T2_Retrain_B3_Surp"),
        ("T2_A8_vs_T2_B4_LP", "T2_Retrain_A8", "T2_Retrain_B4_LP"),
        ("T2_A8_vs_T2_B5_HistVar", "T2_Retrain_A8", "T2_Retrain_B5_HistVar"),
        ("T2_A8_vs_T2_A4_BudTime", "T2_Retrain_A8", "T2_Retrain_A4_BudTime"),
        ("T2_A8_vs_T2_A3_Linear", "T2_Retrain_A8", "T2_Retrain_A3_Linear"),
        ("T2_A8_vs_T2_A7_GAM", "T2_Retrain_A8", "T2_Retrain_A7_GAM"),
        ("T2_A8_vs_T2_A2_NoFrust", "T2_Retrain_A8", "T2_Retrain_A2_NoFrust"),
        ("T2_A8_vs_ZeroShot_A8", "T2_Retrain_A8", "ZeroShot_T1_A8"),
        ("T2_A5_vs_T2_A7_GAM", "T2_Retrain_A5_NoBudget", "T2_Retrain_A7_GAM"),
        ("T2_A5_vs_T2_A2_NoFrust", "T2_Retrain_A5_NoBudget", "T2_Retrain_A2_NoFrust"),
    ]
    comps = {
        lbl: paired_stats_p3(gm[a], gm[b], higher_is_better=False, seed=304 + i)
        for i, (lbl, a, b) in enumerate(comp_pairs)
    }
    apply_holm(comps, "p_stream_wilcoxon")

    print(f"\n================ T2_UnseenGeneral (Discrete Recall, N=60, rho={rho:.2f}, S={n_seeds}) ================")
    print(f"{'Model':28s} | {'Group':>8s} | {'CleanMSE':>13s} | {'BitAcc%':>7s} | {'D_noise':>8s} | {'P(g|R)':>6s} | {'P(g|N)':>6s} | {'Bwd':>5s} | {'Adapt':>5s}")
    print("-" * 112)
    su = suites_out["T2_UnseenGeneral"]
    for m in sorted(su.keys(), key=lambda k: su[k]["clean_mse_mean"]):
        r = su[m]
        ad = r["adapt_rmst_mean"] if r["adapt_rmst_mean"] is not None else float("nan")
        print(
            f"{m:28s} | {r['group']:>8s} | {r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} | "
            f"{r['bit_acc_mean']*100:6.2f}% | {r['d_noise_mean']:+8.4f} | {r['p_g_clean']:6.3f} | {r['p_g_noise']:6.3f} | {r['bwd_calls_mean']:5.1f} | {ad:5.1f}"
        )

    print(f"\n--- KEY TRACK 2 COMPARISONS (rho={rho:.2f}) ---")
    for lbl, st in comps.items():
        print(
            f"  {lbl:34s}: gain={st['rel_gain_pct']:+6.2f}% CI=[{st['ci95_paired_crossed_pct'][0]:+.1f},{st['ci95_paired_crossed_pct'][1]:+.1f}] "
            f"| p_holm={st['p_stream_wilcoxon_holm']:.2e} | seeds={st['seed_wins']} (p_c={st['p_paired_crossed_upper']:.4f})"
        )

    out_payload = {
        "meta": {
            "carrier_version": CARRIER_VERSION,
            "track": "Track2_Discrete_Associative_Recall",
            "n_keys": N_KEYS,
            "dim": DIM,
            "rho": rho,
            "n_seeds": n_seeds,
            "cma_evals_per_seed": POPSIZE * N_GENS,
            "seed_ranges": {
                "t2_audit": "60000..61999",
                "t2_train": "62000..62999",
                "t2_val": "65000..65029",
                "t2_test_general": "70000..70059",
                "t2_test_longnoise": "71000..71039",
                "t2_test_reactivation": "72000..72039",
            },
            "total_wall_seconds": time.perf_counter() - t0,
        },
        "suites": suites_out,
        "comparisons_general": comps,
        "raw_general_clean_mse": {k: v.tolist() for k, v in gm.items()},
        "raw_general_bit_acc": {k: v.tolist() for k, v in acc_by_s["T2_UnseenGeneral"].items()},
    }
    res_path = out_dir / f"phase4b_track2_{tag}_results.json"
    res_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4B Track 2 results -> {res_path} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
