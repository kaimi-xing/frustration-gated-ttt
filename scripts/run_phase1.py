"""Phase 1 (+ Built-in Gate-Only H2 Ablations): Parallel Multi-Seed Timing & Interaction Benchmark.

Implements ALL locked specifications from PROTOCOL_v2.md + independent peer review (002 & 003):
  - Frozen Carrier v1.0 (dim=8, teacher_h=12, mem_h=32, ETA0=0.065, ALPHA0=5e-4, BETA0=0.45, CLIP=4.0)
  - Strictly disjoint seed ranges:
      * Train : 10,000 + seed*100 .. +23  (24 fresh random_markov streams per seed)
      * Val   : 20,000 .. 20,029          (30 shared random_markov streams for checkpoint selection)
      * OOD-General      : 30,000 .. 30,059 (60 locked random_markov streams - PRIMARY)
      * OOD-Reactivation : 31,000 .. 31,039 (40 locked R0->N_long->R1 streams - SHUTDOWN STRESS)
      * OOD-LongNoise    : 32,000 .. 32,039 (40 locked R0->N_long->R0_recur->R1 - RETENTION STRESS)
  - S = 8 independent training seeds for ALL 12 trainable models with IDENTICAL CMA-ES eval budget
    (4,320 candidate fitness evaluations per seed: 180 gens x pop 24; 2x90 restarts for n_params<=12).
  - Exact capacity matching: M_IRPN (92p) vs A7_AdditiveNonlinear (91p) vs A2_NoFrustration (91p)
    vs A5_NoBudget (91p) vs B5_HistoryVariance (92p) vs A1/A4/A6 (89-91p) vs A8 (11p) vs A3 (6p).
  - Post-hoc MatchedRandom (exact per-episode update count matching M_IRPN).
  - Common-Reference-Trajectory Counterfactual Clean-Utility VoL & Raw VoL AUROC/AUPRC.
  - Two-level statistical inference: Stream-level paired Wilcoxon + Holm-Bonferroni + 95% CI,
    Seed-level exact Wilcoxon (S=8, min p=0.0078), and Two-Way Crossed Cluster Bootstrap!

Usage:
  python run_phase1.py --rho 0.35 --seeds 8 --workers 10 [--art-dir <artifact_dir>]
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

import cma
import numpy as np
from scipy.stats import wilcoxon

from irpn_ttt.controllers import CONTROLLER_SPECS, eval_controller_logit_nb
from irpn_ttt.fast_rollout import (
    CARRIER_VERSION,
    DIM,
    TEACHER_H,
    PackedEpisode,
    collect_common_reference_vol_samples,
    pack_episode,
    run_batch_clean_mse_nb,
    run_episode_nb,
    run_matched_random_nb,
)
from irpn_ttt.tasks import generate_stream_episode

# Locked training protocol constants (identical across ALL trainable models)
N_TRAIN_STREAMS = 24
N_VAL_STREAMS = 30
POPSIZE = 24
N_GENS = 180          # Total fitness evals per seed = 24 * 180 = 4,320
VAL_EVERY = 15
L2_REG = 1e-4

TRAINABLE_MODELS = [
    "B3_SurpriseThresh",
    "B4_LearningProgress",
    "B5_HistoryVariance",
    "A4_BudgetTimeOnly",
    "A6_RemainingBudgetOnly",
    "A1_SurpriseFamily",
    "A2_NoFrustration",
    "A5_NoBudget",
    "A3_Linear",
    "A7_AdditiveNonlinear",
    "A8_ExplicitInteraction",
    "M_IRPN",
]

FIXED_MODELS = [
    "B0_Frozen",
    "B0_AllStep",
    "Ref_PhaseAware",
    "B1_FixedInterval",
    "B2_OnlineRandom",
]


def _build_split(seed_start: int, n: int, split: str, pattern: str, rho: float) -> List[PackedEpisode]:
    return [
        pack_episode(
            generate_stream_episode(seed=seed_start + i, split=split, pattern=pattern, dim=DIM, teacher_hidden=TEACHER_H),
            rhos=(rho,),
        )
        for i in range(n)
    ]


def train_one_model_seed(args: Tuple[str, int, float, str]) -> Dict[str, Any]:
    """Worker function: trains ONE (model, seed) pair with CMA-ES and selects Val-Best checkpoint."""
    model_name, seed_idx, rho, ckpt_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    ckpt_path = Path(ckpt_dir_str) / f"{model_name}_s{seed_idx}.json"
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    spec = CONTROLLER_SPECS[model_name]
    t0 = time.perf_counter()

    # Disjoint training batch for this seed + shared validation batch (zero test contact!)
    tr_eps = _build_split(10000 + seed_idx * 100, N_TRAIN_STREAMS, f"train_s{seed_idx}", "random_markov", rho)
    va_eps = _build_split(20000, N_VAL_STREAMS, "val", "random_markov", rho)

    # Low-dimensional models (n_params <= 12) get 2 independent restarts x 90 gens = exact same 4,320 evals!
    if spec.n_params <= 12:
        n_restarts = 2
        gens_per_restart = N_GENS // 2
    else:
        n_restarts = 1
        gens_per_restart = N_GENS

    best_val_mse = float("inf")
    best_params = np.zeros(spec.n_params, dtype=np.float64)
    best_train_mse = float("inf")
    rng_init = np.random.default_rng(70000 + seed_idx * 97 + spec.kind_id * 13)

    for r_idx in range(n_restarts):
        x0 = rng_init.normal(0.0, 0.08, size=spec.n_params)
        if model_name == "B3_SurpriseThresh":
            x0 = np.array([0.45, 0.25], dtype=np.float64) + rng_init.normal(0.0, 0.12, size=2)
        sigma0 = 0.55
        opts: Dict[str, Any] = {
            "popsize": POPSIZE,
            "seed": 50000 + seed_idx * 313 + spec.kind_id * 19 + r_idx * 7,
            "verbose": -9,
        }
        if spec.n_params >= 30:
            opts["CMA_diagonal"] = 30  # Fast diagonal warm-up before full covariance for 89-92D

        es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
        for gen in range(1, gens_per_restart + 1):
            xs = es.ask()
            fits = []
            for x in xs:
                tr_m = run_batch_clean_mse_nb(tr_eps, spec.kind_id, x, rho)
                fits.append(tr_m + L2_REG * float(np.mean(x * x)))
            es.tell(xs, fits)

            if (gen % VAL_EVERY == 0) or (gen == gens_per_restart):
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    v_m = run_batch_clean_mse_nb(va_eps, spec.kind_id, cand, rho)
                    if v_m < best_val_mse:
                        best_val_mse = float(v_m)
                        best_params = np.asarray(cand, dtype=np.float64).copy()
                        best_train_mse = float(run_batch_clean_mse_nb(tr_eps, spec.kind_id, cand, rho))

    elapsed = time.perf_counter() - t0
    record = {
        "model": model_name,
        "seed_idx": seed_idx,
        "rho": rho,
        "n_params": spec.n_params,
        "best_val_mse": best_val_mse,
        "best_train_mse": best_train_mse,
        "elapsed_sec": elapsed,
        "params": best_params.tolist(),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(record, f)
    tmp_path.replace(ckpt_path)
    return record


# -----------------------------------------------------------------------------
# Statistical Helpers (ROC-AUC, PR-AUC, Paired Bootstrap, Two-Way Crossed Bootstrap, Holm)
# -----------------------------------------------------------------------------
def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Fast rank-based exact Mann-Whitney U AUC (handles large arrays effortlessly!)
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = y_score[order]
    n = len(y_score)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return float(n_pos / max(1, len(y_true)))
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    prec = tp / np.arange(1, len(yt) + 1, dtype=np.float64)
    return float(np.sum(prec[yt == 1]) / n_pos)


def paired_comparison_stats(
    mat_a: np.ndarray,  # shape (S_a, N) — method A (lower is better!)
    mat_b: np.ndarray,  # shape (S_b, N) — baseline B
    seed: int = 42,
) -> Dict[str, Any]:
    """Two-level paired comparison: Stream-level (N streams) + Seed-level + Two-Way Crossed Bootstrap."""
    rng = np.random.default_rng(seed)
    # Stream-level paired vectors (averaged over training seeds per stream)
    sa = mat_a.mean(axis=0)  # (N,)
    sb = mat_b.mean(axis=0)  # (N,)
    diff_stream = sb - sa    # positive => A is better (lower MSE) than B!
    rel_gain_pct = float((sb.mean() - sa.mean()) / max(1e-12, sb.mean()) * 100.0)

    if np.allclose(diff_stream, 0.0):
        p_stream = 1.0
    else:
        _, p_stream = wilcoxon(sa, sb)
        p_stream = float(p_stream)

    # 10,000 paired stream-level bootstrap 95% CI on relative gain (%)
    N = len(sa)
    idx_b = rng.integers(0, N, size=(10000, N))
    sa_b = sa[idx_b].mean(axis=1)
    sb_b = sb[idx_b].mean(axis=1)
    gains_b = (sb_b - sa_b) / np.maximum(1e-12, sb_b) * 100.0
    ci_stream_lo, ci_stream_hi = float(np.percentile(gains_b, 2.5)), float(np.percentile(gains_b, 97.5))

    # Seed-level exact Wilcoxon (when both A and B have S>=5 seeds; or A's S seeds vs fixed B scalar!)
    seed_means_a = mat_a.mean(axis=1)  # (S_a,)
    if mat_b.shape[0] == mat_a.shape[0] and mat_a.shape[0] > 1:
        seed_means_b = mat_b.mean(axis=1)
        seed_diffs = seed_means_b - seed_means_a
        wins_seed = int(np.sum(seed_diffs > 0))
        _, p_seed = wilcoxon(seed_means_a, seed_means_b) if not np.allclose(seed_diffs, 0.0) else (0, 1.0)
        p_seed = float(p_seed)
    elif mat_a.shape[0] > 1:
        b_const = float(mat_b.mean())
        seed_diffs = b_const - seed_means_a
        wins_seed = int(np.sum(seed_diffs > 0))
        _, p_seed = wilcoxon(seed_diffs) if not np.allclose(seed_diffs, 0.0) else (0, 1.0)
        p_seed = float(p_seed)
    else:
        wins_seed = int(rel_gain_pct > 0)
        p_seed = p_stream

    # Two-Way Crossed Cluster Bootstrap (simultaneously resampling seeds AND streams!)
    S_a, S_b = mat_a.shape[0], mat_b.shape[0]
    crossed_gains = np.empty(4000, dtype=np.float64)
    for bi in range(4000):
        st_idx = rng.integers(0, N, size=N)
        ia = rng.integers(0, S_a, size=S_a)
        ib = rng.integers(0, S_b, size=S_b)
        ma = float(mat_a[np.ix_(ia, st_idx)].mean())
        mb = float(mat_b[np.ix_(ib, st_idx)].mean())
        crossed_gains[bi] = (mb - ma) / max(1e-12, mb) * 100.0
    ci_cross_lo = float(np.percentile(crossed_gains, 2.5))
    ci_cross_hi = float(np.percentile(crossed_gains, 97.5))
    # Two-sided bootstrap p-value around 0
    p_crossed = float(2.0 * min(np.mean(crossed_gains <= 0.0), np.mean(crossed_gains >= 0.0)))

    return {
        "mean_a": float(sa.mean()),
        "mean_b": float(sb.mean()),
        "rel_gain_pct": rel_gain_pct,
        "p_stream_wilcoxon": p_stream,
        "ci95_stream_pct": [ci_stream_lo, ci_stream_hi],
        "seed_wins": f"{wins_seed}/{S_a}",
        "p_seed_wilcoxon": p_seed,
        "ci95_crossed_pct": [ci_cross_lo, ci_cross_hi],
        "p_crossed_boot": p_crossed,
    }


def apply_holm_bonferroni(comps: Dict[str, Dict[str, Any]], key: str = "p_stream_wilcoxon") -> None:
    names = list(comps.keys())
    pvals = [comps[n][key] for n in names]
    order = np.argsort(pvals)
    m = len(names)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, adj)
        comps[names[idx]][f"{key}_holm"] = float(running_max)


def evaluate_suite(
    suite_name: str,
    episodes: List[PackedEpisode],
    trained_params: Dict[str, List[np.ndarray]],
    rho: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate ALL 17 models + PostHoc_MatchedRandom on one locked OOD test suite."""
    N = len(episodes)
    summary: Dict[str, Any] = {}
    mse_mats: Dict[str, np.ndarray] = {}

    all_model_names = FIXED_MODELS + TRAINABLE_MODELS
    mirpn_bwd_mat: Optional[np.ndarray] = None

    for m_name in all_model_names:
        spec = CONTROLLER_SPECS[m_name]
        param_list = trained_params[m_name] if spec.trainable else [np.zeros(1, dtype=np.float64)]
        S = len(param_list)

        clean_mat = np.zeros((S, N), dtype=np.float64)
        bwd_mat = np.zeros((S, N), dtype=np.int32)
        d_noise_all, pre_n_all, post_n_all = [], [], []
        pg_c_all, pg_n_all = [], []
        adapt_rmst_all, adapt_rate_all, react_all = [], [], []

        for si, p_vec in enumerate(param_list):
            for ei, ep in enumerate(episodes):
                r = run_episode_nb(ep, spec.kind_id, p_vec, rho=rho, compute_probes=True, record_traces=False)
                clean_mat[si, ei] = r["clean_mse"]
                bwd_mat[si, ei] = r["bwd_calls"]
                pg_c_all.append(r["p_g_clean"])
                if r["p_g_noise"] is not None:
                    pg_n_all.append(r["p_g_noise"])
                if r["d_noise"] is not None:
                    d_noise_all.append(r["d_noise"])
                    pre_n_all.append(r["pre_noise_mse"])
                    post_n_all.append(r["post_noise_mse"])
                if r["adapt_rmst"] is not None:
                    adapt_rmst_all.append(r["adapt_rmst"])
                    adapt_rate_all.append(r["adapt_rate"])
                if r["react_mse"] is not None:
                    react_all.append(r["react_mse"])

        if m_name == "M_IRPN":
            mirpn_bwd_mat = bwd_mat.copy()

        mse_mats[m_name] = clean_mat
        seed_means = clean_mat.mean(axis=1)
        summary[m_name] = {
            "group": spec.group,
            "n_params": spec.n_params,
            "n_seeds": S,
            "clean_mse_mean": float(clean_mat.mean()),
            "clean_mse_seed_std": float(seed_means.std(ddof=1)) if S > 1 else 0.0,
            "clean_mse_stream_se": float(clean_mat.mean(axis=0).std(ddof=1) / np.sqrt(N)),
            "d_noise_mean": float(np.mean(d_noise_all)) if d_noise_all else 0.0,
            "pre_noise_probe_mse": float(np.mean(pre_n_all)) if pre_n_all else 0.0,
            "post_noise_probe_mse": float(np.mean(post_n_all)) if post_n_all else 0.0,
            "p_g_clean": float(np.mean(pg_c_all)),
            "p_g_noise": float(np.mean(pg_n_all)) if pg_n_all else 0.0,
            "bwd_calls_mean": float(bwd_mat.mean()),
            "adapt_rmst_mean": float(np.mean(adapt_rmst_all)) if adapt_rmst_all else None,
            "adapt_reach_rate": float(np.mean(adapt_rate_all)) if adapt_rate_all else None,
            "react_mse_mean": float(np.mean(react_all)) if react_all else None,
            "seed_clean_mses": [float(v) for v in seed_means],
        }

    # Post-Hoc MatchedRandom: exact per-episode update count matching M_IRPN (3 draws averaged per cell)
    assert mirpn_bwd_mat is not None
    S_m = mirpn_bwd_mat.shape[0]
    mr_mat = np.zeros((S_m, N), dtype=np.float64)
    mr_dnoise, mr_pgc, mr_pgn, mr_bwd = [], [], [], []
    for si in range(S_m):
        for ei, ep in enumerate(episodes):
            u_target = int(mirpn_bwd_mat[si, ei])
            cm_draws = []
            for d_i in range(3):
                rm = run_matched_random_nb(ep, target_updates=u_target, rho=rho, seed=si * 10 + d_i)
                cm_draws.append(rm["clean_mse"])
                if d_i == 0:
                    mr_bwd.append(rm["bwd_calls"])
                    mr_pgc.append(rm["p_g_clean"])
                    if rm["p_g_noise"] is not None:
                        mr_pgn.append(rm["p_g_noise"])
                    if rm["d_noise"] is not None:
                        mr_dnoise.append(rm["d_noise"])
            mr_mat[si, ei] = float(np.mean(cm_draws))

    mse_mats["PostHoc_MatchedRandom"] = mr_mat
    summary["PostHoc_MatchedRandom"] = {
        "group": "posthoc",
        "n_params": 0,
        "n_seeds": S_m,
        "clean_mse_mean": float(mr_mat.mean()),
        "clean_mse_seed_std": float(mr_mat.mean(axis=1).std(ddof=1)) if S_m > 1 else 0.0,
        "clean_mse_stream_se": float(mr_mat.mean(axis=0).std(ddof=1) / np.sqrt(N)),
        "d_noise_mean": float(np.mean(mr_dnoise)) if mr_dnoise else 0.0,
        "pre_noise_probe_mse": 0.0,
        "post_noise_probe_mse": 0.0,
        "p_g_clean": float(np.mean(mr_pgc)),
        "p_g_noise": float(np.mean(mr_pgn)) if mr_pgn else 0.0,
        "bwd_calls_mean": float(np.mean(mr_bwd)),
        "adapt_rmst_mean": None,
        "adapt_reach_rate": None,
        "react_mse_mean": None,
        "seed_clean_mses": [float(v) for v in mr_mat.mean(axis=1)],
    }

    return summary, mse_mats


def evaluate_common_vol_alignment(
    episodes: List[PackedEpisode],
    trained_params: Dict[str, List[np.ndarray]],
    rho: float,
) -> Dict[str, Any]:
    """Score ALL learned controllers on IDENTICAL common-trajectory states for Clean-Utility VoL & Raw VoL."""
    feats, v_clean, v_raw, is_n = collect_common_reference_vol_samples(episodes[:30], rho=rho, h=16, stride_sample=4)
    valid_clean = ~np.isnan(v_clean)
    y_clean_pos = (v_clean[valid_clean] > 0.002).astype(np.int32)
    y_raw_pos = (v_raw > 0.002).astype(np.int32)
    y_is_clean = (is_n == 0).astype(np.int32)

    out: Dict[str, Any] = {
        "n_total_samples": int(len(feats)),
        "n_valid_clean_vol": int(np.sum(valid_clean)),
        "pos_rate_clean_vol": float(np.mean(y_clean_pos)),
        "pos_rate_raw_vol": float(np.mean(y_raw_pos)),
        "models": {},
    }

    for m_name in TRAINABLE_MODELS:
        spec = CONTROLLER_SPECS[m_name]
        auroc_c_list, auprc_c_list, auroc_r_list, auroc_cln_vs_n_list = [], [], [], []
        for p_vec in trained_params[m_name]:
            p_arr = np.ascontiguousarray(p_vec, dtype=np.float64)
            scores = np.array(
                [eval_controller_logit_nb(spec.kind_id, p_arr, feats[i]) for i in range(len(feats))],
                dtype=np.float64,
            )
            auroc_c_list.append(compute_roc_auc(y_clean_pos, scores[valid_clean]))
            auprc_c_list.append(compute_pr_auc(y_clean_pos, scores[valid_clean]))
            auroc_r_list.append(compute_roc_auc(y_raw_pos, scores))
            auroc_cln_vs_n_list.append(compute_roc_auc(y_is_clean, scores))

        out["models"][m_name] = {
            "clean_vol_auroc_mean": float(np.mean(auroc_c_list)),
            "clean_vol_auroc_std": float(np.std(auroc_c_list, ddof=1)) if len(auroc_c_list) > 1 else 0.0,
            "clean_vol_auprc_mean": float(np.mean(auprc_c_list)),
            "raw_vol_auroc_mean": float(np.mean(auroc_r_list)),
            "clean_vs_noise_auroc_mean": float(np.mean(auroc_cln_vs_n_list)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    rho = float(args.rho)
    n_seeds = int(args.seeds)
    workers = int(args.workers)
    rho_tag = f"rho{int(round(rho * 100)):02d}"
    ckpt_dir = ROOT / "results" / f"checkpoints_{rho_tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    print(f"=== IRPN-TTT Phase 1 Gate-Only Benchmark | {CARRIER_VERSION} | rho={rho:.2f} | S={n_seeds} seeds | workers={workers} ===", flush=True)

    # Warm up Numba JIT cache once in parent before spawning workers
    _warm = _build_split(10000, 1, "warm", "random_markov", rho)
    for m_name in TRAINABLE_MODELS:
        sp = CONTROLLER_SPECS[m_name]
        run_episode_nb(_warm[0], sp.kind_id, np.zeros(sp.n_params), rho=rho, compute_probes=True, record_traces=False)
    print(f"Numba JIT cache ready ({time.perf_counter()-t_global:.1f}s). Launching {len(TRAINABLE_MODELS)*n_seeds} parallel training jobs...", flush=True)

    # Build all (model, seed) tasks
    jobs = [(m_name, s_idx, rho, str(ckpt_dir)) for m_name in TRAINABLE_MODELS for s_idx in range(n_seeds)]
    trained_records: Dict[str, List[Dict[str, Any]]] = {m: [] for m in TRAINABLE_MODELS}
    done_cnt = 0

    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(train_one_model_seed, jobs):
            trained_records[rec["model"]].append(rec)
            done_cnt += 1
            if done_cnt % 8 == 0 or done_cnt == len(jobs):
                print(
                    f"  Progress: {done_cnt:3d}/{len(jobs)} | latest={rec['model']:23s} s{rec['seed_idx']} "
                    f"val={rec['best_val_mse']:.4f} ({rec['elapsed_sec']:.1f}s) | wall={time.perf_counter()-t_global:.0f}s",
                    flush=True,
                )

    # Sort each model's seeds cleanly 0..S-1
    trained_params: Dict[str, List[np.ndarray]] = {}
    val_summary: Dict[str, Any] = {}
    for m in TRAINABLE_MODELS:
        recs = sorted(trained_records[m], key=lambda r: r["seed_idx"])
        trained_params[m] = [np.array(r["params"], dtype=np.float64) for r in recs]
        val_summary[m] = {
            "val_mse_mean": float(np.mean([r["best_val_mse"] for r in recs])),
            "val_mse_std": float(np.std([r["best_val_mse"] for r in recs], ddof=1)) if len(recs) > 1 else 0.0,
            "train_mse_mean": float(np.mean([r["best_train_mse"] for r in recs])),
        }

    # Build locked held-out OOD test suites (TOUCHED ONCE!)
    print("\nBuilding locked OOD test suites (General=60, Reactivation=40, LongNoise=40)...", flush=True)
    ood_general = _build_split(30000, 60, "ood_general", "random_markov", rho)
    ood_react = _build_split(31000, 40, "ood_reactivation", "reactivation", rho)
    ood_longn = _build_split(32000, 40, "ood_longnoise", "long_noise", rho)

    suites_out: Dict[str, Any] = {}
    mats_by_suite: Dict[str, Dict[str, np.ndarray]] = {}
    for s_name, s_eps in [("OOD_General", ood_general), ("OOD_Reactivation", ood_react), ("OOD_LongNoise", ood_longn)]:
        summ, mats = evaluate_suite(s_name, s_eps, trained_params, rho)
        suites_out[s_name] = summ
        mats_by_suite[s_name] = mats

    # Confirmatory & Diagnostic Paired Statistical Tests on PRIMARY OOD_General
    gen_mats = mats_by_suite["OOD_General"]
    h1_competitors = [
        "B1_FixedInterval", "B2_OnlineRandom", "B3_SurpriseThresh",
        "B4_LearningProgress", "B5_HistoryVariance", "A4_BudgetTimeOnly",
        "A6_RemainingBudgetOnly", "PostHoc_MatchedRandom",
    ]
    h1_comps = {
        comp: paired_comparison_stats(gen_mats["M_IRPN"], gen_mats[comp], seed=100 + i)
        for i, comp in enumerate(h1_competitors)
    }
    apply_holm_bonferroni(h1_comps, "p_stream_wilcoxon")

    h2_pairs = {
        "M_IRPN_vs_A7_AdditiveGAM": ("M_IRPN", "A7_AdditiveNonlinear"),
        "M_IRPN_vs_A2_NoFrustration": ("M_IRPN", "A2_NoFrustration"),
        "M_IRPN_vs_A1_SurpriseFamily": ("M_IRPN", "A1_SurpriseFamily"),
        "M_IRPN_vs_A3_Linear": ("M_IRPN", "A3_Linear"),
        "M_IRPN_vs_A8_ExplicitInteraction": ("M_IRPN", "A8_ExplicitInteraction"),
        "M_IRPN_vs_A5_NoBudget": ("M_IRPN", "A5_NoBudget"),
        "A8_ExplicitInteraction_vs_A3_Linear": ("A8_ExplicitInteraction", "A3_Linear"),
        "A7_AdditiveGAM_vs_A3_Linear": ("A7_AdditiveNonlinear", "A3_Linear"),
        "A5_NoBudget_vs_B1_FixedInterval": ("A5_NoBudget", "B1_FixedInterval"),
        "A5_NoBudget_vs_B4_LearningProgress": ("A5_NoBudget", "B4_LearningProgress"),
    }
    h2_comps = {
        label: paired_comparison_stats(gen_mats[a], gen_mats[b], seed=200 + i)
        for i, (label, (a, b)) in enumerate(h2_pairs.items())
    }
    apply_holm_bonferroni(h2_comps, "p_stream_wilcoxon")

    # Stress-suite key comparisons (Reactivation & LongNoise)
    stress_comps = {
        "Reactivation_M_IRPN_vs_B1_Fixed": paired_comparison_stats(mats_by_suite["OOD_Reactivation"]["M_IRPN"], mats_by_suite["OOD_Reactivation"]["B1_FixedInterval"], seed=301),
        "Reactivation_M_IRPN_vs_B4_LP": paired_comparison_stats(mats_by_suite["OOD_Reactivation"]["M_IRPN"], mats_by_suite["OOD_Reactivation"]["B4_LearningProgress"], seed=302),
        "Reactivation_M_IRPN_vs_A7_GAM": paired_comparison_stats(mats_by_suite["OOD_Reactivation"]["M_IRPN"], mats_by_suite["OOD_Reactivation"]["A7_AdditiveNonlinear"], seed=303),
        "Reactivation_M_IRPN_vs_A2_NoFrust": paired_comparison_stats(mats_by_suite["OOD_Reactivation"]["M_IRPN"], mats_by_suite["OOD_Reactivation"]["A2_NoFrustration"], seed=304),
        "LongNoise_M_IRPN_vs_B1_Fixed": paired_comparison_stats(mats_by_suite["OOD_LongNoise"]["M_IRPN"], mats_by_suite["OOD_LongNoise"]["B1_FixedInterval"], seed=305),
        "LongNoise_M_IRPN_vs_B4_LP": paired_comparison_stats(mats_by_suite["OOD_LongNoise"]["M_IRPN"], mats_by_suite["OOD_LongNoise"]["B4_LearningProgress"], seed=306),
        "LongNoise_M_IRPN_vs_A7_GAM": paired_comparison_stats(mats_by_suite["OOD_LongNoise"]["M_IRPN"], mats_by_suite["OOD_LongNoise"]["A7_AdditiveNonlinear"], seed=307),
        "LongNoise_M_IRPN_vs_A2_NoFrust": paired_comparison_stats(mats_by_suite["OOD_LongNoise"]["M_IRPN"], mats_by_suite["OOD_LongNoise"]["A2_NoFrustration"], seed=308),
    }

    # Common-Reference-Trajectory Counterfactual Clean-Utility VoL AUROC / AUPRC
    print("Computing Common-Reference-Trajectory Clean-Utility VoL AUROC/AUPRC...", flush=True)
    vol_audit = evaluate_common_vol_alignment(ood_general, trained_params, rho=rho)

    # Print clean summary table for OOD-General
    print(f"\n================ OOD-General (N=60, rho={rho:.2f}, S={n_seeds} seeds) ================")
    print(f"{'Model':25s} | {'Params':>6s} | {'CleanMSE':>14s} | {'D_noise':>8s} | {'P(g|R)':>6s} | {'P(g|N)':>6s} | {'Bwd':>5s} | {'Adapt':>6s} | {'VoL_AUC':>7s}")
    print("-" * 104)
    gen_s = suites_out["OOD_General"]
    ordered = sorted(gen_s.keys(), key=lambda k: gen_s[k]["clean_mse_mean"])
    for m in ordered:
        r = gen_s[m]
        v_auc = vol_audit["models"][m]["clean_vol_auroc_mean"] if m in vol_audit["models"] else float("nan")
        ad = r["adapt_rmst_mean"] if r["adapt_rmst_mean"] is not None else float("nan")
        print(
            f"{m:25s} | {r['n_params']:6d} | {r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} | "
            f"{r['d_noise_mean']:+8.4f} | {r['p_g_clean']:6.3f} | {r['p_g_noise']:6.3f} | "
            f"{r['bwd_calls_mean']:5.1f} | {ad:6.1f} | {v_auc:7.3f}"
        )

    print("\n--- H1 Key Confirmatory Comparisons (M_IRPN vs Timing Baselines on OOD-General) ---")
    for comp, st in h1_comps.items():
        print(
            f"  vs {comp:23s}: gain={st['rel_gain_pct']:+6.2f}% | stream_CI={st['ci95_stream_pct'][0]:+.2f}%..{st['ci95_stream_pct'][1]:+.2f}% "
            f"| p_holm={st['p_stream_wilcoxon_holm']:.2e} | seeds={st['seed_wins']} (p_seed={st['p_seed_wilcoxon']:.4f}) | crossed_p={st['p_crossed_boot']:.4f}"
        )

    print("\n--- H2 Mechanism & Interaction Ablations (OOD-General) ---")
    for lbl, st in h2_comps.items():
        print(
            f"  {lbl:36s}: gain={st['rel_gain_pct']:+6.2f}% | stream_CI={st['ci95_stream_pct'][0]:+.2f}%..{st['ci95_stream_pct'][1]:+.2f}% "
            f"| p_holm={st['p_stream_wilcoxon_holm']:.2e} | seeds={st['seed_wins']} (p_seed={st['p_seed_wilcoxon']:.4f}) | crossed_p={st['p_crossed_boot']:.4f}"
        )

    # Save complete structured JSON
    final_out = {
        "meta": {
            "carrier_version": CARRIER_VERSION,
            "rho": rho,
            "n_seeds": n_seeds,
            "n_train_streams_per_seed": N_TRAIN_STREAMS,
            "n_val_streams": N_VAL_STREAMS,
            "cma_evals_per_seed": POPSIZE * N_GENS,
            "seed_ranges": {
                "phase0_unused": "0..5999",
                "train": "10000..19999",
                "val": "20000..29999",
                "ood_general": "30000..30059",
                "ood_reactivation": "31000..31039",
                "ood_longnoise": "32000..32039",
            },
            "total_wall_seconds": time.perf_counter() - t_global,
        },
        "validation_summary": val_summary,
        "ood_suites": suites_out,
        "h1_comparisons": h1_comps,
        "h2_comparisons": h2_comps,
        "stress_comparisons": stress_comps,
        "common_vol_audit": vol_audit,
        # Save exact per-stream matrices (averaged over seeds) & per-seed matrices for full reproducibility!
        "raw_ood_general_mats": {k: v.tolist() for k, v in gen_mats.items()},
    }
    out_path = ROOT / "results" / f"phase1_{rho_tag}_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)
    print(f"\nSaved full Phase 1 results -> {out_path} (total wall time: {time.perf_counter()-t_global:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
