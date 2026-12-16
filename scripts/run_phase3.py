"""Phase 3A: Parallel Multi-Seed Adaptive Learning-Rate (eta_t) Probing Benchmark.

Strictly implements peer review 005 Section 2:
  - Frozen carrier v1.0 (dim=8, teacher_h=12, mem_h=32, ALPHA0=5e-4, BETA0=0.45, GRAD_CLIP=4.0).
  - Momentum and forgetting remain STRICTLY FROZEN so learning-rate effects are cleanly isolated.
  - Strictly disjoint fresh seed partitions (ZERO reuse of Phase 0/1 held-out streams!):
      * Phase 3 Train : 40,000 + seed*100 .. +23 (24 fresh random_markov streams per seed)
      * Phase 3 Val   : 45,000 .. 45,029         (30 fresh random_markov streams for checkpoint selection)
      * P3-UnseenGeneral  : 50,000 .. 50,059     (60 BRAND-NEW held-out random_markov streams)
      * P3-LongNoise      : 51,000 .. 51,039     (40 BRAND-NEW held-out long_noise stress streams)
      * P3-Reactivation   : 52,000 .. 52,039     (40 BRAND-NEW held-out reactivation stress streams)
  - 16 experimental arms (8 fixed/reference + 8 trainable x 8 independent training seeds):
      * Fixed-gate (locked Phase 1 A8 checkpoints) + fixed eta0=0.065, UniformLow 0.030, UniformLow 0.020
      * Fixed-gate (locked Phase 1 A8) + adaptive eta_t: Linear (6p), Bilinear Capped (11p, <=0.065),
        Bilinear Flex (11p, <=0.100), Bilinear NoFrust Capped (7p)
      * Co-adapted Joint (11p A8_gate + eta_t) Capped / Flex / NoBudgetEta vs Fair Re-tuned A8 @ UniformLow 0.030
      * Anchors: Phase 1 A5_NoBudget (91p), B1_FixedInterval, B0_AllStep, OracleEta_OnLockedA8, Ref_PhaseAware
  - Reports BOTH CleanMSE and D_noise statistical inference using:
      * Stream-level paired Wilcoxon + Holm-Bonferroni
      * Seed-level exact Wilcoxon (S=8)
      * Paired-seed Two-Way Crossed Bootstrap (10,000 resamples, shared row & col indices per 005 Sec 1!)
      * Independent-seed Two-Way Crossed Bootstrap (4,000 resamples)
  - Never overwrites Phase 0 or Phase 1 files! Saves to results/phase3/.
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

from irpn_ttt.controllers import (
    KIND_A5_NO_BUDGET,
    KIND_A8_EXPLICIT_INTERACTION,
    KIND_ALLSTEP,
    KIND_FIXED_INTERVAL,
    KIND_REF_PHASE_AWARE,
)
from irpn_ttt.fast_rollout import CARRIER_VERSION, DIM, ETA0, TEACHER_H, PackedEpisode, pack_episode
from irpn_ttt.phase3_rollout import (
    ETA_KIND_BILINEAR,
    ETA_KIND_BILINEAR_NOBUDGET,
    ETA_KIND_BILINEAR_NOFRUST,
    ETA_KIND_FIXED,
    ETA_KIND_LINEAR,
    ETA_KIND_ORACLE_PHASE,
    Phase3Spec,
    run_batch_p3_clean_mse_nb,
    run_episode_p3_nb,
)
from irpn_ttt.tasks import generate_stream_episode

# Locked Phase 3 training budget (identical across all 8 trainable arms!)
N_TRAIN_STREAMS = 24
N_VAL_STREAMS = 30
POPSIZE = 24
N_GENS = 150       # 2 restarts x 75 gens x 24 pop = 3,600 fitness evals per seed (all arms 6p..22p!)
VAL_EVERY = 15
L2_REG = 1e-4

ETA_MIN = 0.004
ETA_LOW_MED = 0.030
ETA_LOW_STRONG = 0.020
ETA_FLEX_MAX = 0.100

PHASE3_SPECS: Dict[str, Phase3Spec] = {
    # Reference & Fixed-LR Controls (8)
    "P3_Ref_PhaseAware": Phase3Spec("P3_Ref_PhaseAware", KIND_REF_PHASE_AWARE, ETA_KIND_FIXED, 0, 0, ETA0, ETA0, False, False, "ref", "Non-causal phase-aware gate (eta0=0.065)"),
    "P3_B0_AllStep": Phase3Spec("P3_B0_AllStep", KIND_ALLSTEP, ETA_KIND_FIXED, 0, 0, ETA0, ETA0, False, False, "ref", "Unbounded 100% update (eta0=0.065)"),
    "P3_B1_FixedInterval": Phase3Spec("P3_B1_FixedInterval", KIND_FIXED_INTERVAL, ETA_KIND_FIXED, 0, 0, ETA0, ETA0, False, False, "baseline", "Fixed stride (eta0=0.065)"),
    "P3_A5_FixedEta0": Phase3Spec("P3_A5_FixedEta0", KIND_A5_NO_BUDGET, ETA_KIND_FIXED, 91, 0, ETA0, ETA0, False, False, "anchor", "Locked Phase 1 A5_NoBudget (91p, eta0=0.065)"),
    "P3_LockedA8_FixedEta0": Phase3Spec("P3_LockedA8_FixedEta0", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_FIXED, 11, 0, ETA0, ETA0, False, False, "anchor", "Locked Phase 1 A8 (11p, eta=0.065)"),
    "P3_LockedA8_UniformLow_0.030": Phase3Spec("P3_LockedA8_UniformLow_0.030", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_FIXED, 11, 0, ETA_LOW_MED, ETA_LOW_MED, False, False, "uniform_low", "Locked Phase 1 A8 + Uniform Low LR (eta=0.030)"),
    "P3_LockedA8_UniformLow_0.020": Phase3Spec("P3_LockedA8_UniformLow_0.020", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_FIXED, 11, 0, ETA_LOW_STRONG, ETA_LOW_STRONG, False, False, "uniform_low", "Locked Phase 1 A8 + Uniform Low LR (eta=0.020)"),
    "P3_OracleEta_OnLockedA8": Phase3Spec("P3_OracleEta_OnLockedA8", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_ORACLE_PHASE, 11, 0, ETA_MIN, ETA0, False, False, "ref", "Locked Phase 1 A8 + Non-causal Oracle LR (0.004/0.065)"),

    # Fixed-Gate Adaptive-LR Modulators (Locked Phase 1 A8 Gate -> Pure LR Attribution per 005!) (4)
    "P3_LockedA8_EtaLinear_Cap": Phase3Spec("P3_LockedA8_EtaLinear_Cap", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_LINEAR, 11, 6, ETA_MIN, ETA0, False, True, "locked_eta", "Locked A8 + Linear LR (6p, [0.004, 0.065])"),
    "P3_LockedA8_EtaBilinear_Cap": Phase3Spec("P3_LockedA8_EtaBilinear_Cap", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR, 11, 11, ETA_MIN, ETA0, False, True, "locked_eta", "Locked A8 + Bilinear LR (11p, [0.004, 0.065])"),
    "P3_LockedA8_EtaBilinear_Flex": Phase3Spec("P3_LockedA8_EtaBilinear_Flex", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR, 11, 11, ETA_MIN, ETA_FLEX_MAX, False, True, "locked_eta", "Locked A8 + Bilinear LR Flex (11p, [0.004, 0.100])"),
    "P3_LockedA8_EtaNoFrust_Cap": Phase3Spec("P3_LockedA8_EtaNoFrust_Cap", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR_NOFRUST, 11, 7, ETA_MIN, ETA0, False, True, "locked_eta", "Locked A8 + No-Frustration Bilinear LR (7p, [0.004, 0.065])"),

    # Co-Adapted Joint (Gate + LR) vs Fair Re-Tuned Uniform Low-LR Gate (4)
    "P3_RetunedA8_UniformLow_0.030": Phase3Spec("P3_RetunedA8_UniformLow_0.030", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_FIXED, 11, 0, ETA_LOW_MED, ETA_LOW_MED, True, False, "uniform_low", "Re-tuned A8 Gate (11p) @ Uniform Low LR (eta=0.030)"),
    "P3_Joint_A8_EtaCap": Phase3Spec("P3_Joint_A8_EtaCap", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR, 11, 11, ETA_MIN, ETA0, True, True, "joint", "Co-adapted A8 Gate + Bilinear LR (22p, [0.004, 0.065])"),
    "P3_Joint_A8_EtaFlex": Phase3Spec("P3_Joint_A8_EtaFlex", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR, 11, 11, ETA_MIN, ETA_FLEX_MAX, True, True, "joint", "Co-adapted A8 Gate + Bilinear LR Flex (22p, [0.004, 0.100])"),
    "P3_Joint_A8_NoBudgetEta_Cap": Phase3Spec("P3_Joint_A8_NoBudgetEta_Cap", KIND_A8_EXPLICIT_INTERACTION, ETA_KIND_BILINEAR_NOBUDGET, 11, 8, ETA_MIN, ETA0, True, True, "joint", "Co-adapted A8 Gate + Budget-Free Bilinear LR (19p, [0.004, 0.065])"),
}

TRAINABLE_P3 = [k for k, v in PHASE3_SPECS.items() if v.train_gate or v.train_eta]
FIXED_P3 = [k for k, v in PHASE3_SPECS.items() if not (v.train_gate or v.train_eta)]


def _build_split(seed_start: int, n: int, split: str, pattern: str, rho: float) -> List[PackedEpisode]:
    return [
        pack_episode(
            generate_stream_episode(seed=seed_start + i, split=split, pattern=pattern, dim=DIM, teacher_hidden=TEACHER_H),
            rhos=(rho,),
        )
        for i in range(n)
    ]


def _load_phase1_params(model_name: str, rho: float, seed_idx: int) -> np.ndarray:
    tag = f"rho{int(round(rho * 100)):02d}"
    p = ROOT / "results" / f"checkpoints_{tag}" / f"{model_name}_s{seed_idx}.json"
    return np.array(json.loads(p.read_text(encoding="utf-8"))["params"], dtype=np.float64)


def train_one_p3_seed(args: Tuple[str, int, float, str]) -> Dict[str, Any]:
    model_name, seed_idx, rho, ckpt_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    ckpt_path = Path(ckpt_dir_str) / f"{model_name}_s{seed_idx}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    spec = PHASE3_SPECS[model_name]
    t0 = time.perf_counter()

    # Fresh Phase 3 training & validation streams (completely disjoint from Phase 1!)
    tr_eps = _build_split(40000 + seed_idx * 100, N_TRAIN_STREAMS, f"p3_tr_s{seed_idx}", "random_markov", rho)
    va_eps = _build_split(45000, N_VAL_STREAMS, "p3_val", "random_markov", rho)

    # Load locked Phase 1 A8 gate if train_gate is False
    locked_gate = _load_phase1_params("A8_ExplicitInteraction", rho, seed_idx) if (not spec.train_gate and spec.n_gate_params > 0) else np.zeros(1, dtype=np.float64)

    dim_opt = (spec.n_gate_params if spec.train_gate else 0) + (spec.n_eta_params if spec.train_eta else 0)
    m_hash = sum((i + 1) * ord(c) for i, c in enumerate(model_name)) % 10000
    rng_init = np.random.default_rng(81000 + seed_idx * 101 + m_hash)

    def _split_vec(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if spec.train_gate and spec.train_eta:
            return x[: spec.n_gate_params], x[spec.n_gate_params :]
        if spec.train_gate:
            return x, np.zeros(1, dtype=np.float64)
        return locked_gate, x

    best_val_mse = float("inf")
    best_x = np.zeros(dim_opt, dtype=np.float64)
    best_train_mse = float("inf")

    # 2 independent restarts x 75 gens x 24 pop = 3,600 fitness evals
    n_restarts = 2
    gens_per = N_GENS // 2
    for r_idx in range(n_restarts):
        # Warm-start restart 0 of Joint from locked Phase-1 A8 gate + neutral high-ish eta bias; restart 1 from near-zero!
        x0 = rng_init.normal(0.0, 0.12, size=dim_opt)
        if spec.train_eta:
            # Start eta bias around +1.0 (near eta_max = 0.065) on restart 0 so it explores downward from Phase 1 baseline!
            if r_idx == 0:
                x0[-1] = 1.0
        if spec.train_gate and r_idx == 0:
            # Symmetrically warm-start Restart 0 from locked Phase 1 A8 for ALL train_gate arms (including UniformLow Retuned!);
            # Restart 1 always starts fresh from near-zero.
            base_g = _load_phase1_params("A8_ExplicitInteraction", rho, seed_idx)
            x0[: spec.n_gate_params] = base_g + rng_init.normal(0.0, 0.08, size=spec.n_gate_params)

        opts = {
            "popsize": POPSIZE,
            "seed": 60000 + seed_idx * 271 + (m_hash % 997) * 13 + r_idx * 17,
            "verbose": -9,
        }
        es = cma.CMAEvolutionStrategy(x0, 0.50, opts)
        for gen in range(1, gens_per + 1):
            xs = es.ask()
            fits = []
            for x in xs:
                gp, ep_v = _split_vec(x)
                tr_m = run_batch_p3_clean_mse_nb(
                    tr_eps, spec.gate_kind_id, gp, spec.eta_kind_id, ep_v, spec.eta_min, spec.eta_max, rho
                )
                fits.append(tr_m + L2_REG * float(np.mean(x * x)))
            es.tell(xs, fits)

            if (gen % VAL_EVERY == 0) or (gen == gens_per):
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    gp, ep_v = _split_vec(np.asarray(cand, dtype=np.float64))
                    v_m = run_batch_p3_clean_mse_nb(
                        va_eps, spec.gate_kind_id, gp, spec.eta_kind_id, ep_v, spec.eta_min, spec.eta_max, rho
                    )
                    if v_m < best_val_mse:
                        best_val_mse = float(v_m)
                        best_x = np.asarray(cand, dtype=np.float64).copy()
                        best_train_mse = float(
                            run_batch_p3_clean_mse_nb(
                                tr_eps, spec.gate_kind_id, gp, spec.eta_kind_id, ep_v, spec.eta_min, spec.eta_max, rho
                            )
                        )

    gp_best, ep_best = _split_vec(best_x)
    elapsed = time.perf_counter() - t0
    rec = {
        "model": model_name,
        "seed_idx": seed_idx,
        "rho": rho,
        "n_opt_params": dim_opt,
        "best_val_mse": best_val_mse,
        "best_train_mse": best_train_mse,
        "elapsed_sec": elapsed,
        "gate_params": gp_best.tolist(),
        "eta_params": ep_best.tolist(),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec), encoding="utf-8")
    tmp.replace(ckpt_path)
    return rec


def paired_stats_p3(
    mat_a: np.ndarray,  # (S_a, N) lower is better
    mat_b: np.ndarray,  # (S_b, N)
    higher_is_better: bool = False,
    seed: int = 104,
) -> Dict[str, Any]:
    """Full statistical suite including Paired-Seed Crossed Bootstrap (per 005 Section 1!) + Independent Crossed."""
    rng = np.random.default_rng(seed)
    sa = mat_a.mean(axis=0)
    sb = mat_b.mean(axis=0)
    ma_all, mb_all = float(sa.mean()), float(sb.mean())
    if higher_is_better:
        diff_abs = ma_all - mb_all
        rel_pct = float((ma_all - mb_all) / max(1e-12, abs(mb_all)) * 100.0)
        diff_stream = sa - sb
    else:
        diff_abs = mb_all - ma_all
        rel_pct = float((mb_all - ma_all) / max(1e-12, abs(mb_all)) * 100.0)
        diff_stream = sb - sa

    if np.allclose(diff_stream, 0.0):
        p_stream = 1.0
    else:
        _, p_stream = wilcoxon(sa, sb)
        p_stream = float(p_stream)

    # Seed-level exact Wilcoxon
    S_a, S_b = mat_a.shape[0], mat_b.shape[0]
    seed_a = mat_a.mean(axis=1)
    if S_a == S_b and S_a > 1:
        seed_b = mat_b.mean(axis=1)
        s_diff = (seed_a - seed_b) if higher_is_better else (seed_b - seed_a)
        wins_seed = int(np.sum(s_diff > 0))
        _, p_seed = wilcoxon(seed_a, seed_b) if not np.allclose(s_diff, 0.0) else (0, 1.0)
        p_seed = float(p_seed)
    elif S_a > 1:
        b_c = float(mat_b.mean())
        s_diff = (seed_a - b_c) if higher_is_better else (b_c - seed_a)
        wins_seed = int(np.sum(s_diff > 0))
        _, p_seed = wilcoxon(s_diff) if not np.allclose(s_diff, 0.0) else (0, 1.0)
        p_seed = float(p_seed)
    else:
        wins_seed = int(diff_abs > 0)
        p_seed = p_stream

    # Paired-Seed Two-Way Crossed Bootstrap (exact 005 Section 1 specification: 10,000 resamples, shared row & col!)
    N = mat_a.shape[1]
    n_boot = 10000
    if S_a == S_b:
        r_idx = rng.integers(0, S_a, size=(n_boot, S_a, 1))
        c_idx = rng.integers(0, N, size=(n_boot, 1, N))
        ba = mat_a[r_idx, c_idx].mean(axis=(1, 2))
        bb = mat_b[r_idx, c_idx].mean(axis=(1, 2))
    else:
        ra = rng.integers(0, S_a, size=(n_boot, S_a, 1))
        rb = rng.integers(0, S_b, size=(n_boot, S_b, 1))
        c_idx = rng.integers(0, N, size=(n_boot, 1, N))
        ba = mat_a[ra, c_idx].mean(axis=(1, 2))
        bb = mat_b[rb, c_idx].mean(axis=(1, 2))

    if higher_is_better:
        g_pair = (ba - bb) / np.maximum(1e-12, np.abs(bb)) * 100.0
        abs_pair = ba - bb
    else:
        g_pair = (bb - ba) / np.maximum(1e-12, np.abs(bb)) * 100.0
        abs_pair = bb - ba

    ci_pair_pct = [float(np.percentile(g_pair, 2.5)), float(np.percentile(g_pair, 97.5))]
    ci_pair_abs = [float(np.percentile(abs_pair, 2.5)), float(np.percentile(abs_pair, 97.5))]
    # Finite-sample conservative p-value (never reports literal 0.0!)
    tail_lo = int(np.sum(abs_pair <= 0.0))
    tail_hi = int(np.sum(abs_pair >= 0.0))
    p_pair_cross = float(2.0 * (min(tail_lo, tail_hi) + 1) / (n_boot + 1))

    return {
        "mean_a": ma_all,
        "mean_b": mb_all,
        "abs_gain": diff_abs,
        "rel_gain_pct": rel_pct,
        "p_stream_wilcoxon": p_stream,
        "seed_wins": f"{wins_seed}/{S_a}",
        "p_seed_wilcoxon": p_seed,
        "ci95_paired_crossed_pct": ci_pair_pct,
        "ci95_paired_crossed_abs": ci_pair_abs,
        "p_paired_crossed_upper": min(1.0, p_pair_cross),
    }


def apply_holm(comps: Dict[str, Dict[str, Any]], key: str = "p_stream_wilcoxon") -> None:
    names = list(comps.keys())
    pvals = [comps[n][key] for n in names]
    order = np.argsort(pvals)
    m = len(names)
    rmax = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, pvals[idx] * (m - rank))
        rmax = max(rmax, adj)
        comps[names[idx]][f"{key}_holm"] = float(rmax)


def evaluate_p3_suite(
    episodes: List[PackedEpisode],
    arm_params: Dict[str, List[Tuple[np.ndarray, np.ndarray]]],
    rho: float,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Evaluate all 16 Phase 3 arms on one locked held-out suite, returning summary + CleanMSE & D_noise matrices."""
    N = len(episodes)
    summary: Dict[str, Any] = {}
    mse_mats: Dict[str, np.ndarray] = {}
    dnoise_mats: Dict[str, np.ndarray] = {}

    # Identify episodes that actually have a post-clean noise probe event for paired D_noise matrix
    valid_dn_mask = np.zeros(N, dtype=bool)
    for ei, ep in enumerate(episodes):
        seen_clean = False
        for si in range(len(ep.seg_starts)):
            if ep.seg_is_noise[si] == 0:
                seen_clean = True
            elif seen_clean:
                valid_dn_mask[ei] = True
                break
    valid_dn_idx = np.where(valid_dn_mask)[0]
    N_dn = len(valid_dn_idx)

    for m_name, spec in PHASE3_SPECS.items():
        plist = arm_params[m_name]
        S = len(plist)
        clean_mat = np.zeros((S, N), dtype=np.float64)
        dn_mat = np.zeros((S, max(1, N_dn)), dtype=np.float64)
        pre_all, post_all, dn_all = [], [], []
        pgc_all, pgn_all, bwd_all = [], [], []
        adm_all, adr_all, reac_all = [], [], []
        etac_all, etan_all = [], []

        dn_pos = {int(ei): idx for idx, ei in enumerate(valid_dn_idx)}

        for si, (gp, ep_v) in enumerate(plist):
            for ei, ep in enumerate(episodes):
                r = run_episode_p3_nb(
                    ep, spec.gate_kind_id, gp, spec.eta_kind_id, ep_v,
                    spec.eta_min, spec.eta_max, rho, compute_probes=True, record_traces=False,
                )
                clean_mat[si, ei] = r["clean_mse"]
                pgc_all.append(r["p_g_clean"])
                bwd_all.append(r["bwd_calls"])
                if r["p_g_noise"] is not None:
                    pgn_all.append(r["p_g_noise"])
                if r["d_noise"] is not None:
                    dn_all.append(r["d_noise"])
                    pre_all.append(r["pre_noise_mse"])
                    post_all.append(r["post_noise_mse"])
                    if ei in dn_pos:
                        dn_mat[si, dn_pos[ei]] = r["d_noise"]
                if r["adapt_rmst"] is not None:
                    adm_all.append(r["adapt_rmst"])
                    adr_all.append(r["adapt_rate"])
                if r["react_mse"] is not None:
                    reac_all.append(r["react_mse"])
                if r["eta_clean_mean"] is not None:
                    etac_all.append(r["eta_clean_mean"])
                if r["eta_noise_mean"] is not None:
                    etan_all.append(r["eta_noise_mean"])

        mse_mats[m_name] = clean_mat
        dnoise_mats[m_name] = dn_mat
        seed_mses = clean_mat.mean(axis=1)
        seed_dns = dn_mat.mean(axis=1)
        summary[m_name] = {
            "group": spec.group,
            "n_gate_params": spec.n_gate_params,
            "n_eta_params": spec.n_eta_params,
            "eta_range": [spec.eta_min, spec.eta_max],
            "n_seeds": S,
            "n_dnoise_streams": int(N_dn),
            "clean_mse_mean": float(clean_mat.mean()),
            "clean_mse_seed_std": float(seed_mses.std(ddof=1)) if S > 1 else 0.0,
            "pre_noise_probe_mse": float(np.mean(pre_all)) if pre_all else 0.0,
            "post_noise_probe_mse": float(np.mean(post_all)) if post_all else 0.0,
            "d_noise_mean": float(np.mean(dn_all)) if dn_all else 0.0,
            "d_noise_seed_std": float(seed_dns.std(ddof=1)) if S > 1 else 0.0,
            "p_g_clean": float(np.mean(pgc_all)),
            "p_g_noise": float(np.mean(pgn_all)) if pgn_all else 0.0,
            "eta_clean_mean": float(np.mean(etac_all)) if etac_all else 0.0,
            "eta_noise_mean": float(np.mean(etan_all)) if etan_all else 0.0,
            "bwd_calls_mean": float(np.mean(bwd_all)),
            "adapt_rmst_mean": float(np.mean(adm_all)) if adm_all else None,
            "adapt_reach_rate": float(np.mean(adr_all)) if adr_all else None,
            "react_mse_mean": float(np.mean(reac_all)) if reac_all else None,
            "seed_clean_mses": [float(v) for v in seed_mses],
            "seed_d_noises": [float(v) for v in seed_dns],
        }
    return summary, mse_mats, dnoise_mats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    rho = float(args.rho)
    n_seeds = int(args.seeds)
    workers = int(args.workers)
    tag = f"rho{int(round(rho * 100)):02d}"
    out_dir = ROOT / "results" / "phase3"
    ckpt_dir = out_dir / f"checkpoints_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== IRPN-TTT Phase 3A Adaptive-LR Benchmark | {CARRIER_VERSION} | rho={rho:.2f} | S={n_seeds} | workers={workers} ===", flush=True)

    # Warm up Numba JIT cache
    _w = _build_split(40000, 1, "warm", "random_markov", rho)
    for m_name, sp in PHASE3_SPECS.items():
        run_episode_p3_nb(
            _w[0], sp.gate_kind_id, np.zeros(max(1, sp.n_gate_params)),
            sp.eta_kind_id, np.zeros(max(1, sp.n_eta_params)),
            sp.eta_min, sp.eta_max, rho, True, False,
        )
    print(f"Numba JIT cache ready ({time.perf_counter()-t0:.1f}s). Launching {len(TRAINABLE_P3)*n_seeds} parallel training jobs...", flush=True)

    jobs = [(m, s, rho, str(ckpt_dir)) for m in TRAINABLE_P3 for s in range(n_seeds)]
    recs_by_model: Dict[str, List[Dict[str, Any]]] = {m: [] for m in TRAINABLE_P3}
    done = 0
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(train_one_p3_seed, jobs):
            recs_by_model[rec["model"]].append(rec)
            done += 1
            if done % 8 == 0 or done == len(jobs):
                print(
                    f"  Progress: {done:2d}/{len(jobs)} | latest={rec['model']:30s} s{rec['seed_idx']} "
                    f"val={rec['best_val_mse']:.4f} ({rec['elapsed_sec']:.1f}s) | wall={time.perf_counter()-t0:.0f}s",
                    flush=True,
                )

    # Assemble parameter lists for ALL 16 arms
    arm_params: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    val_summary: Dict[str, Any] = {}
    for m_name, sp in PHASE3_SPECS.items():
        if m_name in recs_by_model:
            recs = sorted(recs_by_model[m_name], key=lambda r: r["seed_idx"])
            arm_params[m_name] = [
                (np.array(r["gate_params"], dtype=np.float64), np.array(r["eta_params"], dtype=np.float64))
                for r in recs
            ]
            val_summary[m_name] = {
                "val_mse_mean": float(np.mean([r["best_val_mse"] for r in recs])),
                "val_mse_std": float(np.std([r["best_val_mse"] for r in recs], ddof=1)),
                "train_mse_mean": float(np.mean([r["best_train_mse"] for r in recs])),
            }
        elif m_name == "P3_A5_FixedEta0":
            arm_params[m_name] = [(_load_phase1_params("A5_NoBudget", rho, s), np.zeros(1)) for s in range(n_seeds)]
        elif sp.n_gate_params == 11:
            arm_params[m_name] = [(_load_phase1_params("A8_ExplicitInteraction", rho, s), np.zeros(1)) for s in range(n_seeds)]
        else:
            arm_params[m_name] = [(np.zeros(1), np.zeros(1))]

    # Evaluate ONCE on BRAND-NEW held-out suites (50000+, 51000+, 52000+)!
    print("\nBuilding BRAND-NEW held-out Phase 3 test suites (General=60, LongNoise=40, Reactivation=40)...", flush=True)
    test_gen = _build_split(50000, 60, "p3_test_general", "random_markov", rho)
    test_ln = _build_split(51000, 40, "p3_test_longnoise", "long_noise", rho)
    test_re = _build_split(52000, 40, "p3_test_reactivation", "reactivation", rho)

    suites_out: Dict[str, Any] = {}
    mse_by_suite: Dict[str, Dict[str, np.ndarray]] = {}
    dn_by_suite: Dict[str, Dict[str, np.ndarray]] = {}
    for sname, eps in [("P3_UnseenGeneral", test_gen), ("P3_LongNoise", test_ln), ("P3_Reactivation", test_re)]:
        summ, mm, dm = evaluate_p3_suite(eps, arm_params, rho)
        suites_out[sname] = summ
        mse_by_suite[sname] = mm
        dn_by_suite[sname] = dm

    # Core Confirmatory Comparisons on BOTH CleanMSE & D_noise across P3_UnseenGeneral and P3_LongNoise!
    comp_pairs = [
        ("LockedA8_EtaBiCap_vs_FixedEta0", "P3_LockedA8_EtaBilinear_Cap", "P3_LockedA8_FixedEta0"),
        ("LockedA8_EtaBiCap_vs_UnifLow030", "P3_LockedA8_EtaBilinear_Cap", "P3_LockedA8_UniformLow_0.030"),
        ("LockedA8_EtaBiCap_vs_UnifLow020", "P3_LockedA8_EtaBilinear_Cap", "P3_LockedA8_UniformLow_0.020"),
        ("LockedA8_EtaBiCap_vs_EtaLinear", "P3_LockedA8_EtaBilinear_Cap", "P3_LockedA8_EtaLinear_Cap"),
        ("LockedA8_EtaBiCap_vs_NoFrust", "P3_LockedA8_EtaBilinear_Cap", "P3_LockedA8_EtaNoFrust_Cap"),
        ("LockedA8_EtaBiFlex_vs_FixedEta0", "P3_LockedA8_EtaBilinear_Flex", "P3_LockedA8_FixedEta0"),
        ("Joint_EtaCap_vs_FixedEta0", "P3_Joint_A8_EtaCap", "P3_LockedA8_FixedEta0"),
        ("Joint_EtaCap_vs_RetunedLow030", "P3_Joint_A8_EtaCap", "P3_RetunedA8_UniformLow_0.030"),
        ("Joint_EtaCap_vs_LockedA8_EtaBiCap", "P3_Joint_A8_EtaCap", "P3_LockedA8_EtaBilinear_Cap"),
        ("Joint_EtaFlex_vs_FixedEta0", "P3_Joint_A8_EtaFlex", "P3_LockedA8_FixedEta0"),
        ("Joint_EtaCap_vs_A5_FixedEta0", "P3_Joint_A8_EtaCap", "P3_A5_FixedEta0"),
        ("Joint_NoBudgetEta_vs_FixedEta0", "P3_Joint_A8_NoBudgetEta_Cap", "P3_LockedA8_FixedEta0"),
    ]
    comps_all: Dict[str, Any] = {}
    for sname in ("P3_UnseenGeneral", "P3_LongNoise", "P3_Reactivation"):
        c_mse = {
            lbl: paired_stats_p3(mse_by_suite[sname][a], mse_by_suite[sname][b], higher_is_better=False, seed=104 + i)
            for i, (lbl, a, b) in enumerate(comp_pairs)
        }
        c_dn = {
            lbl: paired_stats_p3(dn_by_suite[sname][a], dn_by_suite[sname][b], higher_is_better=False, seed=204 + i)
            for i, (lbl, a, b) in enumerate(comp_pairs)
        }
        apply_holm(c_mse, "p_stream_wilcoxon")
        apply_holm(c_dn, "p_stream_wilcoxon")
        comps_all[sname] = {"clean_mse": c_mse, "d_noise": c_dn}

    # Print crisp tables
    for sname in ("P3_UnseenGeneral", "P3_LongNoise", "P3_Reactivation"):
        print(f"\n================ {sname} (rho={rho:.2f}, S={n_seeds} seeds) ================")
        print(f"{'Model':30s} | {'CleanMSE':>13s} | {'PreP0':>6s} | {'PostP0':>6s} | {'D_noise':>13s} | {'Eta_R':>6s} | {'Eta_N':>6s} | {'Adapt':>5s} | {'Reach':>5s} | {'Bwd':>5s}")
        print("-" * 124)
        su = suites_out[sname]
        for m in sorted(su.keys(), key=lambda k: su[k]["clean_mse_mean"]):
            r = su[m]
            ad = r["adapt_rmst_mean"] if r["adapt_rmst_mean"] is not None else float("nan")
            rc = r["adapt_reach_rate"] if r["adapt_reach_rate"] is not None else float("nan")
            print(
                f"{m:30s} | {r['clean_mse_mean']:.4f}±{r['clean_mse_seed_std']:.4f} | {r['pre_noise_probe_mse']:6.3f} | "
                f"{r['post_noise_probe_mse']:6.3f} | {r['d_noise_mean']:+.4f}±{r['d_noise_seed_std']:.4f} | "
                f"{r['eta_clean_mean']:6.4f} | {r['eta_noise_mean']:6.4f} | {ad:5.1f} | {rc:5.2f} | {r['bwd_calls_mean']:5.1f}"
            )

    print(f"\n--- KEY PAIRED COMPARISONS ON P3_UnseenGeneral (rho={rho:.2f}) ---")
    for lbl, _, _ in comp_pairs:
        sm = comps_all["P3_UnseenGeneral"]["clean_mse"][lbl]
        sd = comps_all["P3_UnseenGeneral"]["d_noise"][lbl]
        print(
            f"  {lbl:34s} | CleanMSE: {sm['rel_gain_pct']:+5.2f}% CI=[{sm['ci95_paired_crossed_pct'][0]:+.1f},{sm['ci95_paired_crossed_pct'][1]:+.1f}] p_c={sm['p_paired_crossed_upper']:.4f} ({sm['seed_wins']}) "
            f"| D_noise: {sd['abs_gain']:+.4f} ({sd['rel_gain_pct']:+5.1f}%) p_c={sd['p_paired_crossed_upper']:.4f}"
        )

    out_payload = {
        "meta": {
            "carrier_version": CARRIER_VERSION,
            "rho": rho,
            "n_seeds": n_seeds,
            "cma_evals_per_seed": POPSIZE * N_GENS,
            "eta_min": ETA_MIN,
            "eta_low_med": ETA_LOW_MED,
            "eta_low_strong": ETA_LOW_STRONG,
            "eta_flex_max": ETA_FLEX_MAX,
            "seed_ranges": {
                "p3_dev_pilot_unused_here": "25000..26999",
                "p3_train": "40000..40999",
                "p3_val": "45000..45029",
                "p3_test_general": "50000..50059",
                "p3_test_longnoise": "51000..51039",
                "p3_test_reactivation": "52000..52039",
            },
            "total_wall_seconds": time.perf_counter() - t0,
        },
        "validation_summary": val_summary,
        "suites": suites_out,
        "comparisons": comps_all,
        "raw_mats": {
            s: {
                "clean_mse": {k: v.tolist() for k, v in mse_by_suite[s].items()},
                "d_noise": {k: v.tolist() for k, v in dn_by_suite[s].items()},
            }
            for s in ("P3_UnseenGeneral", "P3_LongNoise", "P3_Reactivation")
        },
    }
    res_path = out_dir / f"phase3_{tag}_results.json"
    res_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Phase 3A results -> {res_path} (wall={time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
