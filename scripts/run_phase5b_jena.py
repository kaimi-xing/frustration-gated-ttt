"""Phase 5B: Real-World Time Series (Jena Climate 2009-2016) Online Forecasting & Wall-Clock Cost Audit.

Locked Protocol: PROTOCOL_PHASE5_LOCKED.md (IRPN-P5-20261215-01)
  1. Strict chronological split of SHA-256 verified Jena Climate (2009-2016) hourly stream:
       * Train (2009-2012): 35,086 steps (58 x 600h blocks; Train-only standardization!)
       * Val   (2013-2014): 17,534 steps (100h burn-in + 29 x 600h continuous blocks; zero reset)
       * Test  (2015-2016): 17,469 steps (100h burn-in + 28 x 600h continuous blocks; zero reset, LOCKED!)
  2. Trains / calibrates Jena controllers strictly on Train (2009-2012) & Val (2013-2014):
       * ValCal PonderTTT (raw & smooth, 1 profile calibrated strictly on Val 2013-2014)
       * Equal-budget 8-seed Jena retraining (2,400 CMA-ES evals, Val-selected on full continuous Val 2013-2014):
         B3_Surp, B4_LP, B6_PonderTTT_8s, B6b_PonderTTT_Smooth_8s, A8_NoFrust_Retrain, A8_Retrain, A5_Retrain
       * Also evaluates frozen Track 1 checkpoints (ZeroShot_T1_B4_LP, ZeroShot_T1_A8_NoFrust, ZeroShot_T1_A8, ZeroShot_T1_A5)
  3. Locked Test (2015-2016) Evaluation:
       * PRIMARY   : 100% Untouched Natural Jena Climate 2015-2016 (rho in {0.20, 0.35}), 28-block stability & crossed bootstrap!
       * SECONDARY : Jena 2015-2016 + 20% Contiguous Sensor-Corruption Stress (28 x 120h sensor-burst blocks,
                     MSE scored EXCLUSIVELY on untouched 80% natural hours; rho = 0.20).
  4. Repeated Single-Thread Wall-Clock & Controller-Overhead Audit (OMP_NUM_THREADS=1, torch.set_num_threads(1)):
       * Minimal-path Numba C-speed (hidden=32, 552p, 17,469 steps, 2 warmup + 10 randomized interleaved passes)
       * Real PyTorch CPU (nn.Sequential + autograd + momentum SGD, hidden=32 exact + scaling check at hidden=128 & 512!)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import platform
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
sys.path.insert(0, str(ROOT / "scripts"))

import cma
import numpy as np
import torch
import torch.nn as nn
from numba import njit
from scipy.optimize import minimize
from scipy.stats import wilcoxon

from irpn_ttt.controllers import (
    KIND_A5_NO_BUDGET,
    KIND_A8_EXPLICIT_INTERACTION,
    KIND_ALLSTEP,
    KIND_B3_SURPRISE_THRESH,
    KIND_B4_LEARNING_PROGRESS,
    KIND_FIXED_INTERVAL,
    KIND_FROZEN,
    KIND_ONLINE_RANDOM,
)
from irpn_ttt.fast_rollout import ALPHA0, BETA0, GRAD_CLIP
from irpn_ttt.memory import DeepNeuralMemory
from irpn_ttt.phase5_controllers import (
    KIND_A8_NOFRUST,
    KIND_B6_PONDERTTT,
    KIND_B6B_PONDERTTT_SMOOTH,
    _ponder_params_nb,
    run_continuous_real_stream_nb,
)
from irpn_ttt.phase5_tasks import load_jena_climate
from run_phase5a import crossed_point_bootstrap

ETA_JENA = 0.020
BLOCK_LEN = 600
BURN_IN = 100
N_SEEDS = 8
POPSIZE = 24
N_GENS_JENA = 100  # 2,400 CMA-ES evals per seed (2 x 50 restarts for n_params<=12; 1 x 100 for A5 91p)
VAL_EVERY = 10
L2_REG = 1e-4

JENA_TRAIN_SPECS = {
    "Jena_B3_Surp": (KIND_B3_SURPRISE_THRESH, 2),
    "Jena_B4_LP": (KIND_B4_LEARNING_PROGRESS, 6),
    "Jena_B6_PonderTTT_8s": (KIND_B6_PONDERTTT, 3),
    "Jena_B6b_PonderTTT_Smooth_8s": (KIND_B6B_PONDERTTT_SMOOTH, 3),
    "Jena_A8_NoFrust_Retrain": (KIND_A8_NOFRUST, 8),
    "Jena_A8_Retrain": (KIND_A8_EXPLICIT_INTERACTION, 11),
    "Jena_A5_Retrain": (KIND_A5_NO_BUDGET, 91),
}

JENA_VALCAL_SPECS = {
    "Jena_B6_PonderTTT_ValCal": (KIND_B6_PONDERTTT, 3),
    "Jena_B6b_PonderTTT_Smooth_ValCal": (KIND_B6B_PONDERTTT_SMOOTH, 3),
}


def _eval_train_blocks_mse(
    X_blocks: List[np.ndarray],
    Y_blocks: List[np.ndarray],
    W1s: List[np.ndarray],
    b1s: List[np.ndarray],
    W2s: List[np.ndarray],
    b2s: List[np.ndarray],
    rus: List[np.ndarray],
    ics: List[np.ndarray],
    kind_id: int,
    params: np.ndarray,
    rho: float,
) -> float:
    tot = 0.0
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    for xb, yb, w1, b1, w2, b2, ru, ic in zip(X_blocks, Y_blocks, W1s, b1s, W2s, b2s, rus, ics):
        losses, _, _ = run_continuous_real_stream_nb(
            xb, yb, ic, w1, b1, w2, b2, ru, kind_id, p_arr, rho, ETA_JENA, BLOCK_LEN, False, 0
        )
        tot += float(losses.mean())
    return tot / float(len(X_blocks))


def _eval_continuous_val_mse(
    va_X: np.ndarray,
    va_Y: np.ndarray,
    va_ic: np.ndarray,
    va_ru: np.ndarray,
    mem: DeepNeuralMemory,
    va_end: int,
    kind_id: int,
    params: np.ndarray,
    rho: float,
) -> float:
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    losses, _, _ = run_continuous_real_stream_nb(
        va_X, va_Y, va_ic, mem.W1, mem.b1, mem.W2, mem.b2, va_ru,
        kind_id, p_arr, rho, ETA_JENA, BLOCK_LEN, True, BURN_IN,
    )
    return float(losses[BURN_IN:va_end].mean())


def train_jena_seed_worker(args: Tuple[str, int, float, str]) -> Dict[str, Any]:
    """Train ONE (Jena model, seed_idx, rho) strictly on Train 2009-2012 & Val 2013-2014."""
    model_name, seed_idx, rho, ckpt_dir_str = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

    ckpt_path = Path(ckpt_dir_str) / f"{model_name}_s{seed_idx}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    kind_id, n_params = JENA_TRAIN_SPECS[model_name]
    t0 = time.perf_counter()

    tr, va, _, _ = load_jena_climate(ROOT / "data" / "phase5_real" / "jena_climate_2009_2016.csv")
    # Sample 24 distinct 600h training blocks out of 58 chronological blocks for this seed
    rng_blk = np.random.default_rng(91000 + seed_idx * 101)
    chosen = rng_blk.choice(len(tr.block_starts), size=24, replace=False)

    X_blocks, Y_blocks, W1s, b1s, W2s, b2s, rus, ics = [], [], [], [], [], [], [], []
    for k, bi in enumerate(chosen):
        st, ed = tr.block_starts[int(bi)], tr.block_ends[int(bi)]
        X_blocks.append(np.ascontiguousarray(tr.X[st:ed]))
        Y_blocks.append(np.ascontiguousarray(tr.Y[st:ed]))
        m = DeepNeuralMemory(dim=8, hidden=32, seed=92000 + seed_idx * 100 + k)
        W1s.append(m.W1.copy())
        b1s.append(m.b1.copy())
        W2s.append(m.W2.copy())
        b2s.append(m.b2.copy())
        rus.append(np.random.default_rng(93000 + seed_idx * 100 + k).random(ed - st))
        ics.append(np.zeros(ed - st, dtype=np.int8))

    va_mem = DeepNeuralMemory(dim=8, hidden=32, seed=90001)
    va_ru = np.random.default_rng(90001).random(len(va.X))
    va_ic = np.zeros(len(va.X), dtype=np.int8)
    va_end = va.block_ends[-1]

    if n_params <= 12:
        n_restarts, gens_per = 2, N_GENS_JENA // 2
    else:
        n_restarts, gens_per = 1, N_GENS_JENA

    best_val = float("inf")
    best_tr = float("inf")
    best_params = np.zeros(n_params, dtype=np.float64)
    rng_init = np.random.default_rng(94000 + seed_idx * 97 + kind_id * 13)

    for r_idx in range(n_restarts):
        x0 = rng_init.normal(0.0, 0.15 if n_params <= 3 else 0.08, size=n_params)
        if model_name == "Jena_B3_Surp":
            x0 = np.array([0.45, 0.25], dtype=np.float64) + rng_init.normal(0.0, 0.12, size=2)
        opts: Dict[str, Any] = {
            "popsize": POPSIZE,
            "seed": 96000 + seed_idx * 313 + kind_id * 19 + r_idx * 7,
            "verbose": -9,
        }
        if n_params >= 30:
            opts["CMA_diagonal"] = 25
        es = cma.CMAEvolutionStrategy(x0, 0.50, opts)
        for gen in range(1, gens_per + 1):
            xs = es.ask()
            fits = [
                _eval_train_blocks_mse(X_blocks, Y_blocks, W1s, b1s, W2s, b2s, rus, ics, kind_id, x, rho)
                + L2_REG * float(np.mean(x * x))
                for x in xs
            ]
            es.tell(xs, fits)
            if (gen % VAL_EVERY == 0) or (gen == gens_per):
                for cand in (es.mean, es.result.xbest):
                    if cand is None:
                        continue
                    vm = _eval_continuous_val_mse(va.X, va.Y, va_ic, va_ru, va_mem, va_end, kind_id, cand, rho)
                    if vm < best_val:
                        best_val = float(vm)
                        best_params = np.asarray(cand, dtype=np.float64).copy()
                        best_tr = float(_eval_train_blocks_mse(X_blocks, Y_blocks, W1s, b1s, W2s, b2s, rus, ics, kind_id, cand, rho))

    rec: Dict[str, Any] = {
        "model": model_name,
        "kind_id": kind_id,
        "seed_idx": seed_idx,
        "rho": rho,
        "n_params": n_params,
        "eval_budget": N_GENS_JENA * POPSIZE,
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


def calibrate_jena_ponderttt_valonly(model_name: str, rho: float, ckpt_dir: Path, va: Any) -> Dict[str, Any]:
    ckpt_path = ckpt_dir / f"{model_name}.json"
    if ckpt_path.exists():
        return json.loads(ckpt_path.read_text(encoding="utf-8"))

    kind_id, n_params = JENA_VALCAL_SPECS[model_name]
    t0 = time.perf_counter()
    va_mem = DeepNeuralMemory(dim=8, hidden=32, seed=90001)
    va_ru = np.random.default_rng(90001).random(len(va.X))
    va_ic = np.zeros(len(va.X), dtype=np.int8)
    va_end = va.block_ends[-1]

    best_val = float("inf")
    best_x = np.zeros(3, dtype=np.float64)
    n_evals = 0
    for a in (-2.0, -1.0, -0.2, 0.6, 1.5):
        for b in (-2.2, -1.0, 0.0, 1.2):
            for c in (-2.2, -1.0, 0.0, 1.2):
                x = np.array([a, b, c], dtype=np.float64)
                vm = _eval_continuous_val_mse(va.X, va.Y, va_ic, va_ru, va_mem, va_end, kind_id, x, rho)
                n_evals += 1
                if vm < best_val:
                    best_val = float(vm)
                    best_x = x.copy()

    def _obj(x: np.ndarray) -> float:
        nonlocal n_evals
        n_evals += 1
        return _eval_continuous_val_mse(va.X, va.Y, va_ic, va_ru, va_mem, va_end, kind_id, np.asarray(x, dtype=np.float64), rho)

    res = minimize(_obj, best_x, method="Nelder-Mead", options={"maxfev": 80, "xatol": 1e-2, "fatol": 1e-4})
    if float(res.fun) < best_val:
        best_val = float(res.fun)
        best_x = np.asarray(res.x, dtype=np.float64).copy()

    tau0, gam, kap = _ponder_params_nb(best_x)
    rec = {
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


def _load_params(ckpt_dir: Path, name: str, n_seeds: int = N_SEEDS) -> List[np.ndarray]:
    return [np.asarray(json.loads((ckpt_dir / f"{name}_s{s}.json").read_text(encoding="utf-8"))["params"], dtype=np.float64) for s in range(n_seeds)]


# -----------------------------------------------------------------------------
# Minimal-Path Numba Kernels for 100% Honest Wall-Clock & Control-Tax Audit
# (ZERO dead-code telemetry in Frozen / AllStep / FixedInterval / PonderTTT!)
# -----------------------------------------------------------------------------
@njit(cache=True)
def _bench_numba_minimal(
    X: np.ndarray,
    Y: np.ndarray,
    W1_init: np.ndarray,
    b1_init: np.ndarray,
    W2_init: np.ndarray,
    b2_init: np.ndarray,
    mode: int,
    params: np.ndarray,
    rho: float,
    eta_const: float,
    block_len: int,
    burn_in: int,
) -> Tuple[float, int]:
    """mode:
      0 = Frozen (Forward ONLY, zero telemetry, zero backward)
      1 = AllStep (Forward + Backward EVERY step, zero telemetry)
      2 = FixedInterval (Forward + modulo check + conditional backward, zero EMA/frust!)
      3 = PonderTTT (Forward + raw loss > tau + 2-op EMA threshold + conditional backward)
      4 = B4_LP (Forward + ema_fast/slow/rel_drop/streak + 6p dot + conditional backward)
      5 = A8_NoFrust (Forward + ema_fast/slow/rel_drop/b_rem + 8p bilinear + conditional backward)
      6 = A8_11p (Forward + ema_fast/slow/frust/rel_drop/b_rem + 11p bilinear + conditional backward)
      7 = A5_91p (Forward + ema_fast/slow/frust/rel_drop + 4->15->1 tanh MLP + conditional backward)
    """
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

    inv_d = 1.0 / d
    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0
    B_block = max(1, int(np.rint(rho * block_len)))
    B_cur_init = max(1, int(np.rint(rho * burn_in))) if burn_in > 0 else B_block
    B_rem = B_cur_init
    stride = max(1, int(np.rint(1.0 / max(rho, 1e-6))))

    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0

    p_tau, p_gamma, p_kappa = 0.5, 0.05, 0.1
    p_r_ema = rho
    if mode == 3:
        p_tau, p_gamma, p_kappa = _ponder_params_nb(params)

    loss_sum = 0.0
    bwd_calls = 0

    for t in range(L):
        if mode >= 2:
            if t < burn_in:
                pos_in_period = t
            else:
                rel_t = t - burn_in
                if rel_t % block_len == 0:
                    B_cur_init = B_block
                    B_rem = B_block
                pos_in_period = rel_t % block_len

        # Forward pass (identical across ALL modes)
        for j in range(h):
            val = b1[j]
            for i in range(d):
                val += X[t, i] * W1[i, j]
            vc = 30.0 if val > 30.0 else (-30.0 if val < -30.0 else val)
            sig = 1.0 / (1.0 + np.exp(-vc))
            a1[j] = val * sig
            da1[j] = sig * (1.0 + val * (1.0 - sig))

        loss_t = 0.0
        for k in range(d):
            pk = b2[k]
            for j in range(h):
                pk += a1[j] * W2[j, k]
            ek = pk - Y[t, k]
            err[k] = ek
            loss_t += ek * ek
        loss_t *= inv_d
        loss_sum += loss_t

        # Minimal mode-specific gate decision
        g = 0
        if mode == 0:
            continue
        elif mode == 1:
            g = 1
        elif mode == 2:
            if B_rem > 0 and (pos_in_period % stride == 0):
                g = 1
        elif mode == 3:
            if B_rem > 0 and loss_t > p_tau:
                g = 1
            p_r_ema = (1.0 - p_gamma) * p_r_ema + p_gamma * float(g)
            p_tau = p_tau + p_kappa * (p_r_ema - rho)
            if p_tau < 0.02:
                p_tau = 0.02
            elif p_tau > 4.0:
                p_tau = 4.0
        elif mode == 4:
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = (ema_slow - ema_fast) / (ema_slow + 0.10)
            if rel_drop > 1.0:
                rel_drop = 1.0
            elif rel_drop < -1.0:
                rel_drop = -1.0
            if B_rem > 0:
                s0 = np.log1p(ema_fast)
                b_r = float(B_rem) / float(B_cur_init)
                sn = streak_eff / 20.0
                if sn > 1.0:
                    sn = 1.0
                logit = params[0] * s0 + params[1] * rel_drop + params[2] * b_r + params[3] * sn + params[4] * (s0 * sn) + params[5]
                g = 1 if logit > 0.0 else 0
        elif mode == 5:
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = (ema_slow - ema_fast) / (ema_slow + 0.10)
            if rel_drop > 1.0:
                rel_drop = 1.0
            elif rel_drop < -1.0:
                rel_drop = -1.0
            if B_rem > 0:
                s0 = np.log1p(ema_fast)
                s1 = np.log1p(ema_slow)
                b_r = float(B_rem) / float(B_cur_init)
                logit = (
                    params[0] * s0 + params[1] * s1 + params[2] * rel_drop + params[3] * b_r
                    + params[4] * (s0 * rel_drop) + params[5] * (s0 * b_r) + params[6] * (s0 * s1) + params[7]
                )
                g = 1 if logit > 0.0 else 0
        elif mode == 6:
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = (ema_slow - ema_fast) / (ema_slow + 0.10)
            if rel_drop > 1.0:
                rel_drop = 1.0
            elif rel_drop < -1.0:
                rel_drop = -1.0
            if prev_g == 1:
                stall = 0.15 - rel_drop
                if stall > 0.45:
                    stall = 0.45
                elif stall < -0.40:
                    stall = -0.40
                frust = 0.92 * frust + 0.55 * np.tanh(ema_fast / 0.80) * stall
                if frust < 0.0:
                    frust = 0.0
                elif frust > 1.5:
                    frust = 1.5
            else:
                frust = 0.97 * frust
            if B_rem > 0:
                s0 = np.log1p(ema_fast)
                s1 = np.log1p(ema_slow)
                b_r = float(B_rem) / float(B_cur_init)
                logit = (
                    params[0] * s0 + params[1] * s1 + params[2] * frust + params[3] * rel_drop + params[4] * b_r
                    + params[5] * (s0 * frust) + params[6] * (s0 * rel_drop) + params[7] * (s0 * b_r)
                    + params[8] * (frust * b_r) + params[9] * (s0 * s1) + params[10]
                )
                g = 1 if logit > 0.0 else 0
        elif mode == 7:
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = (ema_slow - ema_fast) / (ema_slow + 0.10)
            if rel_drop > 1.0:
                rel_drop = 1.0
            elif rel_drop < -1.0:
                rel_drop = -1.0
            if prev_g == 1:
                stall = 0.15 - rel_drop
                if stall > 0.45:
                    stall = 0.45
                elif stall < -0.40:
                    stall = -0.40
                frust = 0.92 * frust + 0.55 * np.tanh(ema_fast / 0.80) * stall
                if frust < 0.0:
                    frust = 0.0
                elif frust > 1.5:
                    frust = 1.5
            else:
                frust = 0.97 * frust
            if B_rem > 0:
                x0, x1, x2, x3 = np.log1p(ema_fast), np.log1p(ema_slow), frust, rel_drop
                # 4 -> 15 -> 1 tanh MLP (91p)
                out_v = params[90]
                for hj in range(15):
                    z = (
                        params[60 + hj]
                        + x0 * params[0 * 15 + hj]
                        + x1 * params[1 * 15 + hj]
                        + x2 * params[2 * 15 + hj]
                        + x3 * params[3 * 15 + hj]
                    )
                    out_v += np.tanh(z) * params[75 + hj]
                g = 1 if out_v > 0.0 else 0

        if g == 1:
            bwd_calls += 1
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
            eff_eta = eta_const * (GRAD_CLIP / (gnorm + 1e-12)) if gnorm > GRAD_CLIP else eta_const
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
            if mode >= 2:
                B_rem -= 1
            if mode == 4:
                streak_eff += 1.0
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
            if mode == 4:
                streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94

        prev_g = g

    return loss_sum / float(L), bwd_calls


def _bench_pytorch_cpu_once(
    X_t: torch.Tensor,
    Y_t: torch.Tensor,
    hidden: int,
    mode_name: str,
    params: np.ndarray,
    rho: float,
    eta_const: float,
    block_len: int,
    burn_in: int,
) -> Tuple[float, int]:
    """Single-thread PyTorch CPU real autograd + momentum SGD carrier benchmark."""
    torch.manual_seed(90002)
    L, d = X_t.shape
    model = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, d))
    # Initialize W2 near zero matching DeepNeuralMemory
    with torch.no_grad():
        nn.init.zeros_(model[2].bias)
        model[2].weight.mul_(0.05)
    mom_bufs = [torch.zeros_like(p) for p in model.parameters()]

    B_block = max(1, int(round(rho * block_len)))
    B_cur_init = max(1, int(round(rho * burn_in))) if burn_in > 0 else B_block
    B_rem = B_cur_init
    stride = max(1, int(round(1.0 / max(rho, 1e-6))))

    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0
    p_tau, p_gamma, p_kappa = (0.5, 0.05, 0.1)
    p_r_ema = rho
    if mode_name == "B6_PonderTTT":
        p_tau, p_gamma, p_kappa = _ponder_params_nb(params)

    p_list = params.tolist()
    bwd_calls = 0
    loss_sum = 0.0
    keep = 1.0 - ALPHA0
    import math

    for t in range(L):
        if mode_name not in ("Frozen", "Frozen_GradTape", "AllStep"):
            if t < burn_in:
                pos_in_period = t
            else:
                rel_t = t - burn_in
                if rel_t % block_len == 0:
                    B_cur_init = B_block
                    B_rem = B_block
                pos_in_period = rel_t % block_len

        x_i = X_t[t]
        y_i = Y_t[t]

        if mode_name == "Frozen":
            with torch.no_grad():
                pred = model(x_i)
                loss_t = float(((pred - y_i) ** 2).mean().item())
            loss_sum += loss_t
            continue

        pred = model(x_i)
        loss_tensor = ((pred - y_i) ** 2).mean()
        loss_t = float(loss_tensor.item())
        loss_sum += loss_t

        if mode_name == "Frozen_GradTape":
            continue

        g = 0
        if mode_name == "AllStep":
            g = 1
        elif mode_name == "B1_FixedInterval":
            if B_rem > 0 and (pos_in_period % stride == 0):
                g = 1
        elif mode_name == "B6_PonderTTT":
            if B_rem > 0 and loss_t > p_tau:
                g = 1
            p_r_ema = (1.0 - p_gamma) * p_r_ema + p_gamma * float(g)
            p_tau = min(4.0, max(0.02, p_tau + p_kappa * (p_r_ema - rho)))
        elif mode_name == "B4_LP":
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = max(-1.0, min(1.0, (ema_slow - ema_fast) / (ema_slow + 0.10)))
            if B_rem > 0:
                s0 = math.log1p(ema_fast)
                b_r = B_rem / B_cur_init
                sn = min(1.0, streak_eff / 20.0)
                logit = p_list[0] * s0 + p_list[1] * rel_drop + p_list[2] * b_r + p_list[3] * sn + p_list[4] * (s0 * sn) + p_list[5]
                g = 1 if logit > 0.0 else 0
        elif mode_name == "A8_11p":
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = max(-1.0, min(1.0, (ema_slow - ema_fast) / (ema_slow + 0.10)))
            if prev_g == 1:
                stall = max(-0.40, min(0.45, 0.15 - rel_drop))
                frust = max(0.0, min(1.5, 0.92 * frust + 0.55 * math.tanh(ema_fast / 0.80) * stall))
            else:
                frust = 0.97 * frust
            if B_rem > 0:
                s0 = math.log1p(ema_fast)
                s1 = math.log1p(ema_slow)
                b_r = B_rem / B_cur_init
                logit = (
                    p_list[0] * s0 + p_list[1] * s1 + p_list[2] * frust + p_list[3] * rel_drop + p_list[4] * b_r
                    + p_list[5] * (s0 * frust) + p_list[6] * (s0 * rel_drop) + p_list[7] * (s0 * b_r)
                    + p_list[8] * (frust * b_r) + p_list[9] * (s0 * s1) + p_list[10]
                )
                g = 1 if logit > 0.0 else 0
        elif mode_name == "A5_91p":
            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = max(-1.0, min(1.0, (ema_slow - ema_fast) / (ema_slow + 0.10)))
            if prev_g == 1:
                stall = max(-0.40, min(0.45, 0.15 - rel_drop))
                frust = max(0.0, min(1.5, 0.92 * frust + 0.55 * math.tanh(ema_fast / 0.80) * stall))
            else:
                frust = 0.97 * frust
            if B_rem > 0:
                x0, x1, x2, x3 = math.log1p(ema_fast), math.log1p(ema_slow), frust, rel_drop
                out_v = p_list[90]
                for hj in range(15):
                    z = p_list[60 + hj] + x0 * p_list[hj] + x1 * p_list[15 + hj] + x2 * p_list[30 + hj] + x3 * p_list[45 + hj]
                    out_v += math.tanh(z) * p_list[75 + hj]
                g = 1 if out_v > 0.0 else 0

        if g == 1:
            bwd_calls += 1
            model.zero_grad(set_to_none=True)
            loss_tensor.backward()
            with torch.no_grad():
                gn2 = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        gn2 += float((p.grad * p.grad).sum().item())
                gnorm = math.sqrt(gn2)
                eff_eta = eta_const * (GRAD_CLIP / (gnorm + 1e-12)) if gnorm > GRAD_CLIP else eta_const
                for p, sb in zip(model.parameters(), mom_bufs):
                    sb.mul_(BETA0).add_(p.grad, alpha=-eff_eta)
                    p.mul_(keep).add_(sb)
            if mode_name != "AllStep":
                B_rem -= 1
            if mode_name == "B4_LP":
                streak_eff += 1.0
        else:
            with torch.no_grad():
                for sb in mom_bufs:
                    sb.mul_(BETA0)
            if mode_name == "B4_LP":
                streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94

        prev_g = g

    return loss_sum / float(L), bwd_calls


def run_wallclock_audit(te: Any, rep_params: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Repeated single-thread interleaved wall-clock & controller-overhead benchmark."""
    torch.set_num_threads(1)
    mem = DeepNeuralMemory(dim=8, hidden=32, seed=90002)
    L_full = len(te.X)

    # 1) Minimal-path Numba C-speed (full 17,469-step Jena Test stream, 2 warmup + 10 randomized interleaved passes)
    nb_specs = [
        ("Frozen_FwdOnly", 0, np.zeros(1)),
        ("AllStep_100pct", 1, np.zeros(1)),
        ("B1_FixedInterval_20pct", 2, np.zeros(1)),
        ("B6_PonderTTT_20pct", 3, rep_params["B6_PonderTTT"]),
        ("B4_LP_20pct", 4, rep_params["B4_LP"]),
        ("A8_NoFrust_8p_20pct", 5, rep_params["A8_NoFrust"]),
        ("A8_11p_20pct", 6, rep_params["A8_11p"]),
        ("A5_91p_20pct", 7, rep_params["A5_91p"]),
    ]
    # 2 unmeasured warmup passes
    for _ in range(2):
        for _, m_id, p_arr in nb_specs:
            _bench_numba_minimal(te.X, te.Y, mem.W1, mem.b1, mem.W2, mem.b2, m_id, p_arr, 0.20, ETA_JENA, BLOCK_LEN, BURN_IN)

    rng = np.random.default_rng(20261215)
    nb_times: Dict[str, List[float]] = {name: [] for name, _, _ in nb_specs}
    nb_bwds: Dict[str, int] = {}
    for rep in range(10):
        order = rng.permutation(len(nb_specs))
        for idx in order:
            name, m_id, p_arr = nb_specs[int(idx)]
            t0 = time.perf_counter()
            _, bwd = _bench_numba_minimal(te.X, te.Y, mem.W1, mem.b1, mem.W2, mem.b2, m_id, p_arr, 0.20, ETA_JENA, BLOCK_LEN, BURN_IN)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            nb_times[name].append(dt_ms)
            nb_bwds[name] = int(bwd)

    fwd_med = float(np.median(nb_times["Frozen_FwdOnly"]))
    all_med = float(np.median(nb_times["AllStep_100pct"]))
    full_bwd_med = max(1e-6, all_med - fwd_med)
    nb_summary: Dict[str, Any] = {}
    for name, _, _ in nb_specs:
        arr = np.asarray(nb_times[name])
        med = float(np.median(arr))
        bwd_ratio = float(nb_bwds[name]) / float(L_full)
        est_bwd = bwd_ratio * full_bwd_med
        ctrl_ovh = max(0.0, med - fwd_med - est_bwd) if name not in ("Frozen_FwdOnly", "AllStep_100pct") else 0.0
        nb_summary[name] = {
            "steps": L_full,
            "bwd_calls": nb_bwds[name],
            "bwd_ratio": bwd_ratio,
            "median_ms": med,
            "mean_ms": float(arr.mean()),
            "std_ms": float(arr.std(ddof=1)),
            "us_per_step": med * 1000.0 / float(L_full),
            "net_speedup_vs_allstep": all_med / med,
            "est_fwd_ms": fwd_med,
            "est_bwd_ms": est_bwd,
            "est_ctrl_overhead_ms": ctrl_ovh,
            "est_ctrl_tax_pct": 100.0 * ctrl_ovh / med,
            "raw_ms": [float(v) for v in arr],
        }

    # 2) Real PyTorch CPU (hidden=32 exact + hidden=128 & hidden=512 carrier scaling audit!)
    pt_results: Dict[str, Any] = {}
    pt_configs = [
        ("hidden32_552p", 32, 4000, 10, ["Frozen", "Frozen_GradTape", "AllStep", "B1_FixedInterval", "B6_PonderTTT", "B4_LP", "A8_11p", "A5_91p"]),
        ("hidden128_2184p", 128, 2500, 6, ["Frozen", "Frozen_GradTape", "AllStep", "B1_FixedInterval", "A8_11p", "A5_91p"]),
        ("hidden512_8712p", 512, 2000, 6, ["Frozen", "Frozen_GradTape", "AllStep", "B1_FixedInterval", "A8_11p", "A5_91p"]),
    ]
    pt_param_lookup = {
        "Frozen": np.zeros(1),
        "Frozen_GradTape": np.zeros(1),
        "AllStep": np.zeros(1),
        "B1_FixedInterval": np.zeros(1),
        "B6_PonderTTT": rep_params["B6_PonderTTT"],
        "B4_LP": rep_params["B4_LP"],
        "A8_11p": rep_params["A8_11p"],
        "A5_91p": rep_params["A5_91p"],
    }
    for cfg_name, hid, n_steps, n_reps, modes in pt_configs:
        Xt = torch.tensor(te.X[:n_steps], dtype=torch.float32)
        Yt = torch.tensor(te.Y[:n_steps], dtype=torch.float32)
        # Warm-up
        for mn in modes:
            _bench_pytorch_cpu_once(Xt[:200], Yt[:200], hid, mn, pt_param_lookup[mn], 0.20, ETA_JENA, BLOCK_LEN, BURN_IN)
        pt_times: Dict[str, List[float]] = {mn: [] for mn in modes}
        pt_bwds: Dict[str, int] = {}
        for _ in range(n_reps):
            order = rng.permutation(len(modes))
            for idx in order:
                mn = modes[int(idx)]
                t0 = time.perf_counter()
                _, bwd = _bench_pytorch_cpu_once(Xt, Yt, hid, mn, pt_param_lookup[mn], 0.20, ETA_JENA, BLOCK_LEN, BURN_IN)
                pt_times[mn].append((time.perf_counter() - t0) * 1000.0)
                pt_bwds[mn] = int(bwd)

        fwd_nograd_m = float(np.median(pt_times["Frozen"]))
        fwd_tape_m = float(np.median(pt_times["Frozen_GradTape"]))
        all_m = float(np.median(pt_times["AllStep"]))
        bwd_full = max(1e-6, all_m - fwd_tape_m)
        cfg_out: Dict[str, Any] = {}
        for mn in modes:
            arr = np.asarray(pt_times[mn])
            med = float(np.median(arr))
            br = float(pt_bwds[mn]) / float(n_steps)
            eb = br * bwd_full
            base_fwd = fwd_nograd_m if mn == "Frozen" else fwd_tape_m
            co = max(0.0, med - base_fwd - eb) if mn not in ("Frozen", "Frozen_GradTape", "AllStep") else 0.0
            cfg_out[mn] = {
                "hidden": hid,
                "carrier_params": 8 * hid + hid + hid * 8 + 8,
                "steps": n_steps,
                "n_reps": n_reps,
                "bwd_calls": pt_bwds[mn],
                "bwd_ratio": br,
                "median_ms": med,
                "mean_ms": float(arr.mean()),
                "std_ms": float(arr.std(ddof=1)),
                "us_per_step": med * 1000.0 / float(n_steps),
                "net_speedup_vs_allstep": all_m / med,
                "est_fwd_nograd_ms": fwd_nograd_m,
                "est_fwd_tape_ms": fwd_tape_m,
                "est_bwd_ms": eb,
                "est_ctrl_overhead_ms": co,
                "est_ctrl_tax_pct": 100.0 * co / med,
                "raw_ms": [float(v) for v in arr],
            }
        pt_results[cfg_name] = cfg_out

    return {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "num_threads": 1,
        },
        "numba_minimal_path_hidden32": nb_summary,
        "pytorch_cpu_scaling": pt_results,
    }


def evaluate_jena_test(
    te: Any,
    rho: float,
    corrupt_stress: bool,
    raw_block_mats: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    rho_tag = f"rho{int(round(rho * 100))}"
    jena_ckpt_dir = ROOT / "results" / "phase5" / f"checkpoints_5b_jena_{rho_tag}"
    t1_ckpt_dir = ROOT / "results" / f"checkpoints_{rho_tag}"
    p5_t1_ckpt_dir = ROOT / "results" / "phase5" / f"checkpoints_5a_track1_{rho_tag}"

    X_eval = te.X.copy()
    Y_eval = te.Y.copy()
    L = len(X_eval)
    is_corrupt = np.zeros(L, dtype=np.int8)
    n_blocks = len(te.block_starts)

    if corrupt_stress:
        # 28 deterministic 120h (5-day) contiguous sensor-outage blocks (exact 20.0% of 16,800 eval hours!)
        for bi, (st, ed) in enumerate(zip(te.block_starts, te.block_ends)):
            rng_c = np.random.default_rng(95000 + bi)
            off = int(rng_c.integers(60, 421))
            cs, ce = st + off, st + off + 120
            is_corrupt[cs:ce] = 1
            Y_eval[cs:ce] = np.clip(rng_c.normal(0.0, 1.5, size=(120, 8)), -6.0, 6.0)

    eval_end = te.block_ends[-1]
    clean_eval_mask = (is_corrupt[BURN_IN:eval_end] == 0)

    # Naive Persistence baseline (y_hat == 0 => MSE == mean(Y^2) on untouched natural hours!)
    pers_step_losses = (Y_eval ** 2).mean(axis=1)
    pers_block_mses = np.array([
        float(pers_step_losses[st:ed][is_corrupt[st:ed] == 0].mean())
        for st, ed in zip(te.block_starts, te.block_ends)
    ], dtype=np.float64)[None, :]

    mem = DeepNeuralMemory(dim=8, hidden=32, seed=90002)
    te_ru = np.random.default_rng(90002).random(L)
    z1 = [np.zeros(1, dtype=np.float64)]

    roster: List[Tuple[str, int, List[np.ndarray], str]] = [
        ("B0_Frozen", KIND_FROZEN, z1, "fixed"),
        ("B0_AllStep", KIND_ALLSTEP, z1, "fixed"),
        ("B1_FixedInterval", KIND_FIXED_INTERVAL, z1, "fixed"),
        ("B2_OnlineRandom", KIND_ONLINE_RANDOM, z1, "fixed"),
        ("ZeroShot_T1_B4_LP", KIND_B4_LEARNING_PROGRESS, _load_params(t1_ckpt_dir, "B4_LearningProgress"), "t1_zs"),
        ("ZeroShot_T1_A8_NoFrust", KIND_A8_NOFRUST, _load_params(p5_t1_ckpt_dir, "A8_NoFrust_Retrain"), "t1_zs"),
        ("ZeroShot_T1_A8", KIND_A8_EXPLICIT_INTERACTION, _load_params(t1_ckpt_dir, "A8_ExplicitInteraction"), "t1_zs"),
        ("ZeroShot_T1_A5", KIND_A5_NO_BUDGET, _load_params(t1_ckpt_dir, "A5_NoBudget"), "t1_zs"),
    ]
    for mname, (kid, _) in JENA_VALCAL_SPECS.items():
        rec = json.loads((jena_ckpt_dir / f"{mname}.json").read_text(encoding="utf-8"))
        roster.append((mname, kid, [np.asarray(rec["params"], dtype=np.float64)], "valcal_jena"))
    for mname, (kid, _) in JENA_TRAIN_SPECS.items():
        roster.append((mname, kid, _load_params(jena_ckpt_dir, mname), "jena"))

    src_map = {n: s for n, _, _, s in roster}
    src_map["Naive_Persistence"] = "fixed"

    tag = "stress20" if corrupt_stress else "natural"
    model_metrics: Dict[str, Any] = {
        "Naive_Persistence": {
            "overall_clean_mse": float(pers_step_losses[BURN_IN:eval_end][clean_eval_mask].mean()),
            "block_mse_mean": float(pers_block_mses.mean()),
            "block_mse_se": float(pers_block_mses[0].std(ddof=1) / np.sqrt(n_blocks)),
            "block_mse_min": float(pers_block_mses.min()),
            "block_mse_max": float(pers_block_mses.max()),
            "seed_std": 0.0,
            "bwd_ratio_eval": 0.0,
            "bwd_calls_eval": 0.0,
            "p_g_natural": 0.0,
            "p_g_corrupt": 0.0 if corrupt_stress else None,
            "n_seeds": 1,
        }
    }
    block_mats: Dict[str, np.ndarray] = {"Naive_Persistence": pers_block_mses}
    raw_block_mats[f"jena_{tag}_{rho_tag}__Naive_Persistence"] = pers_block_mses

    for mname, kid, plist, _ in roster:
        S = len(plist)
        bmat = np.empty((S, n_blocks), dtype=np.float64)
        overall_mses = []
        bwd_eval_list = []
        pg_nat_list = []
        pg_cor_list = []
        for si, p_arr in enumerate(plist):
            losses, g_tr, _ = run_continuous_real_stream_nb(
                X_eval, Y_eval, is_corrupt, mem.W1, mem.b1, mem.W2, mem.b2, te_ru,
                kid, np.ascontiguousarray(p_arr, dtype=np.float64), rho, ETA_JENA, BLOCK_LEN, True, BURN_IN,
            )
            eval_losses = losses[BURN_IN:eval_end]
            eval_g = g_tr[BURN_IN:eval_end]
            overall_mses.append(float(eval_losses[clean_eval_mask].mean()))
            bwd_eval_list.append(float(eval_g.sum()))
            pg_nat_list.append(float(eval_g[clean_eval_mask].mean()))
            if corrupt_stress:
                pg_cor_list.append(float(eval_g[~clean_eval_mask].mean()))
            for bi, (st, ed) in enumerate(zip(te.block_starts, te.block_ends)):
                bm = is_corrupt[st:ed] == 0
                bmat[si, bi] = float(losses[st:ed][bm].mean())

        block_means_across_seeds = bmat.mean(axis=0)
        seed_means = bmat.mean(axis=1)
        model_metrics[mname] = {
            "overall_clean_mse": float(np.mean(overall_mses)),
            "block_mse_mean": float(bmat.mean()),
            "block_mse_se": float(block_means_across_seeds.std(ddof=1) / np.sqrt(n_blocks)),
            "block_mse_min": float(block_means_across_seeds.min()),
            "block_mse_max": float(block_means_across_seeds.max()),
            "seed_std": float(seed_means.std(ddof=1)) if S > 1 else 0.0,
            "seed_means": [float(v) for v in seed_means],
            "block_means": [float(v) for v in block_means_across_seeds],
            "bwd_calls_eval": float(np.mean(bwd_eval_list)),
            "bwd_ratio_eval": float(np.mean(bwd_eval_list)) / float(eval_end - BURN_IN),
            "p_g_natural": float(np.mean(pg_nat_list)),
            "p_g_corrupt": float(np.mean(pg_cor_list)) if pg_cor_list else None,
            "n_seeds": S,
        }
        block_mats[mname] = bmat
        raw_block_mats[f"jena_{tag}_{rho_tag}__{mname}"] = bmat

    # Block-wise stability comparisons & crossed seed x 28-block bootstrap
    pairs = [
        ("Naive_Persistence", "B1_FixedInterval"),
        ("Naive_Persistence", "Jena_A8_Retrain"),
        ("B1_FixedInterval", "Jena_A8_Retrain"),
        ("B1_FixedInterval", "ZeroShot_T1_A8"),
        ("B1_FixedInterval", "Jena_B6b_PonderTTT_Smooth_ValCal"),
        ("B1_FixedInterval", "Jena_B4_LP"),
        ("B1_FixedInterval", "Jena_A8_NoFrust_Retrain"),
        ("B1_FixedInterval", "Jena_A5_Retrain"),
        ("Jena_B4_LP", "Jena_A8_Retrain"),
        ("Jena_B6b_PonderTTT_Smooth_ValCal", "Jena_A8_Retrain"),
        ("Jena_B6_PonderTTT_ValCal", "Jena_A8_Retrain"),
        ("Jena_B6b_PonderTTT_Smooth_8s", "Jena_A8_Retrain"),
        ("Jena_A8_NoFrust_Retrain", "Jena_A8_Retrain"),
        ("ZeroShot_T1_A8", "Jena_A8_Retrain"),
        ("Jena_A8_Retrain", "B0_AllStep"),
    ]
    comparisons: Dict[str, Any] = {}
    for mA, mB in pairs:
        sh = (src_map[mA] == src_map[mB]) and (src_map[mA] in ("jena", "t1_zs"))
        cb = crossed_point_bootstrap(block_mats[mA], block_mats[mB], shared_seeds=sh, n_boot=10000, rng_seed=20261215)
        # Paired 28-block Wilcoxon signed-rank on seed-averaged block curves
        blk_diff = block_mats[mA].mean(axis=0) - block_mats[mB].mean(axis=0)
        win_blocks = int(np.sum(blk_diff > 0.0))
        try:
            w_p = float(wilcoxon(blk_diff).pvalue)
        except Exception:
            w_p = 1.0
        cb["block_win_rate_B_over_A"] = f"{win_blocks}/{n_blocks}"
        cb["block_win_frac"] = float(win_blocks) / float(n_blocks)
        cb["block_wilcoxon_p"] = w_p
        comparisons[f"{mA}__vs__{mB}"] = cb

    return {
        "regime": tag,
        "rho": rho,
        "n_blocks": n_blocks,
        "eval_hours_total": int(eval_end - BURN_IN),
        "eval_natural_hours": int(clean_eval_mask.sum()),
        "eval_corrupt_hours": int((~clean_eval_mask).sum()),
        "models": model_metrics,
        "comparisons_crossed_boot": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    t_all = time.perf_counter()
    tr, va, te, audit = load_jena_climate(ROOT / "data" / "phase5_real" / "jena_climate_2009_2016.csv")
    print("=== PHASE 5B: Training Jena Controllers (Train 2009-2012 / Val 2013-2014 ONLY) ===", flush=True)

    # 1) Parallel CMA-ES training across 8 seeds x 7 models x 2 rhos = 112 jobs
    jobs: List[Tuple[str, int, float, str]] = []
    for rho in (0.20, 0.35):
        rho_tag = f"rho{int(round(rho * 100))}"
        cdir = str(ROOT / "results" / "phase5" / f"checkpoints_5b_jena_{rho_tag}")
        for mname in JENA_TRAIN_SPECS:
            for s in range(N_SEEDS):
                jobs.append((mname, s, rho, cdir))

    print(f"Dispatching {len(jobs)} Jena CMA-ES jobs across {args.workers} workers...", flush=True)
    t_tr = time.perf_counter()
    done_cnt = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_jena_seed_worker, j) for j in jobs]
        for fut in cf.as_completed(futs):
            rec = fut.result()
            done_cnt += 1
            if done_cnt % 16 == 0 or done_cnt == len(jobs):
                print(
                    f"  [{done_cnt:3d}/{len(jobs)}] rho={rec['rho']:.2f} {rec['model']} s{rec['seed_idx']} "
                    f"val={rec['best_val_mse']:.4f} ({time.perf_counter()-t_tr:.1f}s)",
                    flush=True,
                )

    # 2) Val-only calibration of PonderTTT on Jena Val 2013-2014
    valcal_summary: Dict[str, Any] = {}
    for rho in (0.20, 0.35):
        rho_tag = f"rho{int(round(rho * 100))}"
        cdir = ROOT / "results" / "phase5" / f"checkpoints_5b_jena_{rho_tag}"
        for mname in JENA_VALCAL_SPECS:
            rec = calibrate_jena_ponderttt_valonly(mname, rho, cdir, va)
            valcal_summary[f"{rho_tag}_{mname}"] = rec
            print(f"  [ValCal Jena] {rho_tag} {mname}: val={rec['best_val_mse']:.4f} decoded={rec['ponder_decoded']}", flush=True)

    # 3) Locked Test (2015-2016) Evaluation (Primary Natural + Secondary 20% Sensor-Corruption)
    print("\n=== PHASE 5B: Locked Test (2015-2016) Evaluation ===", flush=True)
    raw_block_mats: Dict[str, np.ndarray] = {}
    evals: Dict[str, Any] = {}
    for rho, stress in [(0.20, False), (0.35, False), (0.20, True)]:
        rho_tag = f"rho{int(round(rho * 100))}"
        key = f"{'stress20' if stress else 'natural'}_{rho_tag}"
        ev = evaluate_jena_test(te, rho=rho, corrupt_stress=stress, raw_block_mats=raw_block_mats)
        evals[key] = ev
        print(f"\n--- Jena Test 2015-2016: {key} ---", flush=True)
        for m in ("Naive_Persistence", "B0_Frozen", "B0_AllStep", "B1_FixedInterval", "B2_OnlineRandom",
                  "Jena_B6_PonderTTT_ValCal", "Jena_B6b_PonderTTT_Smooth_ValCal", "Jena_B4_LP",
                  "ZeroShot_T1_A8", "Jena_A8_NoFrust_Retrain", "Jena_A8_Retrain", "Jena_A5_Retrain"):
            mm = ev["models"][m]
            print(
                f"  {m:34s} | MSE={mm['overall_clean_mse']:.4f} (±blkSE {mm['block_mse_se']:.4f}, sdSeed {mm['seed_std']:.4f}) "
                f"| upd={mm['bwd_ratio_eval']*100:5.1f}%",
                flush=True,
            )

    # 4) Single-Thread Repeated Interleaved Wall-Clock & Controller-Overhead Audit (machine is now quiet!)
    print("\n=== PHASE 5B: Single-Thread Wall-Clock & Controller-Overhead Audit ===", flush=True)
    c20 = ROOT / "results" / "phase5" / "checkpoints_5b_jena_rho20"
    rep_params = {
        "B6_PonderTTT": np.asarray(json.loads((c20 / "Jena_B6_PonderTTT_ValCal.json").read_text(encoding="utf-8"))["params"], dtype=np.float64),
        "B4_LP": np.asarray(json.loads((c20 / "Jena_B4_LP_s0.json").read_text(encoding="utf-8"))["params"], dtype=np.float64),
        "A8_NoFrust": np.asarray(json.loads((c20 / "Jena_A8_NoFrust_Retrain_s0.json").read_text(encoding="utf-8"))["params"], dtype=np.float64),
        "A8_11p": np.asarray(json.loads((c20 / "Jena_A8_Retrain_s0.json").read_text(encoding="utf-8"))["params"], dtype=np.float64),
        "A5_91p": np.asarray(json.loads((c20 / "Jena_A5_Retrain_s0.json").read_text(encoding="utf-8"))["params"], dtype=np.float64),
    }
    timing_audit = run_wallclock_audit(te, rep_params)
    print("\n  [Numba Minimal-Path hidden=32, 17,469 steps, 10x interleaved]:", flush=True)
    for k, v in timing_audit["numba_minimal_path_hidden32"].items():
        print(
            f"    {k:24s} | med={v['median_ms']:6.2f} ms ({v['us_per_step']:5.2f} us/step) "
            f"| upd={v['bwd_ratio']*100:5.1f}% | speedup={v['net_speedup_vs_allstep']:.2f}x | ctrl_tax={v['est_ctrl_tax_pct']:5.1f}%",
            flush=True,
        )
    for cfg_name, cfg in timing_audit["pytorch_cpu_scaling"].items():
        print(f"\n  [PyTorch CPU {cfg_name}]:", flush=True)
        for k, v in cfg.items():
            print(
                f"    {k:18s} | med={v['median_ms']:7.2f} ms ({v['us_per_step']:6.1f} us/step) "
                f"| upd={v['bwd_ratio']*100:5.1f}% | speedup={v['net_speedup_vs_allstep']:.2f}x | ctrl_tax={v['est_ctrl_tax_pct']:5.1f}%",
                flush=True,
            )

    out = {
        "run_id": "IRPN-P5-20261215-01",
        "protocol_file": "PROTOCOL_PHASE5_LOCKED.md",
        "dataset_audit": audit,
        "eta_jena": ETA_JENA,
        "burn_in_hours": BURN_IN,
        "block_len_hours": BLOCK_LEN,
        "valcal_ponderttt_profiles": valcal_summary,
        "evaluations": evals,
        "wallclock_audit": timing_audit,
        "total_elapsed_sec": time.perf_counter() - t_all,
    }
    res_dir = ROOT / "results" / "phase5"
    json_path = res_dir / "phase5b_jena_results.json"
    npz_path = res_dir / "phase5b_jena_block_matrices.npz"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.savez_compressed(npz_path, **raw_block_mats)
    print(f"\nSaved {json_path} and {npz_path} (total {out['total_elapsed_sec']:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
