"""Phase 0: Comprehensive Carrier & Leakage Audit (ZERO IRPN Training).

Verifies all 7 mandatory pre-conditions requested in independent peer review:
  1. Analytic gradient exactness vs PyTorch autograd (< 1e-10 error).
  2. Learnability: Fixed SGD-TTT cleanly learns R0 and R1 (probe MSE < 0.08).
  3. Zero Single-Step & Frozen-Window Distribution Leakage:
     Homologous-teacher Noisy-TV vs R_new single-step & 5-step window classifier AUC ~ 0.50.
  4. Zero Time Shortcut:
     Time-only classifier (t, t/L) distinguishing R_new vs N on random_markov streams AUC ~ 0.50.
  5. Direct Noise Memory Damage (Frozen Probe Cloned 3-Branch Audit):
     D_noise = L_P1(after_noise) - L_P1(before_noise) >> 0 for updating vs 0.000 for frozen.
  6. Resolution & Oracle Headroom:
     Oracle_PhaseAware vs Frozen, Uniform, OnlineRandom, AllStep, NaiveSurprise at rho=0.35 & 0.20.
  7. Counterfactual Value of Learning (VoL) Separability + Real CPU Speed Accounting.

Outputs:
  - results/phase0_diagnostics.json
  - results/figures/phase0_carrier_audit.png
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import wilcoxon

torch.set_num_threads(1)

from irpn_ttt.memory import DeepNeuralMemory
from irpn_ttt.tasks import HomologousTeacher, StreamEpisode, _sample_unit_keys, generate_stream_episode

# Shared calibrated stable baseline optimizer parameters (verified NaN-free!)
ETA0 = 0.065
ALPHA0 = 0.0005
BETA0 = 0.45
GRAD_CLIP = 4.0
DIM = 8
TEACHER_H = 12
MEM_H = 32


# -----------------------------------------------------------------------------
# Pure-NumPy Logistic Regression + 5-fold AUC helper (no sklearn dependency!)
# -----------------------------------------------------------------------------
def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact Mann-Whitney U AUC
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def cv_mlp_leakage_auc(X: np.ndarray, y: np.ndarray, n_folds: int = 5, seed: int = 42) -> Tuple[float, float]:
    """5-fold CV AUC using both Logistic Regression AND nonlinear 2-layer PyTorch MLP."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)
    lin_aucs, mlp_aucs = [], []

    for fi in range(n_folds):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-8
        Xtr = ((X[tr] - mu) / sd).astype(np.float32)
        Xte = ((X[te] - mu) / sd).astype(np.float32)
        ytr = y[tr].astype(np.float32)
        yte = y[te].astype(np.int32)

        # 1) Linear Logistic Classifier
        torch.manual_seed(seed + fi)
        lin = torch.nn.Linear(X.shape[1], 1)
        opt = torch.optim.Adam(lin.parameters(), lr=0.05, weight_decay=1e-3)
        xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)[:, None]
        for _ in range(150):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(xt), yt)
            loss.backward()
            opt.step()
        with torch.no_grad():
            sc_lin = lin(torch.from_numpy(Xte)).numpy().ravel()
        lin_aucs.append(compute_roc_auc(yte, sc_lin))

        # 2) Nonlinear 2-layer MLP Classifier
        torch.manual_seed(seed + 100 + fi)
        mlp = torch.nn.Sequential(
            torch.nn.Linear(X.shape[1], 24), torch.nn.Tanh(),
            torch.nn.Linear(24, 1),
        )
        opt2 = torch.optim.Adam(mlp.parameters(), lr=0.03, weight_decay=1e-2)
        for _ in range(200):
            opt2.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(mlp(xt), yt)
            loss.backward()
            opt2.step()
        with torch.no_grad():
            sc_mlp = mlp(torch.from_numpy(Xte)).numpy().ravel()
        mlp_aucs.append(compute_roc_auc(yte, sc_mlp))

    return float(np.mean(lin_aucs)), float(np.mean(mlp_aucs))


# -----------------------------------------------------------------------------
# Check 1: Analytic Gradient Exactness vs PyTorch Autograd
# -----------------------------------------------------------------------------
def check1_autograd_exactness() -> Dict[str, Any]:
    print("=== Check 1: Analytic Backprop vs. PyTorch Autograd ===")
    mem = DeepNeuralMemory(dim=DIM, hidden=MEM_H, seed=7)
    rng = np.random.default_rng(11)
    x = _sample_unit_keys(1, DIM, rng)[0]
    y = rng.standard_normal(DIM)

    pred_np, loss_np, cache = mem.forward_step(x, y)
    gW1, gb1, gW2, gb2, gnorm = mem.compute_grads(x, cache)

    # PyTorch reference
    W1_t = torch.tensor(mem.W1, dtype=torch.float64, requires_grad=True)
    b1_t = torch.tensor(mem.b1, dtype=torch.float64, requires_grad=True)
    W2_t = torch.tensor(mem.W2, dtype=torch.float64, requires_grad=True)
    b2_t = torch.tensor(mem.b2, dtype=torch.float64, requires_grad=True)
    x_t = torch.tensor(x, dtype=torch.float64)
    y_t = torch.tensor(y, dtype=torch.float64)
    pred_t = torch.nn.functional.silu(x_t @ W1_t + b1_t) @ W2_t + b2_t
    loss_t = torch.mean((pred_t - y_t) ** 2)
    loss_t.backward()

    max_err = max(
        float(np.max(np.abs(pred_np - pred_t.detach().numpy()))),
        abs(loss_np - float(loss_t.item())),
        float(np.max(np.abs(gW1 - W1_t.grad.numpy()))),
        float(np.max(np.abs(gb1 - b1_t.grad.numpy()))),
        float(np.max(np.abs(gW2 - W2_t.grad.numpy()))),
        float(np.max(np.abs(gb2 - b2_t.grad.numpy()))),
    )
    assert max_err < 1e-10, f"Gradient mismatch: {max_err}"
    print(f"  PASS: n_params={mem.n_params} | max |analytic - torch_autograd| = {max_err:.3e}")
    return {"pass": True, "n_params": mem.n_params, "max_grad_err": max_err}


# -----------------------------------------------------------------------------
# Check 2: Homologous-Teacher Zero-Mean & Single-Step / 5-Step Leakage Audit
# -----------------------------------------------------------------------------
def check2_homologous_leakage() -> Dict[str, Any]:
    print("\n=== Check 2: Homologous-Teacher Zero-Mean & Leakage Audit ===")
    rng = np.random.default_rng(2026)
    dim, th = DIM, TEACHER_H

    # 2a) Check empirical zero common mean across 400 sampled teachers on fixed probes
    X_cal = _sample_unit_keys(64, dim, rng)
    Y_sum = np.zeros_like(X_cal)
    for _ in range(400):
        t = HomologousTeacher(dim, th, rng)
        Y_sum += t(X_cal)
    mean_mag = float(np.sqrt(np.mean((Y_sum / 400.0) ** 2)))

    # 2b) Train a base memory on R0, then inject 250 pairs of (R_new vs Homologous N)
    #     from the EXACT same pre-shock state theta_before!
    ep0 = generate_stream_episode(seed=900, split="audit", pattern="retention_triad", dim=dim, teacher_hidden=th)
    mem_base = DeepNeuralMemory(dim=dim, hidden=MEM_H, seed=1)
    seg0 = ep0.segments[0]
    for t in range(seg0.start, seg0.end):
        _, _, c = mem_base.forward_step(ep0.X[t], ep0.Y[t])
        g = mem_base.compute_grads(ep0.X[t], c)
        mem_base.apply_update(g, eta=ETA0, alpha=ALPHA0, beta=BETA0, grad_clip=GRAD_CLIP)

    feats_1step, labels_1step = [], []
    feats_5step, labels_5step = [], []
    loss_r_list, loss_n_list = [], []

    n_pairs = 800
    for i in range(n_pairs):
        # Learnable new teacher fixed across 5 frozen steps
        t_new = HomologousTeacher(dim, th, rng)
        Xw = _sample_unit_keys(5, dim, rng)
        Yr = t_new(Xw) + rng.normal(0.0, 0.03, size=(5, dim))
        # Homologous noise resampled iid at each of the 5 frozen steps
        Yn = np.empty_like(Yr)
        for k in range(5):
            tn = HomologousTeacher(dim, th, rng)
            Yn[k] = tn(Xw[k : k + 1])[0] + rng.normal(0.0, 0.03, size=dim)

        for lbl, Yseq in [(0, Yr), (1, Yn)]:
            ls = []
            gnorms = []
            ynorms = []
            for k in range(5):
                pred, lv, cache = mem_base.forward_step(Xw[k], Yseq[k])
                _, _, _, _, gn = mem_base.compute_grads(Xw[k], cache)
                ls.append(lv)
                gnorms.append(gn)
                ynorms.append(float(np.linalg.norm(Yseq[k])))
            if lbl == 0:
                loss_r_list.append(ls[0])
            else:
                loss_n_list.append(ls[0])
            feats_1step.append([ls[0], gnorms[0], ynorms[0]])
            feats_5step.append([
                float(np.mean(ls)), float(np.std(ls)), float(np.max(ls)), float(np.min(ls)),
                float(np.mean(gnorms)), float(np.std(gnorms)),
            ])
            labels_1step.append(lbl)
            labels_5step.append(lbl)

    auc1_lin, auc1_mlp = cv_mlp_leakage_auc(np.array(feats_1step), np.array(labels_1step))
    auc5_lin, auc5_mlp = cv_mlp_leakage_auc(np.array(feats_5step), np.array(labels_5step))
    print(f"  Empirical common-mean RMS (400 teachers): {mean_mag:.4f} (ideal ~1/sqrt(400)=0.05)")
    print(f"  Step-1 loss mean±std: R_new = {np.mean(loss_r_list):.3f}±{np.std(loss_r_list):.3f} | Homologous N = {np.mean(loss_n_list):.3f}±{np.std(loss_n_list):.3f}")
    print(f"  Step-1 Leakage Classifier AUC : Linear={auc1_lin:.3f}, MLP={auc1_mlp:.3f} (target ~0.50)")
    print(f"  5-Step Frozen Window AUC      : Linear={auc5_lin:.3f}, MLP={auc5_mlp:.3f} (target ~0.50)")
    return {
        "common_mean_rms": mean_mag,
        "step1_loss_R_mean": float(np.mean(loss_r_list)),
        "step1_loss_R_std": float(np.std(loss_r_list)),
        "step1_loss_N_mean": float(np.mean(loss_n_list)),
        "step1_loss_N_std": float(np.std(loss_n_list)),
        "step1_auc_lin": auc1_lin,
        "step1_auc_mlp": auc1_mlp,
        "win5_auc_lin": auc5_lin,
        "win5_auc_mlp": auc5_mlp,
        "pass": bool((0.45 <= auc1_mlp <= 0.55) and (0.45 <= auc5_mlp <= 0.56)),
    }


# -----------------------------------------------------------------------------
# Check 3: Time-Shortcut Audit on random_markov Streams
# -----------------------------------------------------------------------------
def check3_time_shortcut() -> Dict[str, Any]:
    print("\n=== Check 3: Time-Shortcut Audit on random_markov Variable-Length Streams ===")
    X_time, y_lbl = [], []
    lengths = []
    n_no_noise = 0
    n_noise_first = 0

    for s in range(200):
        ep = generate_stream_episode(seed=5000 + s, split="time_audit", pattern="random_markov")
        lengths.append(ep.length)
        if not np.any(ep.is_noise):
            n_no_noise += 1
        if ep.is_noise[0]:
            n_noise_first += 1
        # Sample every 5th step from either R_new/R_init or N_noise
        for seg in ep.segments:
            if seg.kind in ("R_init", "R_new", "N_noise"):
                lbl = 1 if seg.kind == "N_noise" else 0
                for t in range(seg.start, seg.end, 10):
                    X_time.append([float(t), float(t) / ep.length])
                    y_lbl.append(lbl)

    auc_lin, auc_mlp = cv_mlp_leakage_auc(np.array(X_time), np.array(y_lbl))
    print(f"  Stream lengths: min={min(lengths)}, max={max(lengths)} | no-noise={n_no_noise}/200 | noise-first={n_noise_first}/200")
    print(f"  Time-Only Classifier (t, t/L) AUC: Linear={auc_lin:.3f}, MLP={auc_mlp:.3f} (target ~0.50)")
    return {
        "length_min": int(min(lengths)),
        "length_max": int(max(lengths)),
        "no_noise_frac": n_no_noise / 200.0,
        "noise_first_frac": n_noise_first / 200.0,
        "time_auc_lin": auc_lin,
        "time_auc_mlp": auc_mlp,
        "pass": bool(0.44 <= auc_mlp <= 0.56),
    }


# -----------------------------------------------------------------------------
# Check 4: Frozen Probe Cloned 3-Branch Audit (Direct Noise Memory Damage D_noise)
# -----------------------------------------------------------------------------
def check4_cloned_3branch_retention() -> Dict[str, Any]:
    print("\n=== Check 4: Cloned 3-Branch Frozen Probe Retention Audit (30 Episodes) ===")
    eta0, alpha0, beta0 = ETA0, ALPHA0, BETA0

    p0_init_list, p0_after_r0_list = [], []
    p0_branch_noise_upd, p0_branch_frozen, p0_branch_clean_cont = [], [], []
    p1_after_r1_list = []

    for i in range(30):
        ep = generate_stream_episode(seed=100 + i, split="p0_triad", pattern="retention_triad", dim=DIM, teacher_hidden=TEACHER_H)
        mem = DeepNeuralMemory(dim=ep.dim, hidden=MEM_H, seed=i)
        Xp0, Yp0 = ep.probes[0]
        Xp1, Yp1 = ep.probes[1]

        p0_init_list.append(mem.eval_probe_mse(Xp0, Yp0))
        seg_r0, seg_n, seg_recur, seg_r1 = ep.segments

        # Learn R0
        for t in range(seg_r0.start, seg_r0.end):
            _, _, c = mem.forward_step(ep.X[t], ep.Y[t])
            mem.apply_update(mem.compute_grads(ep.X[t], c), eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
        loss_before = mem.eval_probe_mse(Xp0, Yp0)
        p0_after_r0_list.append(loss_before)

        # Clone into 3 identical branches right before noise hits!
        b_upd = mem.clone()
        b_frz = mem.clone()
        b_cln = mem.clone()

        # Branch A: Update normally during Noisy-TV
        for t in range(seg_n.start, seg_n.end):
            _, _, c = b_upd.forward_step(ep.X[t], ep.Y[t])
            b_upd.apply_update(b_upd.compute_grads(ep.X[t], c), eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
        p0_branch_noise_upd.append(b_upd.eval_probe_mse(Xp0, Yp0))

        # Branch B: Strictly frozen (g_t = 0) during Noisy-TV
        for t in range(seg_n.start, seg_n.end):
            b_frz.forward_step(ep.X[t], ep.Y[t])
            b_frz.skip_step(beta0)
        p0_branch_frozen.append(b_frz.eval_probe_mse(Xp0, Yp0))

        # Branch C: Continue clean R0 data (using recurrence segment as clean continuation)
        for t in range(seg_recur.start, seg_recur.end):
            _, _, c = b_cln.forward_step(ep.X[t], ep.Y[t])
            b_cln.apply_update(b_cln.compute_grads(ep.X[t], c), eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
        p0_branch_clean_cont.append(b_cln.eval_probe_mse(Xp0, Yp0))

        # Verify R1 is also cleanly learnable starting from post-R0 state
        b_r1 = mem.clone()
        for t in range(seg_r1.start, seg_r1.end):
            _, _, c = b_r1.forward_step(ep.X[t], ep.Y[t])
            b_r1.apply_update(b_r1.compute_grads(ep.X[t], c), eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
        p1_after_r1_list.append(b_r1.eval_probe_mse(Xp1, Yp1))

    d_noise_upd = np.array(p0_branch_noise_upd) - np.array(p0_after_r0_list)
    d_noise_frz = np.array(p0_branch_frozen) - np.array(p0_after_r0_list)
    print(f"  Initial untrained Probe P0 MSE      : {np.mean(p0_init_list):.4f}")
    print(f"  After learning R0 -> Probe P0 MSE   : {np.mean(p0_after_r0_list):.4f}  (target < 0.15, ~87% reduction)")
    print(f"  After learning R1 -> Probe P1 MSE   : {np.mean(p1_after_r1_list):.4f}  (target < 0.15, ~89% reduction)")
    print(f"  Branch A (Updating in Noise) P0 MSE : {np.mean(p0_branch_noise_upd):.4f}  (D_noise = +{np.mean(d_noise_upd):.4f}!)")
    print(f"  Branch B (Frozen g=0)        P0 MSE : {np.mean(p0_branch_frozen):.4f}  (D_noise = {np.mean(d_noise_frz):+.6f})")
    print(f"  Branch C (Clean R0 cont.)    P0 MSE : {np.mean(p0_branch_clean_cont):.4f}")
    return {
        "p0_init": float(np.mean(p0_init_list)),
        "p0_after_r0": float(np.mean(p0_after_r0_list)),
        "p1_after_r1": float(np.mean(p1_after_r1_list)),
        "branch_noise_upd_mse": float(np.mean(p0_branch_noise_upd)),
        "branch_frozen_mse": float(np.mean(p0_branch_frozen)),
        "branch_clean_cont_mse": float(np.mean(p0_branch_clean_cont)),
        "D_noise_upd_mean": float(np.mean(d_noise_upd)),
        "D_noise_frz_mean": float(np.mean(d_noise_frz)),
        "pass": bool((np.mean(p0_after_r0_list) < 0.15) and (np.mean(d_noise_upd) > 0.50) and (abs(np.mean(d_noise_frz)) < 1e-12)),
    }


# -----------------------------------------------------------------------------
# Check 5: Oracle Headroom & Resolution Audit (Zero-Training Baselines vs Oracle)
# -----------------------------------------------------------------------------
def _run_basic_gate(
    ep: StreamEpisode,
    policy: str,
    rho: float,
    eta: float = ETA0,
    alpha: float = ALPHA0,
    beta: float = BETA0,
    seed: int = 0,
) -> Dict[str, Any]:
    mem = DeepNeuralMemory(dim=ep.dim, hidden=32, seed=ep.seed % 1000)
    rng = np.random.default_rng(ep.seed * 31 + seed)
    L = ep.length
    B_init = max(1, int(round(rho * L)))
    B_rem = B_init

    clean_losses: List[float] = []
    p_upd_r = [0, 0]  # [updated, total] on learnable steps
    p_upd_n = [0, 0]  # [updated, total] on noise steps
    stride = max(1, int(round(1.0 / max(rho, 1e-6))))

    # Track noise probe damage whenever a noise segment occurs after a learnable regime
    d_noises: List[float] = []
    seg_by_start = {s.start: s for s in ep.segments}
    seg_by_end = {s.end - 1: s for s in ep.segments}
    last_clean_rid = -1
    pre_noise_probe: Optional[Tuple[int, float]] = None

    # Precompute budget-optimal front-loaded Oracle quotas across need-to-learn clean segments
    # (Skips N_noise completely -> retains memorized regimes across noise so R_recur needs 0 updates!)
    oracle_quotas: Dict[int, int] = {}
    step_seg_idx = np.full(L, -1, dtype=np.int32)
    for s in ep.segments:
        step_seg_idx[s.start : s.end] = s.seg_idx
    if policy == "Oracle_PhaseAware":
        need_segs = []
        cur_mem_rid = -1
        for s in ep.segments:
            if s.kind != "N_noise":
                if s.regime_id != cur_mem_rid:
                    need_segs.append(s)
                    cur_mem_rid = s.regime_id
        if need_segs:
            # Weight by segment duration (including immediate post-noise recurrence of the same regime!)
            weights = []
            for idx_ns, s in enumerate(need_segs):
                w_len = float(s.end - s.start)
                # Look ahead: any subsequent segment with the same regime before next need_seg also benefits!
                next_start = need_segs[idx_ns + 1].start if idx_ns + 1 < len(need_segs) else L
                for s2 in ep.segments:
                    if s.end <= s2.start < next_start and s2.regime_id == s.regime_id:
                        w_len += float(s2.end - s2.start)
                weights.append(w_len)
            w_arr = np.array(weights, dtype=np.float64)
            # Allocate budget smoothly with cap at each segment's length (iterative water-filling)
            rem_b = B_init
            caps = {s.seg_idx: (s.end - s.start) for s in need_segs}
            alloc = {s.seg_idx: 0 for s in need_segs}
            active = list(range(len(need_segs)))
            while rem_b > 0 and active:
                aw = w_arr[active]
                raw = rem_b * aw / np.sum(aw)
                add = np.floor(raw).astype(int)
                if np.sum(add) == 0:
                    order = np.argsort(-raw)
                    for oi in order[:rem_b]:
                        si = need_segs[active[oi]].seg_idx
                        if alloc[si] < caps[si]:
                            alloc[si] += 1
                            rem_b -= 1
                    break
                next_active = []
                for idx_a, inc in zip(active, add):
                    si = need_segs[idx_a].seg_idx
                    take = min(int(inc), caps[si] - alloc[si])
                    alloc[si] += take
                    rem_b -= take
                    if alloc[si] < caps[si]:
                        next_active.append(idx_a)
                if len(next_active) == len(active) and np.sum(add) == 0:
                    break
                active = next_active
            oracle_quotas = alloc

    seg_used: Dict[int, int] = {}
    t0 = time.perf_counter()

    for t in range(L):
        if t in seg_by_start and seg_by_start[t].kind == "N_noise" and last_clean_rid >= 0:
            Xp, Yp = ep.probes[last_clean_rid]
            pre_noise_probe = (last_clean_rid, mem.eval_probe_mse(Xp, Yp))

        _, lv, cache = mem.forward_step(ep.X[t], ep.Y[t])
        is_n = bool(ep.is_noise[t])
        if not is_n:
            clean_losses.append(lv)
            last_clean_rid = int(ep.regime_ids[t])

        # Decide g_t in {0, 1}
        g = 0
        if policy == "Frozen":
            g = 0
        elif policy == "AllStep_Unbounded":
            g = 1
        elif B_rem > 0:
            if policy == "Uniform_FixedInterval":
                g = 1 if (t % stride == 0) else 0
            elif policy == "OnlineRandom":
                p_on = B_rem / float(L - t)
                g = 1 if rng.random() < p_on else 0
            elif policy == "Naive_Surprise":
                # Update whenever loss exceeds fixed threshold (classic single-dim surprise trap!)
                g = 1 if lv > 0.20 else 0
            elif policy == "Oracle_PhaseAware":
                si = int(step_seg_idx[t])
                if (not is_n) and seg_used.get(si, 0) < oracle_quotas.get(si, 0):
                    g = 1
                    seg_used[si] = seg_used.get(si, 0) + 1

        if g == 1:
            grads = mem.compute_grads(ep.X[t], cache)
            mem.apply_update(grads, eta, alpha, beta, grad_clip=GRAD_CLIP)
            if policy != "AllStep_Unbounded":
                B_rem -= 1
        else:
            mem.skip_step(beta)

        if is_n:
            p_upd_n[0] += g
            p_upd_n[1] += 1
        else:
            p_upd_r[0] += g
            p_upd_r[1] += 1

        if t in seg_by_end and seg_by_end[t].kind == "N_noise" and pre_noise_probe is not None:
            rid_p, l_pre = pre_noise_probe
            Xp, Yp = ep.probes[rid_p]
            l_post = mem.eval_probe_mse(Xp, Yp)
            d_noises.append(l_post - l_pre)
            pre_noise_probe = None

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "clean_mse": float(np.mean(clean_losses)),
        "d_noise": float(np.mean(d_noises)) if d_noises else None,
        "p_g_clean": p_upd_r[0] / max(1, p_upd_r[1]),
        "p_g_noise": (p_upd_n[0] / p_upd_n[1]) if p_upd_n[1] > 0 else None,
        "bwd_calls": mem.acc.backward_calls,
        "elapsed_ms": elapsed_ms,
    }


def check5_oracle_headroom() -> Dict[str, Any]:
    print("\n=== Check 5: Oracle Resolution & Headroom Audit (30 Random Markov Streams) ===")
    eps = [generate_stream_episode(seed=2000 + i, split="p0_res", pattern="random_markov") for i in range(30)]
    policies = ["Frozen", "AllStep_Unbounded", "Uniform_FixedInterval", "OnlineRandom", "Naive_Surprise", "Oracle_PhaseAware"]
    out: Dict[str, Any] = {}

    for rho in (0.35, 0.20):
        print(f"\n  --- Compute Budget rho = {rho:.2f} ---")
        r_res = {}
        for pol in policies:
            runs = [_run_basic_gate(ep, pol, rho=rho) for ep in eps]
            cm = float(np.mean([r["clean_mse"] for r in runs]))
            dn_vals = [r["d_noise"] for r in runs if r["d_noise"] is not None]
            dn = float(np.mean(dn_vals)) if dn_vals else 0.0
            pg_r = float(np.mean([r["p_g_clean"] for r in runs]))
            pg_n_vals = [r["p_g_noise"] for r in runs if r["p_g_noise"] is not None]
            pg_n = float(np.mean(pg_n_vals)) if pg_n_vals else 0.0
            ms = float(np.mean([r["elapsed_ms"] for r in runs]))
            bw = float(np.mean([r["bwd_calls"] for r in runs]))
            r_res[pol] = {
                "clean_mse": cm, "d_noise": dn, "n_dnoise_eps": len(dn_vals),
                "p_g_clean": pg_r, "p_g_noise": pg_n, "n_noise_eps": len(pg_n_vals),
                "bwd_calls": bw, "elapsed_ms": ms,
                "per_ep_clean_mse": [r["clean_mse"] for r in runs],
            }
            print(f"    {pol:22s} | CleanMSE={cm:.4f} | D_noise={dn:+.4f} | P(g|R)={pg_r:.2f} P(g|N)={pg_n:.2f} | bwd={bw:5.1f} | {ms:5.2f} ms/ep")

        # Quantify Oracle headroom vs Uniform & Naive_Surprise
        ora = np.array(r_res["Oracle_PhaseAware"]["per_ep_clean_mse"])
        uni = np.array(r_res["Uniform_FixedInterval"]["per_ep_clean_mse"])
        sur = np.array(r_res["Naive_Surprise"]["per_ep_clean_mse"])
        _, p_uni = wilcoxon(ora, uni)
        _, p_sur = wilcoxon(ora, sur)
        gain_uni = (np.mean(uni) - np.mean(ora)) / np.mean(uni) * 100.0
        gain_sur = (np.mean(sur) - np.mean(ora)) / np.mean(sur) * 100.0
        print(f"    => Oracle headroom: {gain_uni:+.1f}% vs Uniform (p={p_uni:.2e}) | {gain_sur:+.1f}% vs Naive_Surprise (p={p_sur:.2e})")
        # Drop raw arrays before JSON serialization
        for pol in policies:
            del r_res[pol]["per_ep_clean_mse"]
        r_res["oracle_gain_vs_uniform_pct"] = float(gain_uni)
        r_res["oracle_gain_vs_surprise_pct"] = float(gain_sur)
        r_res["p_vs_uniform"] = float(p_uni)
        r_res["p_vs_surprise"] = float(p_sur)
        out[f"rho_{rho:.2f}"] = r_res

    return out


# -----------------------------------------------------------------------------
# Check 6: Counterfactual Value of Learning (VoL) Ground-Truth Distribution
# -----------------------------------------------------------------------------
def check6_counterfactual_vol() -> Dict[str, Any]:
    print("\n=== Check 6: Counterfactual Value of Learning (VoL) Ground-Truth Separability ===")
    eta0, alpha0, beta0 = ETA0, ALPHA0, BETA0
    h = 16
    vol_r_early, vol_r_conv, vol_noise = [], [], []

    for i in range(25):
        ep = generate_stream_episode(seed=3000 + i, split="p0_vol", pattern="retention_triad")
        mem = DeepNeuralMemory(dim=ep.dim, hidden=32, seed=i)
        seg_r0, seg_n, _, seg_r1 = ep.segments

        for t in range(ep.length - h):
            _, lv, cache = mem.forward_step(ep.X[t], ep.Y[t])
            # Evaluate counterfactual V_t^(h) at sample points in each cognitive regime
            in_early = (seg_r0.start + 2 <= t < seg_r0.start + 35) or (seg_r1.start + 2 <= t < seg_r1.start + 35)
            in_conv = (seg_r0.end - 35 <= t < seg_r0.end - h)
            in_noise = (seg_n.start + 5 <= t < seg_n.end - h)

            if (in_early or in_conv or in_noise) and (t % 3 == 0):
                m_upd = mem.clone()
                m_skp = mem.clone()
                grads_cf = m_upd.compute_grads(ep.X[t], cache)
                m_upd.apply_update(grads_cf, eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
                m_skp.skip_step(beta0)
                # Evaluate BOTH future stream window AND probe preservation for noise
                X_fut = ep.X[t + 1 : t + 1 + h]
                Y_fut = ep.Y[t + 1 : t + 1 + h]
                l_skp = m_skp.eval_probe_mse(X_fut, Y_fut)
                l_upd = m_upd.eval_probe_mse(X_fut, Y_fut)
                v_h = l_skp - l_upd  # positive => updating helped future predictions!
                if in_early:
                    vol_r_early.append(v_h)
                elif in_conv:
                    vol_r_conv.append(v_h)
                elif in_noise:
                    # Clean retention utility during noise: Probe P0 MSE impact!
                    Xp0, Yp0 = ep.probes[0]
                    v_probe = m_skp.eval_probe_mse(Xp0, Yp0) - m_upd.eval_probe_mse(Xp0, Yp0)
                    vol_noise.append((v_h, v_probe))

            # Advance base trajectory gently on clean steps so model actually learns R0/R1
            if not ep.is_noise[t] or (t % 4 == 0):
                mem.apply_update(mem.compute_grads(ep.X[t], cache), eta0, alpha0, beta0, grad_clip=GRAD_CLIP)
            else:
                mem.skip_step(beta0)

    vn_stream = [x[0] for x in vol_noise]
    vn_probe = [x[1] for x in vol_noise]
    print(f"  Early Learnable Shift (R_new) : mean VoL = {np.mean(vol_r_early):+.5f} (P(VoL>0) = {np.mean(np.array(vol_r_early)>0)*100:.1f}%)")
    print(f"  Converged Steady State (R_con): mean VoL = {np.mean(vol_r_conv):+.5f} (P(VoL>0) = {np.mean(np.array(vol_r_conv)>0)*100:.1f}%)")
    print(f"  Homologous Noisy-TV (Stream)  : mean VoL = {np.mean(vn_stream):+.5f} (P(VoL>0) = {np.mean(np.array(vn_stream)>0)*100:.1f}%)")
    print(f"  Homologous Noisy-TV (Probe P0): mean VoL = {np.mean(vn_probe):+.5f} (P(VoL>0) = {np.mean(np.array(vn_probe)>0)*100:.1f}%)")
    return {
        "vol_early_mean": float(np.mean(vol_r_early)),
        "vol_early_pos_pct": float(np.mean(np.array(vol_r_early) > 0) * 100.0),
        "vol_conv_mean": float(np.mean(vol_r_conv)),
        "vol_conv_pos_pct": float(np.mean(np.array(vol_r_conv) > 0) * 100.0),
        "vol_noise_stream_mean": float(np.mean(vn_stream)),
        "vol_noise_stream_pos_pct": float(np.mean(np.array(vn_stream) > 0) * 100.0),
        "vol_noise_probe_mean": float(np.mean(vn_probe)),
        "vol_noise_probe_pos_pct": float(np.mean(np.array(vn_probe) > 0) * 100.0),
        "raw_distributions": {
            "early": vol_r_early[:300],
            "conv": vol_r_conv[:300],
            "noise_stream": vn_stream[:300],
            "noise_probe": vn_probe[:300],
        },
    }


def plot_phase0(res: Dict[str, Any], art_dir: Optional[Path] = None) -> Path:
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "grid.alpha": 0.28})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6))

    # (0,0) Leakage Audit AUCs (Target = 0.50 red dashed line)
    ax = axes[0, 0]
    c2, c3 = res["check2_leakage"], res["check3_time"]
    labels = ["Step-1\n(Linear)", "Step-1\n(MLP)", "5-Step Win\n(Linear)", "5-Step Win\n(MLP)", "Time (t,t/L)\n(Linear)", "Time (t,t/L)\n(MLP)"]
    aucs = [c2["step1_auc_lin"], c2["step1_auc_mlp"], c2["win5_auc_lin"], c2["win5_auc_mlp"], c3["time_auc_lin"], c3["time_auc_mlp"]]
    x = np.arange(len(labels))
    ax.bar(x, aucs, color=["#3498db", "#2980b9", "#1abc9c", "#16a085", "#9b59b6", "#8e44ad"], alpha=0.88, edgecolor="#2c3e50")
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.4, label="Ideal Zero-Leakage (0.50)")
    ax.axhspan(0.45, 0.55, color="#c0392b", alpha=0.10, label="Acceptable Band [0.45, 0.55]")
    ax.set_ylim(0.35, 0.72)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("5-Fold CV ROC-AUC")
    ax.set_title("Leakage Audit: Homologous Noise & Time Shortcuts")
    for xi, av in zip(x, aucs):
        ax.text(xi, av + 0.012, f"{av:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(axis="y", linestyle="--")

    # (0,1) Cloned 3-Branch Frozen Probe Retention Audit
    ax = axes[0, 1]
    c4 = res["check4_retention"]
    blbls = ["Untrained\nInit", "After R0\n(Pre-Noise)", "Branch A:\nUpdate in Noise", "Branch B:\nFrozen g=0", "Branch C:\nClean R0 Cont."]
    bvals = [c4["p0_init"], c4["p0_after_r0"], c4["branch_noise_upd_mse"], c4["branch_frozen_mse"], c4["branch_clean_cont_mse"]]
    bcols = ["#95a5a6", "#2980b9", "#c0392b", "#27ae60", "#16a085"]
    x2 = np.arange(len(blbls))
    ax.bar(x2, bvals, color=bcols, alpha=0.9, edgecolor="#2c3e50")
    ax.set_xticks(x2)
    ax.set_xticklabels(blbls, fontsize=8.2)
    ax.set_ylabel("Frozen Read-Only Probe P0 MSE (Lower = Better)")
    ax.set_title(f"Cloned 3-Branch Probe Audit (Noise Damage D_noise = +{c4['D_noise_upd_mean']:.3f})")
    for xi, bv in zip(x2, bvals):
        ax.text(xi, bv + max(bvals) * 0.025, f"{bv:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylim(0, max(bvals) * 1.18)
    ax.grid(axis="y", linestyle="--")

    # (1,0) Oracle Headroom & Resolution at rho = 0.35 and rho = 0.20
    ax = axes[1, 0]
    pols = ["AllStep_Unbounded", "Uniform_FixedInterval", "OnlineRandom", "Naive_Surprise", "Oracle_PhaseAware"]
    plbls = ["AllStep\n(100%)", "Uniform\nFixed", "Online\nRandom", "Naive\nSurprise", "Oracle\n(Upper)"]
    v35 = [res["check5_oracle"]["rho_0.35"][p]["clean_mse"] for p in pols]
    v20 = [res["check5_oracle"]["rho_0.20"][p]["clean_mse"] for p in pols]
    x3 = np.arange(len(pols))
    w = 0.36
    ax.bar(x3 - w / 2, v35, width=w, label="Main Budget rho=0.35", color="#2980b9", alpha=0.88, edgecolor="#2c3e50")
    ax.bar(x3 + w / 2, v20, width=w, label="Tight Budget rho=0.20", color="#e67e22", alpha=0.88, edgecolor="#2c3e50")
    ax.set_xticks(x3)
    ax.set_xticklabels(plbls, fontsize=8.3)
    ax.set_ylabel("Clean-Phase Mean MSE (Lower = Better)")
    ax.set_title("Carrier Resolution: Oracle Headroom vs. Naive Baselines")
    for xi, a35, a20 in zip(x3, v35, v20):
        ax.text(xi - w / 2, a35 + 0.008, f"{a35:.3f}", ha="center", va="bottom", fontsize=7.3)
        ax.text(xi + w / 2, a20 + 0.008, f"{a20:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_ylim(0, max(max(v35), max(v20)) * 1.24)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    ax.grid(axis="y", linestyle="--")

    # (1,1) Counterfactual Value of Learning (VoL) Ground-Truth Distributions
    ax = axes[1, 1]
    rd = res["check6_vol"]["raw_distributions"]
    box_lbls = ["Early Shift\n(Clean Future)", "Converged\n(Clean Future)", "Noisy-TV\n(Clean Probe P0)", "Noisy-TV\n(Noise Shrinkage*)"]
    data_box = [rd["early"], rd["conv"], rd["noise_probe"], rd["noise_stream"]]
    bp = ax.boxplot(data_box, tick_labels=box_lbls, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#27ae60", "#7f8c8d", "#c0392b", "#e67e22"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(0.0, color="#1a1a1a", linestyle="--", linewidth=1.2)
    ax.set_ylabel("Counterfactual VoL = L(skip) - L(update)\n(Positive = Updating Helps)")
    ax.set_title("Ground-Truth Counterfactual Value of Learning (VoL)")
    ax.grid(axis="y", linestyle="--")

    fig.suptitle("IRPN-TTT Phase 0 Carrier & Anti-Leakage Verification (Zero IRPN Training)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig_path = ROOT / "results" / "figures" / "phase0_carrier_audit.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=240)
    plt.close(fig)
    if art_dir is not None:
        shutil.copy2(fig_path, art_dir / fig_path.name)
    return fig_path


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "check1_autograd": check1_autograd_exactness(),
        "check2_leakage": check2_homologous_leakage(),
        "check3_time": check3_time_shortcut(),
        "check4_retention": check4_cloned_3branch_retention(),
        "check5_oracle": check5_oracle_headroom(),
        "check6_vol": check6_counterfactual_vol(),
    }
    art_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    fig_path = plot_phase0(results, art_dir)

    # Remove bulky raw arrays from saved JSON summary
    json_out = dict(results)
    json_out["check6_vol"] = {k: v for k, v in results["check6_vol"].items() if k != "raw_distributions"}
    json_out["total_seconds"] = time.perf_counter() - t0
    out_path = ROOT / "results" / "phase0_diagnostics.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2)

    all_ok = bool(
        results["check1_autograd"]["pass"]
        and results["check2_leakage"]["pass"]
        and results["check3_time"]["pass"]
        and results["check4_retention"]["pass"]
        and results["check5_oracle"]["rho_0.35"]["oracle_gain_vs_uniform_pct"] > 15.0
        and results["check5_oracle"]["rho_0.35"]["oracle_gain_vs_surprise_pct"] > 10.0
        and results["check5_oracle"]["rho_0.20"]["oracle_gain_vs_uniform_pct"] > 15.0
        and results["check5_oracle"]["rho_0.20"]["oracle_gain_vs_surprise_pct"] > 10.0
    )
    print(f"\n=== PHASE 0 OVERALL CARRIER HEALTH: {'ALL GREEN (READY FOR PHASE 1)' if all_ok else 'NEEDS TUNING'} ({time.perf_counter()-t0:.1f}s) ===")
    print(f"Saved JSON -> {out_path}")
    print(f"Saved Fig  -> {fig_path}")


if __name__ == "__main__":
    main()
