"""Phase 3A: Adaptive Learning-Rate (eta_t) Modulation Engine on Frozen Carrier v1.0.

Strictly adheres to peer review 005 Section 2:
  - Inner momentum (BETA0=0.45), weight decay/forgetting (ALPHA0=5e-4), and GRAD_CLIP=4.0
    are STRICTLY FROZEN identically to Phase 0/1 (no simultaneous multi-knob confounding!).
  - Supports:
      * Fixed-gate (locked Phase 1 A8_ExplicitInteraction 11p checkpoints) + fixed uniform eta
      * Fixed-gate (locked A8) + learned adaptive eta_t modulator (Linear 6p, Bilinear 11p, NoFrust 7p)
      * Fixed-gate (locked A8) + non-causal Oracle_Eta reference (eta_high on clean, eta_low on noise)
      * Co-adapted Joint (11p A8_gate + 11p A8_eta = 22p) vs Uniform Low-Eta Re-tuned A8 Gate (11p)
      * Phase 1 A5_NoBudget (91p), B1_FixedInterval, and Ref_PhaseAware anchors
  - Records full diagnostic suite:
      * CleanMSE (strictly pre-update), Pre-noise Probe MSE, Post-noise Probe MSE, Direct D_noise
      * Adaptation speed (Restricted Mean Time-to-Adapt & Reach Rate on R_new)
      * Post-noise Reactivation MSE, actual backward/write calls (bwd <= B_init)
      * Temporal mean eta_t across clean vs noise (eta_clean, eta_noise) for direct mechanistic proof!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from numba import njit

from .controllers import (
    KIND_A5_NO_BUDGET,
    KIND_A8_EXPLICIT_INTERACTION,
    KIND_ALLSTEP,
    KIND_FIXED_INTERVAL,
    KIND_FROZEN,
    KIND_ONLINE_RANDOM,
    KIND_REF_PHASE_AWARE,
    eval_controller_logit_nb,
)
from .fast_rollout import (
    ADAPT_STREAK,
    ADAPT_THRESH,
    ALPHA0,
    BETA0,
    CARRIER_VERSION,
    DIM,
    ETA0,
    GRAD_CLIP,
    MEM_H,
    TEACHER_H,
    PackedEpisode,
    _eval_probe_mse_nb,
)
from .memory import DeepNeuralMemory

# Adaptive Learning-Rate Modulator Kind IDs
ETA_KIND_FIXED = 0            # Constant eta = eta_const
ETA_KIND_ORACLE_PHASE = 1     # Non-causal reference: eta_max on clean, eta_min on noise
ETA_KIND_LINEAR = 2           # 6p: linear on [s_fast, s_slow, f_t, lp_t, b_rem] + bias
ETA_KIND_BILINEAR = 3         # 11p: same bilinear basis as A8_ExplicitInteraction
ETA_KIND_BILINEAR_NOFRUST = 4 # 7p: 4 linear [s_fast, s_slow, lp, b_rem] + 2 interactions [s_fast*lp, s_fast*s_slow] + bias
ETA_KIND_BILINEAR_NOBUDGET = 5 # 8p: 4 linear [s_fast, s_slow, f_t, lp] + 3 interactions [s_fast*f, s_fast*lp, s_fast*s_slow] + bias


@dataclass(frozen=True)
class Phase3Spec:
    name: str
    gate_kind_id: int
    eta_kind_id: int
    n_gate_params: int
    n_eta_params: int
    eta_min: float
    eta_max: float
    train_gate: bool
    train_eta: bool
    group: str
    description: str


@njit(cache=True)
def _eval_eta_logit_nb(eta_kind_id: int, eta_params: np.ndarray, feats: np.ndarray) -> float:
    s0, s1, f, lp, b = feats[0], feats[1], feats[2], feats[3], feats[4]
    if eta_kind_id == ETA_KIND_LINEAR:
        return (
            eta_params[0] * s0
            + eta_params[1] * s1
            + eta_params[2] * f
            + eta_params[3] * lp
            + eta_params[4] * b
            + eta_params[5]
        )
    if eta_kind_id == ETA_KIND_BILINEAR:
        return (
            eta_params[0] * s0
            + eta_params[1] * s1
            + eta_params[2] * f
            + eta_params[3] * lp
            + eta_params[4] * b
            + eta_params[5] * (s0 * f)
            + eta_params[6] * (s0 * lp)
            + eta_params[7] * (s0 * b)
            + eta_params[8] * (f * b)
            + eta_params[9] * (s0 * s1)
            + eta_params[10]
        )
    if eta_kind_id == ETA_KIND_BILINEAR_NOFRUST:
        return (
            eta_params[0] * s0
            + eta_params[1] * s1
            + eta_params[2] * lp
            + eta_params[3] * b
            + eta_params[4] * (s0 * lp)
            + eta_params[5] * (s0 * s1)
            + eta_params[6]
        )
    if eta_kind_id == ETA_KIND_BILINEAR_NOBUDGET:
        return (
            eta_params[0] * s0
            + eta_params[1] * s1
            + eta_params[2] * f
            + eta_params[3] * lp
            + eta_params[4] * (s0 * f)
            + eta_params[5] * (s0 * lp)
            + eta_params[6] * (s0 * s1)
            + eta_params[7]
        )
    return 0.0


@njit(cache=True)
def _run_episode_p3_core_nb(
    X: np.ndarray,
    Y: np.ndarray,
    is_noise: np.ndarray,
    regime_ids: np.ndarray,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    seg_is_noise: np.ndarray,
    seg_is_rnew: np.ndarray,
    probe_X: np.ndarray,
    probe_Y: np.ndarray,
    W1_init: np.ndarray,
    b1_init: np.ndarray,
    W2_init: np.ndarray,
    b2_init: np.ndarray,
    rand_u: np.ndarray,
    ref_mask: np.ndarray,
    gate_kind_id: int,
    gate_params: np.ndarray,
    eta_kind_id: int,
    eta_params: np.ndarray,
    eta_min: float,
    eta_max: float,
    rho: float,
    compute_probes: bool,
    record_traces: bool,
) -> Tuple[
    float, float, float, int, float, float, float, float, int, int, int,
    float, float, float, int, float, float, np.ndarray, np.ndarray
]:
    L = X.shape[0]
    d = X.shape[1]
    h = W1_init.shape[1]
    B_init = int(np.rint(rho * L))
    if B_init < 1:
        B_init = 1
    B_rem = B_init
    stride = int(np.rint(1.0 / max(rho, 1e-6)))
    if stride < 1:
        stride = 1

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
    feats = np.empty(11, dtype=np.float64)

    # Identical strictly causal online telemetry as Phase 1
    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0
    win_buf = np.empty(8, dtype=np.float64)
    win_count = 0

    clean_loss_sum = 0.0
    clean_count = 0
    all_loss_sum = 0.0
    bwd_calls = 0
    write_calls = 0
    upd_clean = 0
    tot_clean = 0
    upd_noise = 0
    tot_noise = 0
    eta_clean_sum = 0.0
    eta_noise_sum = 0.0

    n_seg = seg_starts.shape[0]
    seg_ptr = 0
    last_clean_rid = -1
    has_seen_noise = False
    pre_noise_rid = -1
    pre_noise_val = 0.0
    d_noise_sum = 0.0
    pre_noise_sum = 0.0
    post_noise_sum = 0.0
    n_dnoise = 0

    react_loss_sum = 0.0
    react_count = 0

    all_losses = np.empty(L, dtype=np.float64)
    g_trace = np.zeros(L, dtype=np.int8) if record_traces else np.zeros(1, dtype=np.int8)
    eta_trace = np.zeros(L, dtype=np.float64) if record_traces else np.zeros(1, dtype=np.float64)

    inv_d = 1.0 / d
    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0

    for t in range(L):
        while seg_ptr + 1 < n_seg and t >= seg_ends[seg_ptr]:
            seg_ptr += 1

        if compute_probes and t == seg_starts[seg_ptr] and seg_is_noise[seg_ptr] == 1 and last_clean_rid >= 0:
            pre_noise_rid = last_clean_rid
            pre_noise_val = _eval_probe_mse_nb(
                W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid]
            )

        # STEP 1: Strictly pre-update forward pass
        for j in range(h):
            val = b1[j]
            for i in range(d):
                val += X[t, i] * W1[i, j]
            vc = val
            if vc > 30.0:
                vc = 30.0
            elif vc < -30.0:
                vc = -30.0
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
        all_losses[t] = loss_t
        all_loss_sum += loss_t

        is_n = is_noise[t] == 1
        if not is_n:
            clean_loss_sum += loss_t
            clean_count += 1
            last_clean_rid = int(regime_ids[t])
            if has_seen_noise and seg_is_rnew[seg_ptr] == 1:
                react_loss_sum += loss_t
                react_count += 1
        else:
            has_seen_noise = True

        # STEP 2: Strictly causal telemetry update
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
            drive = np.tanh(ema_fast / 0.80) * stall
            frust = 0.92 * frust + 0.55 * drive
            if frust < 0.0:
                frust = 0.0
            elif frust > 1.5:
                frust = 1.5
        else:
            frust = 0.97 * frust

        if win_count < 8:
            win_buf[win_count] = loss_t
            win_count += 1
        else:
            for wi in range(7):
                win_buf[wi] = win_buf[wi + 1]
            win_buf[7] = loss_t

        w_mean = 0.0
        for wi in range(win_count):
            w_mean += win_buf[wi]
        w_mean /= win_count
        w_var = 0.0
        for wi in range(win_count):
            dv = win_buf[wi] - w_mean
            w_var += dv * dv
        w_std = np.sqrt(w_var / win_count)
        w_slope = 0.0
        w_lag1 = 0.0
        if win_count >= 2:
            w_slope = (win_buf[win_count - 1] - win_buf[0]) / float(win_count - 1)
            for wi in range(1, win_count):
                w_lag1 += abs(win_buf[wi] - win_buf[wi - 1])
            w_lag1 /= float(win_count - 1)

        b_rem_ratio = float(B_rem) / float(B_init)
        feats[0] = np.log1p(ema_fast)
        feats[1] = np.log1p(ema_slow)
        feats[2] = frust
        feats[3] = rel_drop
        feats[4] = b_rem_ratio
        feats[5] = float(t) / float(max(1, L - 1))
        feats[6] = np.log1p(w_mean)
        feats[7] = w_std
        feats[8] = np.tanh(w_slope)
        feats[9] = np.log1p(w_lag1)
        s_norm = streak_eff / 20.0
        feats[10] = 1.0 if s_norm > 1.0 else s_norm

        # STEP 3: Gate decision g_t in {0, 1}
        g = 0
        if gate_kind_id == KIND_FROZEN:
            g = 0
        elif gate_kind_id == KIND_ALLSTEP:
            g = 1
        elif gate_kind_id == KIND_REF_PHASE_AWARE:
            g = 1 if (ref_mask[t] == 1 and B_rem > 0) else 0
        elif B_rem > 0:
            if gate_kind_id == KIND_FIXED_INTERVAL:
                g = 1 if (t % stride == 0) else 0
            elif gate_kind_id == KIND_ONLINE_RANDOM:
                p_on = float(B_rem) / float(L - t)
                g = 1 if rand_u[t] < p_on else 0
            else:
                g = 1 if eval_controller_logit_nb(gate_kind_id, gate_params, feats) > 0.0 else 0

        # STEP 3b: Adaptive learning-rate modulation eta_t in [eta_min, eta_max]
        eta_t = eta_max
        if eta_kind_id == ETA_KIND_FIXED:
            eta_t = eta_min  # fixed uniform eta passed via eta_min==eta_max
        elif eta_kind_id == ETA_KIND_ORACLE_PHASE:
            eta_t = eta_min if is_n else eta_max
        else:
            el = _eval_eta_logit_nb(eta_kind_id, eta_params, feats)
            if el > 20.0:
                el = 20.0
            elif el < -20.0:
                el = -20.0
            sig_e = 1.0 / (1.0 + np.exp(-el))
            eta_t = eta_min + (eta_max - eta_min) * sig_e

        if record_traces:
            g_trace[t] = g
            eta_trace[t] = eta_t if g == 1 else 0.0

        # STEP 4: Apply update with eta_t (locked ALPHA0, BETA0, GRAD_CLIP) OR strict freeze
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
            eff_eta = eta_t
            if gnorm > GRAD_CLIP:
                eff_eta = eta_t * (GRAD_CLIP / (gnorm + 1e-12))

            for i in range(d):
                for j in range(h):
                    sval = BETA0 * SW1[i, j] - eff_eta * gW1[i, j]
                    SW1[i, j] = sval
                    W1[i, j] = keep * W1[i, j] + sval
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

            write_calls += 1
            if gate_kind_id != KIND_ALLSTEP:
                B_rem -= 1
            streak_eff += 1.0
            if is_n:
                eta_noise_sum += eta_t
            else:
                eta_clean_sum += eta_t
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
            if ema_fast < 0.25:
                streak_eff = 0.0
            else:
                streak_eff *= 0.94

        prev_g = g
        if is_n:
            upd_noise += g
            tot_noise += 1
        else:
            upd_clean += g
            tot_clean += 1

        if compute_probes and t == seg_ends[seg_ptr] - 1 and seg_is_noise[seg_ptr] == 1 and pre_noise_rid >= 0:
            post_val = _eval_probe_mse_nb(
                W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid]
            )
            d_noise_sum += (post_val - pre_noise_val)
            pre_noise_sum += pre_noise_val
            post_noise_sum += post_val
            n_dnoise += 1
            pre_noise_rid = -1

    # Adaptation speed on R_new segments
    adapt_sum = 0.0
    adapt_reached = 0
    n_rnew = 0
    for si in range(n_seg):
        if seg_is_rnew[si] == 1:
            st = seg_starts[si]
            ed = seg_ends[si]
            seg_len = ed - st
            n_rnew += 1
            consec = 0
            found = -1
            for offset in range(seg_len):
                pos = st + offset
                w_st = pos - 4
                if w_st < st:
                    w_st = st
                rm = 0.0
                for q in range(w_st, pos + 1):
                    rm += all_losses[q]
                rm /= float(pos - w_st + 1)
                if offset >= 4 and rm < ADAPT_THRESH:
                    consec += 1
                    if consec >= ADAPT_STREAK:
                        found = offset + 1
                        break
                else:
                    consec = 0
            if found >= 0:
                adapt_sum += float(found)
                adapt_reached += 1
            else:
                adapt_sum += float(seg_len)

    clean_mse = clean_loss_sum / float(max(1, clean_count))
    all_mse = all_loss_sum / float(L)
    d_noise_mean = d_noise_sum / float(n_dnoise) if n_dnoise > 0 else 0.0
    pre_n_mean = pre_noise_sum / float(n_dnoise) if n_dnoise > 0 else 0.0
    post_n_mean = post_noise_sum / float(n_dnoise) if n_dnoise > 0 else 0.0
    p_g_clean = float(upd_clean) / float(max(1, tot_clean))
    p_g_noise = float(upd_noise) / float(tot_noise) if tot_noise > 0 else 0.0
    has_noise = 1 if tot_noise > 0 else 0
    adapt_rmst = adapt_sum / float(n_rnew) if n_rnew > 0 else -1.0
    adapt_rate = float(adapt_reached) / float(n_rnew) if n_rnew > 0 else -1.0
    react_mse = react_loss_sum / float(react_count) if react_count > 0 else -1.0
    eta_clean_mean = eta_clean_sum / float(upd_clean) if upd_clean > 0 else -1.0
    eta_noise_mean = eta_noise_sum / float(upd_noise) if upd_noise > 0 else -1.0

    return (
        clean_mse, all_mse, d_noise_mean, n_dnoise, pre_n_mean, post_n_mean,
        p_g_clean, p_g_noise, has_noise, bwd_calls, write_calls,
        adapt_rmst, adapt_rate, react_mse, react_count,
        eta_clean_mean, eta_noise_mean, g_trace, eta_trace,
    )


def run_episode_p3_nb(
    ep: PackedEpisode,
    gate_kind_id: int,
    gate_params: np.ndarray,
    eta_kind_id: int,
    eta_params: np.ndarray,
    eta_min: float,
    eta_max: float,
    rho: float,
    compute_probes: bool = True,
    record_traces: bool = False,
) -> Dict[str, object]:
    ref_mask = ep.ref_masks.get(rho)
    if ref_mask is None:
        ref_mask = np.zeros(ep.length, dtype=np.int8)
    gp = np.ascontiguousarray(gate_params, dtype=np.float64)
    ep_arr = np.ascontiguousarray(eta_params, dtype=np.float64)
    out = _run_episode_p3_core_nb(
        ep.X, ep.Y, ep.is_noise, ep.regime_ids,
        ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew,
        ep.probe_X, ep.probe_Y,
        ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
        ep.rand_u, ref_mask,
        gate_kind_id, gp, eta_kind_id, ep_arr, float(eta_min), float(eta_max),
        float(rho), bool(compute_probes), bool(record_traces),
    )
    return {
        "clean_mse": float(out[0]),
        "all_mse": float(out[1]),
        "d_noise": float(out[2]) if int(out[3]) > 0 else None,
        "n_dnoise": int(out[3]),
        "pre_noise_mse": float(out[4]) if int(out[3]) > 0 else None,
        "post_noise_mse": float(out[5]) if int(out[3]) > 0 else None,
        "p_g_clean": float(out[6]),
        "p_g_noise": float(out[7]) if int(out[8]) == 1 else None,
        "bwd_calls": int(out[9]),
        "write_calls": int(out[10]),
        "adapt_rmst": float(out[11]) if float(out[11]) >= 0.0 else None,
        "adapt_rate": float(out[12]) if float(out[12]) >= 0.0 else None,
        "react_mse": float(out[13]) if int(out[14]) > 0 else None,
        "eta_clean_mean": float(out[15]) if float(out[15]) >= 0.0 else None,
        "eta_noise_mean": float(out[16]) if float(out[16]) >= 0.0 else None,
        "g_trace": out[17] if record_traces else None,
        "eta_trace": out[18] if record_traces else None,
    }


def run_batch_p3_clean_mse_nb(
    episodes: List[PackedEpisode],
    gate_kind_id: int,
    gate_params: np.ndarray,
    eta_kind_id: int,
    eta_params: np.ndarray,
    eta_min: float,
    eta_max: float,
    rho: float,
) -> float:
    gp = np.ascontiguousarray(gate_params, dtype=np.float64)
    ep_arr = np.ascontiguousarray(eta_params, dtype=np.float64)
    total = 0.0
    for ep in episodes:
        ref_mask = ep.ref_masks.get(rho)
        if ref_mask is None:
            ref_mask = np.zeros(ep.length, dtype=np.int8)
        out = _run_episode_p3_core_nb(
            ep.X, ep.Y, ep.is_noise, ep.regime_ids,
            ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew,
            ep.probe_X, ep.probe_Y,
            ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
            ep.rand_u, ref_mask,
            gate_kind_id, gp, eta_kind_id, ep_arr, float(eta_min), float(eta_max),
            float(rho), False, False,
        )
        total += float(out[0])
    return total / float(len(episodes))
