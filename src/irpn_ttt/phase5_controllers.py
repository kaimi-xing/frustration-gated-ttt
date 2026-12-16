"""Phase 5 Controllers & Extended Rollout Engine (A8_NoFrust_Retrain + PonderTTT Dynamic Threshold + Continuous Real-Series Rollout).

Strictly preserves Phase 1/3/4 files untouched while adding:
  - KIND_A8_NOFRUST (8p): Exact structural frustration ablation of A8 (removes frust, s_fast*f, f*b;
    keeps [s_fast, s_slow, lp, b_rem, s_fast*lp, s_fast*b, s_fast*s_slow, bias]) for equal-budget retraining!
  - KIND_B6_PONDERTTT (3p): Dynamic Loss Threshold adapted from PonderTTT (arXiv:2601.00894):
      * Uses raw pre-update forward loss_t > tau_t
      * Maintains EMA empirical update rate r_ema = (1 - gamma) * r_ema + gamma * g_t (init r_ema = rho)
      * Adapts scalar threshold online: tau_{t+1} = clip(tau_t + kappa * (r_ema - rho), 0.02, 4.0)
      * Calibrated strictly on Dev/Val streams (3 scalars: tau0, gamma_raw, kappa_raw)
  - KIND_B6B_PONDERTTT_SMOOTH (3p): Same PonderTTT EMA dynamic threshold applied to smoothed ema_fast
    (stronger smoothed variant to ensure PonderTTT is not unfairly penalized by single-step loss noise).
  - Supports optional `b_init_override` (for clean-step-matched budget sensitivity audit in 5A)
    and custom `eta_const` (for Jena real-world time series eta=0.020) and continuous multi-block
    real-series rollouts (zero reset across 17,470 hourly steps, returning per-block MSEs & exact timing!).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from numba import njit

from .controllers import (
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
    ETA0,
    GRAD_CLIP,
    PackedEpisode,
    _eval_probe_mse_nb,
)

# New Phase 5 controller IDs (non-overlapping with controllers.py 0..16)
KIND_A8_NOFRUST = 20
KIND_B6_PONDERTTT = 21
KIND_B6B_PONDERTTT_SMOOTH = 22


@njit(cache=True)
def _eval_p5_logit_nb(kind_id: int, params: np.ndarray, feats: np.ndarray) -> float:
    if kind_id == KIND_A8_NOFRUST:
        # 8p exact structural ablation of A8 removing ALL 3 frustration terms (f, s_fast*f, f*b)
        s0, s1, lp, b = feats[0], feats[1], feats[3], feats[4]
        return (
            params[0] * s0
            + params[1] * s1
            + params[2] * lp
            + params[3] * b
            + params[4] * (s0 * lp)
            + params[5] * (s0 * b)
            + params[6] * (s0 * s1)
            + params[7]
        )
    return eval_controller_logit_nb(kind_id, params, feats)


@njit(cache=True)
def _ponder_params_nb(params: np.ndarray) -> Tuple[float, float, float]:
    """Map unconstrained 3-vector to positive bounded PonderTTT (tau0, gamma_ema, kappa)."""
    # tau0 in [0.05, 2.50], gamma_ema in [0.01, 0.30], kappa in [0.005, 0.60]
    s0 = 1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, params[0]))))
    s1 = 1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, params[1]))))
    s2 = 1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, params[2]))))
    return 0.05 + 2.45 * s0, 0.01 + 0.29 * s1, 0.005 + 0.595 * s2


@njit(cache=True)
def _run_episode_p5_core_nb(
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
    kind_id: int,
    params: np.ndarray,
    rho: float,
    eta_const: float,
    b_init_override: int,
    compute_probes: bool,
    record_traces: bool,
) -> Tuple[float, float, int, float, float, float, float, int, int, float, float, float, np.ndarray]:
    L, d = X.shape
    h = W1_init.shape[1]
    if b_init_override > 0:
        B_init = b_init_override
        eff_rho = float(B_init) / float(L)
    else:
        B_init = int(np.rint(rho * L))
        if B_init < 1:
            B_init = 1
        eff_rho = rho
    B_rem = B_init
    stride = int(np.rint(1.0 / max(eff_rho, 1e-6)))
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

    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0
    win_buf = np.empty(8, dtype=np.float64)
    win_count = 0

    # PonderTTT dynamic threshold state
    p_tau, p_gamma, p_kappa = 0.5, 0.05, 0.1
    p_r_ema = eff_rho
    if kind_id == KIND_B6_PONDERTTT or kind_id == KIND_B6B_PONDERTTT_SMOOTH:
        p_tau, p_gamma, p_kappa = _ponder_params_nb(params)

    clean_loss_sum = 0.0
    clean_count = 0
    bwd_calls = 0
    upd_clean = 0
    tot_clean = 0
    upd_noise = 0
    tot_noise = 0
    correct_bits = 0
    total_bits = 0

    n_seg = seg_starts.shape[0]
    seg_ptr = 0
    last_clean_rid = -1
    pre_noise_rid = -1
    pre_noise_val = 0.0
    d_noise_sum = 0.0
    pre_noise_sum = 0.0
    post_noise_sum = 0.0
    n_dnoise = 0

    all_losses = np.empty(L, dtype=np.float64)
    g_trace = np.zeros(L, dtype=np.int8) if record_traces else np.zeros(1, dtype=np.int8)

    inv_d = 1.0 / d
    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0

    for t in range(L):
        while seg_ptr + 1 < n_seg and t >= seg_ends[seg_ptr]:
            seg_ptr += 1

        if compute_probes and t == seg_starts[seg_ptr] and seg_is_noise[seg_ptr] == 1 and last_clean_rid >= 0:
            pre_noise_rid = last_clean_rid
            pre_noise_val = _eval_probe_mse_nb(W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid])

        for j in range(h):
            val = b1[j]
            for i in range(d):
                val += X[t, i] * W1[i, j]
            vc = 30.0 if val > 30.0 else (-30.0 if val < -30.0 else val)
            sig = 1.0 / (1.0 + np.exp(-vc))
            a1[j] = val * sig
            da1[j] = sig * (1.0 + val * (1.0 - sig))

        loss_t = 0.0
        is_n = is_noise[t] == 1
        for k in range(d):
            pk = b2[k]
            for j in range(h):
                pk += a1[j] * W2[j, k]
            ek = pk - Y[t, k]
            err[k] = ek
            loss_t += ek * ek
            if not is_n:
                if (pk >= 0.0 and Y[t, k] > 0.0) or (pk < 0.0 and Y[t, k] < 0.0):
                    correct_bits += 1
                total_bits += 1
        loss_t *= inv_d
        all_losses[t] = loss_t

        if not is_n:
            clean_loss_sum += loss_t
            clean_count += 1
            last_clean_rid = int(regime_ids[t])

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

        feats[0] = np.log1p(ema_fast)
        feats[1] = np.log1p(ema_slow)
        feats[2] = frust
        feats[3] = rel_drop
        feats[4] = float(B_rem) / float(B_init)
        feats[5] = float(t) / float(max(1, L - 1))
        feats[6] = np.log1p(w_mean)
        feats[7] = w_std
        feats[8] = np.tanh(w_slope)
        feats[9] = np.log1p(w_lag1)
        s_norm = streak_eff / 20.0
        feats[10] = 1.0 if s_norm > 1.0 else s_norm

        g = 0
        if kind_id == KIND_FROZEN:
            g = 0
        elif kind_id == KIND_ALLSTEP:
            g = 1
        elif kind_id == KIND_REF_PHASE_AWARE:
            g = 1 if (ref_mask[t] == 1 and B_rem > 0) else 0
        elif B_rem > 0:
            if kind_id == KIND_FIXED_INTERVAL:
                g = 1 if (t % stride == 0) else 0
            elif kind_id == KIND_ONLINE_RANDOM:
                p_on = float(B_rem) / float(L - t)
                g = 1 if rand_u[t] < p_on else 0
            elif kind_id == KIND_B6_PONDERTTT:
                g = 1 if loss_t > p_tau else 0
            elif kind_id == KIND_B6B_PONDERTTT_SMOOTH:
                g = 1 if ema_fast > p_tau else 0
            else:
                g = 1 if _eval_p5_logit_nb(kind_id, params, feats) > 0.0 else 0

        # Online PonderTTT EMA threshold update (strictly causal, uses only g_t & target rate)
        if kind_id == KIND_B6_PONDERTTT or kind_id == KIND_B6B_PONDERTTT_SMOOTH:
            p_r_ema = (1.0 - p_gamma) * p_r_ema + p_gamma * float(g)
            p_tau = p_tau + p_kappa * (p_r_ema - eff_rho)
            if p_tau < 0.02:
                p_tau = 0.02
            elif p_tau > 4.0:
                p_tau = 4.0

        if record_traces:
            g_trace[t] = g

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
            if kind_id != KIND_ALLSTEP:
                B_rem -= 1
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
            streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94

        prev_g = g
        if is_n:
            upd_noise += g
            tot_noise += 1
        else:
            upd_clean += g
            tot_clean += 1

        if compute_probes and t == seg_ends[seg_ptr] - 1 and seg_is_noise[seg_ptr] == 1 and pre_noise_rid >= 0:
            post_val = _eval_probe_mse_nb(W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid])
            d_noise_sum += (post_val - pre_noise_val)
            pre_noise_sum += pre_noise_val
            post_noise_sum += post_val
            n_dnoise += 1
            pre_noise_rid = -1

    # Adaptation speed on R_new
    adapt_sum = 0.0
    adapt_reached = 0
    n_rnew = 0
    for si in range(n_seg):
        if seg_is_rnew[si] == 1:
            st, ed = seg_starts[si], seg_ends[si]
            seg_len = ed - st
            n_rnew += 1
            consec = 0
            found = -1
            for offset in range(seg_len):
                pos = st + offset
                w_st = pos - 4 if pos - 4 >= st else st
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
    d_noise_mean = d_noise_sum / float(n_dnoise) if n_dnoise > 0 else 0.0
    p_g_clean = float(upd_clean) / float(max(1, tot_clean))
    p_g_noise = float(upd_noise) / float(tot_noise) if tot_noise > 0 else 0.0
    has_noise = 1 if tot_noise > 0 else 0
    bit_acc = float(correct_bits) / float(max(1, total_bits))
    adapt_rmst = adapt_sum / float(n_rnew) if n_rnew > 0 else -1.0
    adapt_rate = float(adapt_reached) / float(n_rnew) if n_rnew > 0 else -1.0
    return (
        clean_mse, d_noise_mean, n_dnoise, p_g_clean, p_g_noise,
        bit_acc, float(clean_count), has_noise, bwd_calls,
        adapt_rmst, adapt_rate, pre_noise_sum / float(n_dnoise) if n_dnoise > 0 else 0.0,
        g_trace,
    )


def run_episode_p5_nb(
    ep: PackedEpisode,
    kind_id: int,
    params: np.ndarray,
    rho: float,
    eta_const: float = ETA0,
    b_init_override: int = 0,
    compute_probes: bool = True,
    record_traces: bool = False,
) -> Dict[str, object]:
    ref_mask = ep.ref_masks.get(rho)
    if ref_mask is None:
        ref_mask = np.zeros(ep.length, dtype=np.int8)
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    out = _run_episode_p5_core_nb(
        ep.X, ep.Y, ep.is_noise, ep.regime_ids,
        ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew,
        ep.probe_X, ep.probe_Y,
        ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
        ep.rand_u, ref_mask, kind_id, p_arr, float(rho), float(eta_const),
        int(b_init_override), bool(compute_probes), bool(record_traces),
    )
    return {
        "clean_mse": float(out[0]),
        "d_noise": float(out[1]) if int(out[2]) > 0 else None,
        "n_dnoise": int(out[2]),
        "p_g_clean": float(out[3]),
        "p_g_noise": float(out[4]) if int(out[7]) == 1 else None,
        "bit_acc": float(out[5]),
        "clean_steps": int(out[6]),
        "bwd_calls": int(out[8]),
        "adapt_rmst": float(out[9]) if float(out[9]) >= 0.0 else None,
        "adapt_rate": float(out[10]) if float(out[10]) >= 0.0 else None,
        "pre_noise_mse": float(out[11]) if int(out[2]) > 0 else None,
        "g_trace": out[12] if record_traces else None,
    }


def run_batch_p5_clean_mse_nb(
    episodes: List[PackedEpisode],
    kind_id: int,
    params: np.ndarray,
    rho: float,
    eta_const: float = ETA0,
) -> float:
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    total = 0.0
    for ep in episodes:
        ref_mask = ep.ref_masks.get(rho)
        if ref_mask is None:
            ref_mask = np.zeros(ep.length, dtype=np.int8)
        out = _run_episode_p5_core_nb(
            ep.X, ep.Y, ep.is_noise, ep.regime_ids,
            ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew,
            ep.probe_X, ep.probe_Y,
            ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
            ep.rand_u, ref_mask, kind_id, p_arr, float(rho), float(eta_const),
            0, False, False,
        )
        total += float(out[0])
    return total / float(len(episodes))


@njit(cache=True)
def run_continuous_real_stream_nb(
    X: np.ndarray,
    Y: np.ndarray,
    is_corrupt: np.ndarray,
    W1_init: np.ndarray,
    b1_init: np.ndarray,
    W2_init: np.ndarray,
    b2_init: np.ndarray,
    rand_u: np.ndarray,
    kind_id: int,
    params: np.ndarray,
    rho: float,
    eta_const: float,
    block_budget_len: int,
    reset_budget_each_block: bool,
    burn_in: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Continuous real-world online time-series rollout (ZERO memory weight resets across blocks!).

    Budget accounting:
      - If reset_budget_each_block=True:
          * Burn-in segment [0, burn_in) receives proportional ceiling B_burn = max(1, round(rho * burn_in)).
          * Each subsequent evaluation block [burn_in + k*block_budget_len, burn_in + (k+1)*block_budget_len)
            receives an exact aligned per-block ceiling B_block = round(rho * block_budget_len), while
            memory weights (W1, b1, W2, b2), momentum (S), and controller telemetry carry over continuously!
      - If reset_budget_each_block=False: single global budget B_global = round(rho * L) over whole stream.
      - Strictly causal: predict y_hat_t -> observe y_t -> record pre-update MSE -> update telemetry -> gate g_t -> optional update.
    Returns (step_losses, g_trace, total_bwd_calls).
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
    feats = np.empty(11, dtype=np.float64)

    B_block = int(np.rint(rho * block_budget_len)) if reset_budget_each_block else int(np.rint(rho * L))
    if B_block < 1:
        B_block = 1
    if reset_budget_each_block and burn_in > 0:
        B_cur_init = int(np.rint(rho * burn_in))
        if B_cur_init < 1:
            B_cur_init = 1
        cur_period_len = burn_in
    else:
        B_cur_init = B_block
        cur_period_len = block_budget_len if reset_budget_each_block else L
    B_rem = B_cur_init
    stride = int(np.rint(1.0 / max(rho, 1e-6)))
    if stride < 1:
        stride = 1

    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0
    win_buf = np.empty(8, dtype=np.float64)
    win_count = 0

    p_tau, p_gamma, p_kappa = 0.5, 0.05, 0.1
    p_r_ema = rho
    if kind_id == KIND_B6_PONDERTTT or kind_id == KIND_B6B_PONDERTTT_SMOOTH:
        p_tau, p_gamma, p_kappa = _ponder_params_nb(params)

    step_losses = np.empty(L, dtype=np.float64)
    g_trace = np.zeros(L, dtype=np.int8)
    bwd_calls = 0

    inv_d = 1.0 / d
    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0

    for t in range(L):
        if reset_budget_each_block:
            if t < burn_in:
                pos_in_period = t
                rem_in_period = burn_in - t
            else:
                rel_t = t - burn_in
                if rel_t % block_budget_len == 0:
                    B_cur_init = B_block
                    B_rem = B_block
                    cur_period_len = block_budget_len
                pos_in_period = rel_t % block_budget_len
                rem_in_period = block_budget_len - pos_in_period
        else:
            pos_in_period = t
            rem_in_period = L - t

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
        step_losses[t] = loss_t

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

        feats[0] = np.log1p(ema_fast)
        feats[1] = np.log1p(ema_slow)
        feats[2] = frust
        feats[3] = rel_drop
        feats[4] = float(B_rem) / float(B_cur_init)
        feats[5] = float(pos_in_period) / float(max(1, cur_period_len - 1))
        feats[6] = np.log1p(w_mean)
        feats[7] = w_std
        feats[8] = np.tanh(w_slope)
        feats[9] = np.log1p(w_lag1)
        s_norm = streak_eff / 20.0
        feats[10] = 1.0 if s_norm > 1.0 else s_norm

        g = 0
        if kind_id == KIND_FROZEN:
            g = 0
        elif kind_id == KIND_ALLSTEP:
            g = 1
        elif B_rem > 0:
            if kind_id == KIND_FIXED_INTERVAL:
                g = 1 if (pos_in_period % stride == 0) else 0
            elif kind_id == KIND_ONLINE_RANDOM:
                p_on = float(B_rem) / float(max(1, rem_in_period))
                g = 1 if rand_u[t] < p_on else 0
            elif kind_id == KIND_B6_PONDERTTT:
                g = 1 if loss_t > p_tau else 0
            elif kind_id == KIND_B6B_PONDERTTT_SMOOTH:
                g = 1 if ema_fast > p_tau else 0
            else:
                g = 1 if _eval_p5_logit_nb(kind_id, params, feats) > 0.0 else 0

        if kind_id == KIND_B6_PONDERTTT or kind_id == KIND_B6B_PONDERTTT_SMOOTH:
            p_r_ema = (1.0 - p_gamma) * p_r_ema + p_gamma * float(g)
            p_tau = p_tau + p_kappa * (p_r_ema - rho)
            if p_tau < 0.02:
                p_tau = 0.02
            elif p_tau > 4.0:
                p_tau = 4.0

        g_trace[t] = g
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
            if kind_id != KIND_ALLSTEP:
                B_rem -= 1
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
            streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94

        prev_g = g

    return step_losses, g_trace, bwd_calls
