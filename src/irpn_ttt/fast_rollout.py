"""Numba-Accelerated Exact Tiny-TTT Gate-Only Rollout Engine + Pure-Python Reference Mirror.

Carrier v1.0 (LOCKED from Phase 0):
  - Memory: 2-layer zero-centered SiLU MLP (dim=8, hidden=32, 552 params)
  - Fixed inner optimizer: ETA0=0.065, ALPHA0=5e-4, BETA0=0.45, GRAD_CLIP=4.0
  - Strict step ordering:
      1) Pre-update forward pass -> pred_t, loss_t (recorded into CleanMSE if not noise)
      2) Strictly causal telemetry update (NO access to is_noise, regime_ids, or probes!)
      3) Gate decision g_t in {0, 1} (forced 0 if B_rem <= 0)
      4) If g_t == 1: exact analytic backward + Titans update + B_rem -= 1
         Else: ZERO backward pass, weights STRICTLY FROZEN, passive momentum S *= BETA0
  - Verified against pure-Python DeepNeuralMemory to < 1e-12 numerical parity!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
from numba import njit

from .controllers import (
    KIND_ALLSTEP,
    KIND_B3_SURPRISE_THRESH,
    KIND_FIXED_INTERVAL,
    KIND_FROZEN,
    KIND_ONLINE_RANDOM,
    KIND_REF_PHASE_AWARE,
    eval_controller_logit_nb,
    eval_controller_logit_py,
)
from .memory import DeepNeuralMemory
from .tasks import StreamEpisode

# LOCKED Carrier v1.0 Constants (frozen after Phase 0 audit)
CARRIER_VERSION = "v1.0_phase0_locked"
DIM = 8
TEACHER_H = 12
MEM_H = 32
ETA0 = 0.065
ALPHA0 = 5e-4
BETA0 = 0.45
GRAD_CLIP = 4.0

# Adaptation speed definition (explicit per review 002 Section 5):
# Time from R_new onset until 5-step rolling pre-update MSE < ADAPT_THRESH for 3 consecutive steps;
# censored at segment length (Restricted Mean Time-to-Adapt + Reach Rate).
ADAPT_THRESH = 0.25
ADAPT_STREAK = 3


def compute_ref_phase_aware_mask(ep: StreamEpisode, rho: float) -> np.ndarray:
    """Non-causal Phase-Aware Segment-Quota Reference Strategy (Ref_PhaseAware).

    Allocates B_init = round(rho * L) updates exclusively across need-to-learn clean segments
    proportional to each regime's effective duration (including immediate post-noise recurrence),
    front-loaded at segment onset. Spends 0 updates on Noisy-TV and already-memorized recurrences.
    """
    L = ep.length
    B_init = max(1, int(round(rho * L)))
    mask = np.zeros(L, dtype=np.int8)

    need_segs = []
    cur_mem_rid = -1
    for s in ep.segments:
        if s.kind != "N_noise":
            if s.regime_id != cur_mem_rid:
                need_segs.append(s)
                cur_mem_rid = s.regime_id
    if not need_segs:
        return mask

    weights = []
    for idx_ns, s in enumerate(need_segs):
        w_len = float(s.end - s.start)
        next_start = need_segs[idx_ns + 1].start if idx_ns + 1 < len(need_segs) else L
        for s2 in ep.segments:
            if s.end <= s2.start < next_start and s2.regime_id == s.regime_id:
                w_len += float(s2.end - s2.start)
        weights.append(w_len)
    w_arr = np.array(weights, dtype=np.float64)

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
        active = next_active

    for s in need_segs:
        q = alloc.get(s.seg_idx, 0)
        if q > 0:
            mask[s.start : s.start + q] = 1
    return mask


@dataclass
class PackedEpisode:
    """Contiguous C-layout episode + exact initial memory weights for fast Numba/Python rollouts."""

    episode_id: str
    split: str
    seed: int
    length: int
    dim: int
    X: np.ndarray            # (L, d) float64
    Y: np.ndarray            # (L, d) float64
    is_noise: np.ndarray     # (L,) int8
    regime_ids: np.ndarray   # (L,) int32
    seg_starts: np.ndarray   # (S,) int32
    seg_ends: np.ndarray     # (S,) int32
    seg_is_noise: np.ndarray # (S,) int8
    seg_is_rnew: np.ndarray  # (S,) int8 (1 for R_new, 0 otherwise)
    seg_rids: np.ndarray     # (S,) int32
    # Probes stacked by regime_id (0..R-1)
    probe_X: np.ndarray      # (R, n_probe, d) float64
    probe_Y: np.ndarray      # (R, n_probe, d) float64
    # Deterministic initial memory weights
    W1_init: np.ndarray
    b1_init: np.ndarray
    W2_init: np.ndarray
    b2_init: np.ndarray
    # Deterministic uniforms for OnlineRandom so paired streams share exact RNG stream
    rand_u: np.ndarray       # (L,) float64
    # Precomputed non-causal reference masks
    ref_masks: Dict[float, np.ndarray]


def pack_episode(ep: StreamEpisode, rhos: Tuple[float, ...] = (0.35, 0.20)) -> PackedEpisode:
    mem0 = DeepNeuralMemory(dim=ep.dim, hidden=MEM_H, seed=ep.seed % 100000)
    n_reg = max(1, len(ep.probes))
    n_probe = next(iter(ep.probes.values()))[0].shape[0] if ep.probes else 1
    pX = np.zeros((n_reg, n_probe, ep.dim), dtype=np.float64)
    pY = np.zeros((n_reg, n_probe, ep.dim), dtype=np.float64)
    for rid, (xp, yp) in ep.probes.items():
        pX[rid] = xp
        pY[rid] = yp

    n_seg = len(ep.segments)
    seg_starts = np.array([s.start for s in ep.segments], dtype=np.int32)
    seg_ends = np.array([s.end for s in ep.segments], dtype=np.int32)
    seg_is_noise = np.array([1 if s.kind == "N_noise" else 0 for s in ep.segments], dtype=np.int8)
    seg_is_rnew = np.array([1 if s.kind == "R_new" else 0 for s in ep.segments], dtype=np.int8)
    seg_rids = np.array([s.regime_id for s in ep.segments], dtype=np.int32)

    rng_u = np.random.default_rng(ep.seed * 131 + 7)
    rand_u = rng_u.random(ep.length).astype(np.float64)
    ref_masks = {r: compute_ref_phase_aware_mask(ep, r) for r in rhos}

    return PackedEpisode(
        episode_id=ep.episode_id,
        split=ep.split,
        seed=ep.seed,
        length=ep.length,
        dim=ep.dim,
        X=np.ascontiguousarray(ep.X, dtype=np.float64),
        Y=np.ascontiguousarray(ep.Y, dtype=np.float64),
        is_noise=np.ascontiguousarray(ep.is_noise.astype(np.int8)),
        regime_ids=np.ascontiguousarray(ep.regime_ids, dtype=np.int32),
        seg_starts=seg_starts,
        seg_ends=seg_ends,
        seg_is_noise=seg_is_noise,
        seg_is_rnew=seg_is_rnew,
        seg_rids=seg_rids,
        probe_X=np.ascontiguousarray(pX, dtype=np.float64),
        probe_Y=np.ascontiguousarray(pY, dtype=np.float64),
        W1_init=mem0.W1.copy(),
        b1_init=mem0.b1.copy(),
        W2_init=mem0.W2.copy(),
        b2_init=mem0.b2.copy(),
        rand_u=rand_u,
        ref_masks=ref_masks,
    )


@njit(cache=True)
def _eval_probe_mse_nb(
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    Xp: np.ndarray,
    Yp: np.ndarray,
) -> float:
    n = Xp.shape[0]
    d = Xp.shape[1]
    h = W1.shape[1]
    total = 0.0
    a1 = np.empty(h, dtype=np.float64)
    for idx in range(n):
        for j in range(h):
            val = b1[j]
            for i in range(d):
                val += Xp[idx, i] * W1[i, j]
            vc = val
            if vc > 30.0:
                vc = 30.0
            elif vc < -30.0:
                vc = -30.0
            sig = 1.0 / (1.0 + np.exp(-vc))
            a1[j] = val * sig
        for k in range(d):
            pred_k = b2[k]
            for j in range(h):
                pred_k += a1[j] * W2[j, k]
            diff = pred_k - Yp[idx, k]
            total += diff * diff
    return total / (n * d)


@njit(cache=True)
def _run_episode_core_nb(
    X: np.ndarray,
    Y: np.ndarray,
    is_noise: np.ndarray,
    regime_ids: np.ndarray,
    seg_starts: np.ndarray,
    seg_ends: np.ndarray,
    seg_is_noise: np.ndarray,
    seg_is_rnew: np.ndarray,
    seg_rids: np.ndarray,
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
    compute_probes: bool,
    record_traces: bool,
) -> Tuple[
    float, float, float, int, float, float, float, float, int, int, int,
    float, float, float, int, np.ndarray, np.ndarray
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

    # Working memory weights & Titans momentum
    W1 = W1_init.copy()
    b1 = b1_init.copy()
    W2 = W2_init.copy()
    b2 = b2_init.copy()
    SW1 = np.zeros_like(W1)
    Sb1 = np.zeros_like(b1)
    SW2 = np.zeros_like(W2)
    Sb2 = np.zeros_like(b2)

    # Scratch arrays (zero heap allocation inside step loop)
    a1 = np.empty(h, dtype=np.float64)
    da1 = np.empty(h, dtype=np.float64)
    err = np.empty(d, dtype=np.float64)
    d_err = np.empty(d, dtype=np.float64)
    d_h1 = np.empty(h, dtype=np.float64)
    gW1 = np.empty((d, h), dtype=np.float64)
    gW2 = np.empty((h, d), dtype=np.float64)
    feats = np.empty(11, dtype=np.float64)

    # Strictly causal online telemetry state
    ema_fast = 1.0
    ema_slow = 1.0
    frust = 0.0
    prev_g = 0
    streak_eff = 0.0
    win_buf = np.empty(8, dtype=np.float64)
    win_count = 0

    # Metrics accumulators
    clean_loss_sum = 0.0
    clean_count = 0
    all_loss_sum = 0.0
    bwd_calls = 0
    write_calls = 0
    upd_clean = 0
    tot_clean = 0
    upd_noise = 0
    tot_noise = 0

    # Frozen probe tracking around noise segments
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

    # Post-noise reactivation MSE (R_new occurring after at least one noise segment)
    react_loss_sum = 0.0
    react_count = 0

    # Adaptation speed per R_new segment
    all_losses = np.empty(L, dtype=np.float64)
    g_trace = np.zeros(L, dtype=np.int8) if record_traces else np.zeros(1, dtype=np.int8)
    logit_trace = np.zeros(L, dtype=np.float64) if record_traces else np.zeros(1, dtype=np.float64)

    inv_d = 1.0 / d
    two_inv_d = 2.0 / d
    keep = 1.0 - ALPHA0

    for t in range(L):
        # Advance segment pointer
        while seg_ptr + 1 < n_seg and t >= seg_ends[seg_ptr]:
            seg_ptr += 1

        # Pre-noise frozen read-only probe snapshot (invisible to controller!)
        if compute_probes and t == seg_starts[seg_ptr] and seg_is_noise[seg_ptr] == 1 and last_clean_rid >= 0:
            pre_noise_rid = last_clean_rid
            pre_noise_val = _eval_probe_mse_nb(
                W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid]
            )

        # ------------------------------------------------------------------
        # STEP 1: Pre-update forward pass (strictly BEFORE seeing y_t update)
        # ------------------------------------------------------------------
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

        # ------------------------------------------------------------------
        # STEP 2: Strictly causal telemetry update (uses ONLY loss_t & past)
        # ------------------------------------------------------------------
        ema_fast = 0.65 * ema_fast + 0.35 * loss_t
        ema_slow = 0.92 * ema_slow + 0.08 * loss_t
        rel_drop = (ema_slow - ema_fast) / (ema_slow + 0.10)
        if rel_drop > 1.0:
            rel_drop = 1.0
        elif rel_drop < -1.0:
            rel_drop = -1.0

        # Effort-vs-progress frustration update based on outcome of PREVIOUS step's decision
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

        # 8-step sliding loss window stats (ONLY read by B5_HistoryVariance)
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

        # ------------------------------------------------------------------
        # STEP 3: Gate decision g_t in {0, 1}
        # ------------------------------------------------------------------
        g = 0
        logit_t = -1.0
        if kind_id == KIND_FROZEN:
            g = 0
            logit_t = -10.0
        elif kind_id == KIND_ALLSTEP:
            g = 1
            logit_t = 10.0
        elif kind_id == KIND_REF_PHASE_AWARE:
            g = 1 if (ref_mask[t] == 1 and B_rem > 0) else 0
            logit_t = 10.0 if g == 1 else -10.0
        elif B_rem > 0:
            if kind_id == KIND_FIXED_INTERVAL:
                g = 1 if (t % stride == 0) else 0
                logit_t = 1.0 if g == 1 else -1.0
            elif kind_id == KIND_ONLINE_RANDOM:
                p_on = float(B_rem) / float(L - t)
                g = 1 if rand_u[t] < p_on else 0
                logit_t = p_on - 0.5
            else:
                logit_t = eval_controller_logit_nb(kind_id, params, feats)
                g = 1 if logit_t > 0.0 else 0
        else:
            # Budget exhausted: still record logit for VoL calibration if requested
            if record_traces and kind_id >= KIND_B3_SURPRISE_THRESH:
                logit_t = eval_controller_logit_nb(kind_id, params, feats)
            g = 0

        if record_traces:
            g_trace[t] = g
            logit_trace[t] = logit_t

        # ------------------------------------------------------------------
        # STEP 4: Apply exact analytic backward & Titans update OR strict freeze
        # ------------------------------------------------------------------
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
            eff_eta = ETA0
            if gnorm > GRAD_CLIP:
                eff_eta = ETA0 * (GRAD_CLIP / (gnorm + 1e-12))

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
            if kind_id != KIND_ALLSTEP:
                B_rem -= 1
            streak_eff += 1.0
        else:
            # Strict freeze: weights untouched, passive momentum decay only!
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

        # Post-noise frozen probe evaluation (invisible to controller!)
        if compute_probes and t == seg_ends[seg_ptr] - 1 and seg_is_noise[seg_ptr] == 1 and pre_noise_rid >= 0:
            post_val = _eval_probe_mse_nb(
                W1, b1, W2, b2, probe_X[pre_noise_rid], probe_Y[pre_noise_rid]
            )
            d_noise_sum += (post_val - pre_noise_val)
            pre_noise_sum += pre_noise_val
            post_noise_sum += post_val
            n_dnoise += 1
            pre_noise_rid = -1

    # Compute Adaptation Speed on R_new segments (Restricted Mean Time-to-Adapt + Reach Rate)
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
                # 5-step rolling pre-update MSE within segment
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
                adapt_sum += float(seg_len)  # right-censored at segment length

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

    return (
        clean_mse, all_mse, d_noise_mean, n_dnoise, pre_n_mean, post_n_mean,
        p_g_clean, p_g_noise, has_noise, bwd_calls, write_calls,
        adapt_rmst, adapt_rate, react_mse, react_count, g_trace, logit_trace
    )


def run_episode_nb(
    ep: PackedEpisode,
    kind_id: int,
    params: np.ndarray,
    rho: float,
    compute_probes: bool = True,
    record_traces: bool = False,
) -> Dict[str, object]:
    """Python wrapper around Numba rollout returning structured metrics dict."""
    ref_mask = ep.ref_masks.get(rho)
    if ref_mask is None:
        ref_mask = np.zeros(ep.length, dtype=np.int8)
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    out = _run_episode_core_nb(
        ep.X, ep.Y, ep.is_noise, ep.regime_ids,
        ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew, ep.seg_rids,
        ep.probe_X, ep.probe_Y,
        ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
        ep.rand_u, ref_mask, kind_id, p_arr, float(rho),
        bool(compute_probes), bool(record_traces),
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
        "g_trace": out[15] if record_traces else None,
        "logit_trace": out[16] if record_traces else None,
    }


def run_batch_clean_mse_nb(
    episodes: List[PackedEpisode],
    kind_id: int,
    params: np.ndarray,
    rho: float,
) -> float:
    """Fast fitness evaluation (mean Clean-Phase MSE across a batch of packed episodes; probes skipped)."""
    p_arr = np.ascontiguousarray(params, dtype=np.float64)
    total = 0.0
    for ep in episodes:
        ref_mask = ep.ref_masks.get(rho)
        if ref_mask is None:
            ref_mask = np.zeros(ep.length, dtype=np.int8)
        out = _run_episode_core_nb(
            ep.X, ep.Y, ep.is_noise, ep.regime_ids,
            ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew, ep.seg_rids,
            ep.probe_X, ep.probe_Y,
            ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
            ep.rand_u, ref_mask, kind_id, p_arr, float(rho),
            False, False,
        )
        total += float(out[0])
    return total / float(len(episodes))


def run_matched_random_nb(
    ep: PackedEpisode,
    target_updates: int,
    rho: float,
    seed: int = 0,
) -> Dict[str, object]:
    """Post-hoc MatchedRandom control: distributes EXACTLY `target_updates` uniformly at random."""
    rng = np.random.default_rng(ep.seed * 997 + seed)
    L = ep.length
    u = min(max(0, int(target_updates)), L)
    mask = np.zeros(L, dtype=np.int8)
    if u > 0:
        chosen = rng.choice(L, size=u, replace=False)
        mask[chosen] = 1
    p_empty = np.zeros(1, dtype=np.float64)
    # Reuse KIND_REF_PHASE_AWARE path with our exact random mask & full B_init >= u
    out = _run_episode_core_nb(
        ep.X, ep.Y, ep.is_noise, ep.regime_ids,
        ep.seg_starts, ep.seg_ends, ep.seg_is_noise, ep.seg_is_rnew, ep.seg_rids,
        ep.probe_X, ep.probe_Y,
        ep.W1_init, ep.b1_init, ep.W2_init, ep.b2_init,
        ep.rand_u, mask, KIND_REF_PHASE_AWARE, p_empty, max(rho, float(u) / float(L) + 0.01),
        True, False,
    )
    return {
        "clean_mse": float(out[0]),
        "d_noise": float(out[2]) if int(out[3]) > 0 else None,
        "p_g_clean": float(out[6]),
        "p_g_noise": float(out[7]) if int(out[8]) == 1 else None,
        "bwd_calls": int(out[9]),
    }


def run_episode_py(
    ep: PackedEpisode,
    kind_id: int,
    params: np.ndarray,
    rho: float,
) -> Dict[str, object]:
    """Pure-Python reference rollout using DeepNeuralMemory directly (for strict < 1e-12 unit-test parity)."""
    mem = DeepNeuralMemory(dim=ep.dim, hidden=MEM_H, seed=0)
    mem.W1 = ep.W1_init.copy()
    mem.b1 = ep.b1_init.copy()
    mem.W2 = ep.W2_init.copy()
    mem.b2 = ep.b2_init.copy()

    L = ep.length
    B_init = max(1, int(np.rint(rho * L)))
    B_rem = B_init
    stride = max(1, int(np.rint(1.0 / max(rho, 1e-6))))
    ref_mask = ep.ref_masks.get(rho, np.zeros(L, dtype=np.int8))

    ema_fast, ema_slow, frust = 1.0, 1.0, 0.0
    prev_g = 0
    streak_eff = 0.0
    win: List[float] = []
    clean_losses: List[float] = []
    g_trace = np.zeros(L, dtype=np.int8)
    logit_trace = np.zeros(L, dtype=np.float64)

    for t in range(L):
        _, loss_t, cache = mem.forward_step(ep.X[t], ep.Y[t])
        if ep.is_noise[t] == 0:
            clean_losses.append(loss_t)

        ema_fast = 0.65 * ema_fast + 0.35 * loss_t
        ema_slow = 0.92 * ema_slow + 0.08 * loss_t
        rel_drop = float(np.clip((ema_slow - ema_fast) / (ema_slow + 0.10), -1.0, 1.0))

        if prev_g == 1:
            stall = float(np.clip(0.15 - rel_drop, -0.40, 0.45))
            drive = float(np.tanh(ema_fast / 0.80)) * stall
            frust = float(np.clip(0.92 * frust + 0.55 * drive, 0.0, 1.5))
        else:
            frust = 0.97 * frust

        win.append(loss_t)
        if len(win) > 8:
            win.pop(0)
        w_arr = np.array(win, dtype=np.float64)
        w_mean = float(np.mean(w_arr))
        w_std = float(np.std(w_arr))
        w_slope = float((w_arr[-1] - w_arr[0]) / (len(w_arr) - 1)) if len(w_arr) >= 2 else 0.0
        w_lag1 = float(np.mean(np.abs(np.diff(w_arr)))) if len(w_arr) >= 2 else 0.0

        feats = np.array([
            np.log1p(ema_fast), np.log1p(ema_slow), frust, rel_drop,
            float(B_rem) / float(B_init), float(t) / float(max(1, L - 1)),
            np.log1p(w_mean), w_std, np.tanh(w_slope), np.log1p(w_lag1),
            min(1.0, streak_eff / 20.0),
        ], dtype=np.float64)

        g = 0
        logit_t = -1.0
        if kind_id == KIND_FROZEN:
            g, logit_t = 0, -10.0
        elif kind_id == KIND_ALLSTEP:
            g, logit_t = 1, 10.0
        elif kind_id == KIND_REF_PHASE_AWARE:
            g = 1 if (ref_mask[t] == 1 and B_rem > 0) else 0
            logit_t = 10.0 if g == 1 else -10.0
        elif B_rem > 0:
            if kind_id == KIND_FIXED_INTERVAL:
                g = 1 if (t % stride == 0) else 0
                logit_t = 1.0 if g == 1 else -1.0
            elif kind_id == KIND_ONLINE_RANDOM:
                p_on = float(B_rem) / float(L - t)
                g = 1 if ep.rand_u[t] < p_on else 0
                logit_t = p_on - 0.5
            else:
                logit_t = eval_controller_logit_py(kind_id, params, feats)
                g = 1 if logit_t > 0.0 else 0
        else:
            if kind_id >= KIND_B3_SURPRISE_THRESH:
                logit_t = eval_controller_logit_py(kind_id, params, feats)
            g = 0

        g_trace[t] = g
        logit_trace[t] = logit_t

        if g == 1:
            grads = mem.compute_grads(ep.X[t], cache)
            mem.apply_update(grads, ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
            if kind_id != KIND_ALLSTEP:
                B_rem -= 1
            streak_eff += 1.0
        else:
            mem.skip_step(BETA0)
            streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94

        prev_g = g

    return {
        "clean_mse": float(np.mean(clean_losses)),
        "bwd_calls": mem.acc.backward_calls,
        "write_calls": mem.acc.write_calls,
        "g_trace": g_trace,
        "logit_trace": logit_trace,
        "W1_final": mem.W1.copy(),
    }


def collect_common_reference_vol_samples(
    episodes: List[PackedEpisode],
    rho: float = 0.35,
    h: int = 16,
    stride_sample: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Common-Reference-Trajectory Counterfactual Clean-Utility VoL Dataset (per review 002 Sec 4.3).

    Runs a neutral online probing trajectory (B2_OnlineRandom) across episodes so ALL controllers
    are scored on IDENTICAL states, memory weights, histories, and budgets!
    Returns:
      - feat_matrix   : (M, 11) causal telemetry feature vectors
      - vol_clean     : (M,) Clean-Utility VoL (future clean h-step gain on clean steps;
                        preserved probe P_prev gain on noise steps; NaN if noise-first w/o prior probe)
      - vol_raw_stream: (M,) Raw future h-step stream VoL (kept separately to document zero-shrinkage!)
      - is_noise_arr  : (M,) 0=clean, 1=noise
    """
    feats_list, v_clean_list, v_raw_list, n_list = [], [], [], []

    for ep in episodes:
        mem = DeepNeuralMemory(dim=ep.dim, hidden=MEM_H, seed=0)
        mem.W1 = ep.W1_init.copy()
        mem.b1 = ep.b1_init.copy()
        mem.W2 = ep.W2_init.copy()
        mem.b2 = ep.b2_init.copy()

        L = ep.length
        B_init = max(1, int(np.rint(rho * L)))
        B_rem = B_init
        ema_fast, ema_slow, frust = 1.0, 1.0, 0.0
        prev_g = 0
        streak_eff = 0.0
        win: List[float] = []
        last_clean_rid = -1

        for t in range(L - h):
            _, loss_t, cache = mem.forward_step(ep.X[t], ep.Y[t])
            is_n = ep.is_noise[t] == 1
            if not is_n:
                last_clean_rid = int(ep.regime_ids[t])

            ema_fast = 0.65 * ema_fast + 0.35 * loss_t
            ema_slow = 0.92 * ema_slow + 0.08 * loss_t
            rel_drop = float(np.clip((ema_slow - ema_fast) / (ema_slow + 0.10), -1.0, 1.0))

            if prev_g == 1:
                stall = float(np.clip(0.15 - rel_drop, -0.40, 0.45))
                drive = float(np.tanh(ema_fast / 0.80)) * stall
                frust = float(np.clip(0.92 * frust + 0.55 * drive, 0.0, 1.5))
            else:
                frust = 0.97 * frust

            win.append(loss_t)
            if len(win) > 8:
                win.pop(0)
            w_arr = np.array(win, dtype=np.float64)
            w_mean = float(np.mean(w_arr))
            w_std = float(np.std(w_arr))
            w_slope = float((w_arr[-1] - w_arr[0]) / (len(w_arr) - 1)) if len(w_arr) >= 2 else 0.0
            w_lag1 = float(np.mean(np.abs(np.diff(w_arr)))) if len(w_arr) >= 2 else 0.0

            feats = np.array([
                np.log1p(ema_fast), np.log1p(ema_slow), frust, rel_drop,
                float(B_rem) / float(B_init), float(t) / float(max(1, L - 1)),
                np.log1p(w_mean), w_std, np.tanh(w_slope), np.log1p(w_lag1),
                min(1.0, streak_eff / 20.0),
            ], dtype=np.float64)

            # Sample counterfactual ground-truth VoL at stride_sample points while B_rem > 0
            if (t % stride_sample == 0) and (B_rem > 0):
                # Check if future h steps stay inside same clean regime or noise
                m_upd = mem.clone()
                m_skp = mem.clone()
                grads_cf = m_upd.compute_grads(ep.X[t], cache)
                m_upd.apply_update(grads_cf, ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
                m_skp.skip_step(BETA0)

                Xf, Yf = ep.X[t + 1 : t + 1 + h], ep.Y[t + 1 : t + 1 + h]
                v_raw = m_skp.eval_probe_mse(Xf, Yf) - m_upd.eval_probe_mse(Xf, Yf)

                if not is_n:
                    # Clean steps: evaluate on future clean steps in [t+1..t+h] (fallback to current regime probe)
                    clean_mask = ep.is_noise[t + 1 : t + 1 + h] == 0
                    if np.sum(clean_mask) >= 4:
                        v_cln = m_skp.eval_probe_mse(Xf[clean_mask], Yf[clean_mask]) - m_upd.eval_probe_mse(Xf[clean_mask], Yf[clean_mask])
                    else:
                        rid = int(ep.regime_ids[t])
                        v_cln = m_skp.eval_probe_mse(ep.probe_X[rid], ep.probe_Y[rid]) - m_upd.eval_probe_mse(ep.probe_X[rid], ep.probe_Y[rid])
                else:
                    # Noise steps: Clean retention utility on last clean regime's frozen probe!
                    if last_clean_rid >= 0:
                        v_cln = (
                            m_skp.eval_probe_mse(ep.probe_X[last_clean_rid], ep.probe_Y[last_clean_rid])
                            - m_upd.eval_probe_mse(ep.probe_X[last_clean_rid], ep.probe_Y[last_clean_rid])
                        )
                    else:
                        v_cln = np.nan

                feats_list.append(feats)
                v_clean_list.append(v_cln)
                v_raw_list.append(v_raw)
                n_list.append(1 if is_n else 0)

            # Advance reference trajectory using neutral OnlineRandom
            p_on = float(B_rem) / float(L - t)
            g = 1 if (B_rem > 0 and ep.rand_u[t] < p_on) else 0
            if g == 1:
                mem.apply_update(mem.compute_grads(ep.X[t], cache), ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
                B_rem -= 1
                streak_eff += 1.0
            else:
                mem.skip_step(BETA0)
                streak_eff = 0.0 if ema_fast < 0.25 else streak_eff * 0.94
            prev_g = g

    return (
        np.array(feats_list, dtype=np.float64),
        np.array(v_clean_list, dtype=np.float64),
        np.array(v_raw_list, dtype=np.float64),
        np.array(n_list, dtype=np.int8),
    )
