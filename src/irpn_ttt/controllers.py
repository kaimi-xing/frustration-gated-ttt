"""Unified Gate-Only Controller Architectures & Exact Parameter Accounting (Phase 1 & 2).

All parameter counts match the verified arithmetic from independent peer review (002 Section 4.1):
  - M_IRPN                 : 5 -> 13 -> 1 tanh MLP                   = 92 params
  - A7_AdditiveNonlinear   : 5 x (1 -> 6 -> 1, no out-bias) + 1 bias = 91 params
  - A8_ExplicitInteraction : 5 linear + 5 pairwise + 1 bias          = 11 params
  - A3_Linear              : 5 linear + 1 bias                       =  6 params
  - A2_NoFrustration       : 4 -> 15 -> 1 tanh MLP                   = 91 params
  - A5_NoBudget            : 4 -> 15 -> 1 tanh MLP                   = 91 params
  - A1_SurpriseFamily      : 2 -> 22 -> 1 tanh MLP                   = 89 params
  - A4_BudgetTimeOnly      : 2 -> 22 -> 1 tanh MLP                   = 89 params
  - A6_RemainingBudgetOnly : 1 -> 30 -> 1 tanh MLP                   = 91 params
  - B5_HistoryVariance     : 5 -> 13 -> 1 tanh MLP (raw loss window) = 92 params
  - B4_LearningProgress    : 6-param classical Oudeyer LP + probe    =  6 params
  - B3_SurpriseThresh      : 2-param threshold + budget slope        =  2 params

Feature vector `feats` (length 11, strictly causal, constructed BEFORE g_t decision):
  [0] s_fast       : log1p(ema_fast)                         (fast surprise)
  [1] s_slow       : log1p(ema_slow)                         (slow surprise)
  [2] f_t          : effort-vs-progress frustration in [0,1.5]
  [3] lp_t         : smoothed learning progress in [-1, 1]
  [4] b_rem_ratio  : B_rem / max(1, B_init) in [0, 1]
  [5] time_frac    : t / max(1, L - 1)   (ONLY visible to A4_BudgetTimeOnly!)
  [6] win_mean     : log1p(mean of last <=8 forward losses)  (ONLY B5_HistoryVariance)
  [7] win_std      : std of last <=8 forward losses          (ONLY B5_HistoryVariance)
  [8] win_slope    : linear slope over last <=8 losses       (ONLY B5_HistoryVariance)
  [9] win_lag1     : mean |l_i - l_{i-1}| over window        (ONLY B5_HistoryVariance)
  [10] streak_norm : min(1.0, upd_streak / 20.0)             (ONLY B4_LearningProgress)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from numba import njit


# Integer kind IDs for fast Numba dispatch
KIND_FROZEN = 0
KIND_ALLSTEP = 1
KIND_FIXED_INTERVAL = 2
KIND_ONLINE_RANDOM = 3
KIND_REF_PHASE_AWARE = 4
KIND_B3_SURPRISE_THRESH = 5
KIND_B4_LEARNING_PROGRESS = 6
KIND_B5_HISTORY_VARIANCE = 7
KIND_A1_SURPRISE_FAMILY = 8
KIND_A2_NO_FRUSTRATION = 9
KIND_A3_LINEAR = 10
KIND_A4_BUDGET_TIME_ONLY = 11
KIND_A5_NO_BUDGET = 12
KIND_A6_REM_BUDGET_ONLY = 13
KIND_A7_ADDITIVE_GAM = 14
KIND_A8_EXPLICIT_INTERACTION = 15
KIND_M_IRPN = 16


@dataclass(frozen=True)
class ControllerSpec:
    name: str
    kind_id: int
    n_params: int
    trainable: bool
    group: str
    description: str


CONTROLLER_SPECS: Dict[str, ControllerSpec] = {
    "B0_Frozen": ControllerSpec("B0_Frozen", KIND_FROZEN, 0, False, "ref", "Zero-update lower bound"),
    "B0_AllStep": ControllerSpec("B0_AllStep", KIND_ALLSTEP, 0, False, "ref", "Unbounded 100% update reference"),
    "Ref_PhaseAware": ControllerSpec("Ref_PhaseAware", KIND_REF_PHASE_AWARE, 0, False, "ref", "Non-causal phase-aware segment-quota reference"),
    "B1_FixedInterval": ControllerSpec("B1_FixedInterval", KIND_FIXED_INTERVAL, 0, False, "heuristic", "Deterministic stride round(1/rho)"),
    "B2_OnlineRandom": ControllerSpec("B2_OnlineRandom", KIND_ONLINE_RANDOM, 0, False, "heuristic", "Online budget-conserving Bernoulli B_rem/(L-t)"),
    "B3_SurpriseThresh": ControllerSpec("B3_SurpriseThresh", KIND_B3_SURPRISE_THRESH, 2, True, "heuristic", "Single-dim surprise threshold + budget slope (2p)"),
    "B4_LearningProgress": ControllerSpec("B4_LearningProgress", KIND_B4_LEARNING_PROGRESS, 6, True, "heuristic", "Classical Oudeyer LP probe-and-stall gate (6p)"),
    "B5_HistoryVariance": ControllerSpec("B5_HistoryVariance", KIND_B5_HISTORY_VARIANCE, 92, True, "heuristic", "5->13->1 MLP on raw 8-step loss window + budget (92p)"),
    "A4_BudgetTimeOnly": ControllerSpec("A4_BudgetTimeOnly", KIND_A4_BUDGET_TIME_ONLY, 89, True, "shortcut", "2->22->1 MLP on [b_rem, t/L] shortcut audit (89p)"),
    "A6_RemainingBudgetOnly": ControllerSpec("A6_RemainingBudgetOnly", KIND_A6_REM_BUDGET_ONLY, 91, True, "shortcut", "1->30->1 MLP on [b_rem] only (91p)"),
    "A1_SurpriseFamily": ControllerSpec("A1_SurpriseFamily", KIND_A1_SURPRISE_FAMILY, 89, True, "ablation", "2->22->1 MLP on [s_fast, s_slow] only (89p)"),
    "A2_NoFrustration": ControllerSpec("A2_NoFrustration", KIND_A2_NO_FRUSTRATION, 91, True, "ablation", "4->15->1 MLP on [s_fast, s_slow, lp, b_rem] (91p)"),
    "A5_NoBudget": ControllerSpec("A5_NoBudget", KIND_A5_NO_BUDGET, 91, True, "ablation", "4->15->1 MLP on [s_fast, s_slow, f_t, lp] horizon-free (91p)"),
    "A3_Linear": ControllerSpec("A3_Linear", KIND_A3_LINEAR, 6, True, "interaction", "Linear gate on all 5 signals (6p)"),
    "A7_AdditiveNonlinear": ControllerSpec("A7_AdditiveNonlinear", KIND_A7_ADDITIVE_GAM, 91, True, "interaction", "5x(1->6->1 no out-bias)+1b GAM on all 5 signals (91p)"),
    "A8_ExplicitInteraction": ControllerSpec("A8_ExplicitInteraction", KIND_A8_EXPLICIT_INTERACTION, 11, True, "interaction", "5 linear + 5 pairwise bilinear + 1b on all 5 signals (11p)"),
    "M_IRPN": ControllerSpec("M_IRPN", KIND_M_IRPN, 92, True, "irpn", "Full coupled 5->13->1 MLP on [s_fast, s_slow, f_t, lp, b_rem] (92p)"),
}


@njit(cache=True)
def _eval_mlp_nb(x: np.ndarray, params: np.ndarray, d_in: int, h: int) -> float:
    """Exact 1-hidden-layer tanh MLP: (d_in -> h -> 1), params = (d_in+1)*h + (h+1)."""
    off_W1 = 0
    off_b1 = d_in * h
    off_W2 = off_b1 + h
    off_b2 = off_W2 + h
    out = params[off_b2]
    for j in range(h):
        acc = params[off_b1 + j]
        for i in range(d_in):
            acc += x[i] * params[off_W1 + i * h + j]
        out += np.tanh(acc) * params[off_W2 + j]
    return out


@njit(cache=True)
def eval_controller_logit_nb(kind_id: int, params: np.ndarray, feats: np.ndarray) -> float:
    """Evaluate continuous gating logit (g_t = 1 iff logit > 0.0) in Numba."""
    if kind_id == KIND_B3_SURPRISE_THRESH:
        # s_fast - (tau0 + tau1 * (1 - b_rem)) > 0
        return feats[0] - (params[0] + params[1] * (1.0 - feats[4]))

    if kind_id == KIND_B4_LEARNING_PROGRESS:
        # Classical Oudeyer LP rule:
        # High surprise triggers initial probing (streak < probe_k);
        # after probing, continue ONLY if smoothed learning progress lp_t exceeds threshold!
        s_fast = feats[0]
        lp_t = feats[3]
        b_rem = feats[4]
        streak_n = feats[10]
        # Smoothly parameterized classical gate:
        # Gate opens if surprise above budget-adjusted floor AND (still probing OR positive LP)
        tau_s = params[0] + params[1] * (1.0 - b_rem)
        probe_limit = 0.05 + 0.45 * (1.0 / (1.0 + np.exp(-params[2])))  # in (0.05, 0.50) -> 1..10 steps
        tau_lp = params[3] + params[4] * (1.0 - b_rem)
        reprobe_bias = params[5]
        if s_fast <= tau_s:
            return -1.0 + (s_fast - tau_s)
        if streak_n < probe_limit:
            return 1.0 + (s_fast - tau_s)
        # Past probe window: require LP > tau_lp (with soft reprobe slack)
        return (lp_t - tau_lp) + 0.1 * reprobe_bias * (s_fast - tau_s)

    if kind_id == KIND_B5_HISTORY_VARIANCE:
        x = np.empty(5, dtype=np.float64)
        x[0] = feats[6]  # win_mean
        x[1] = feats[7]  # win_std
        x[2] = feats[8]  # win_slope
        x[3] = feats[9]  # win_lag1
        x[4] = feats[4]  # b_rem_ratio
        return _eval_mlp_nb(x, params, 5, 13)

    if kind_id == KIND_A1_SURPRISE_FAMILY:
        x = np.empty(2, dtype=np.float64)
        x[0] = feats[0]
        x[1] = feats[1]
        return _eval_mlp_nb(x, params, 2, 22)

    if kind_id == KIND_A2_NO_FRUSTRATION:
        x = np.empty(4, dtype=np.float64)
        x[0] = feats[0]
        x[1] = feats[1]
        x[2] = feats[3]
        x[3] = feats[4]
        return _eval_mlp_nb(x, params, 4, 15)

    if kind_id == KIND_A3_LINEAR:
        return (
            params[0] * feats[0]
            + params[1] * feats[1]
            + params[2] * feats[2]
            + params[3] * feats[3]
            + params[4] * feats[4]
            + params[5]
        )

    if kind_id == KIND_A4_BUDGET_TIME_ONLY:
        x = np.empty(2, dtype=np.float64)
        x[0] = feats[4]  # b_rem
        x[1] = feats[5]  # t/L
        return _eval_mlp_nb(x, params, 2, 22)

    if kind_id == KIND_A5_NO_BUDGET:
        x = np.empty(4, dtype=np.float64)
        x[0] = feats[0]
        x[1] = feats[1]
        x[2] = feats[2]
        x[3] = feats[3]
        return _eval_mlp_nb(x, params, 4, 15)

    if kind_id == KIND_A6_REM_BUDGET_ONLY:
        x = np.empty(1, dtype=np.float64)
        x[0] = feats[4]
        return _eval_mlp_nb(x, params, 1, 30)

    if kind_id == KIND_A7_ADDITIVE_GAM:
        # 5 independent 1->6->1 tanh subnets WITHOUT per-subnet output biases + 1 global bias = 5*18 + 1 = 91 params
        out = params[90]
        for k in range(5):
            base = k * 18
            xk = feats[k]
            for j in range(6):
                h_val = np.tanh(xk * params[base + j] + params[base + 6 + j])
                out += h_val * params[base + 12 + j]
        return out

    if kind_id == KIND_A8_EXPLICIT_INTERACTION:
        # 5 linear + 5 bilinear pairwise interactions + 1 bias = 11 params
        s0, s1, f, lp, b = feats[0], feats[1], feats[2], feats[3], feats[4]
        return (
            params[0] * s0
            + params[1] * s1
            + params[2] * f
            + params[3] * lp
            + params[4] * b
            + params[5] * (s0 * f)
            + params[6] * (s0 * lp)
            + params[7] * (s0 * b)
            + params[8] * (f * b)
            + params[9] * (s0 * s1)
            + params[10]
        )

    if kind_id == KIND_M_IRPN:
        x = np.empty(5, dtype=np.float64)
        x[0] = feats[0]
        x[1] = feats[1]
        x[2] = feats[2]
        x[3] = feats[3]
        x[4] = feats[4]
        return _eval_mlp_nb(x, params, 5, 13)

    return -1.0


def eval_controller_logit_py(kind_id: int, params: np.ndarray, feats: np.ndarray) -> float:
    """Pure-Python reference mirror of eval_controller_logit_nb for strict parity testing."""
    def _mlp(x: np.ndarray, p: np.ndarray, d_in: int, h: int) -> float:
        W1 = p[: d_in * h].reshape(d_in, h)
        b1 = p[d_in * h : d_in * h + h]
        W2 = p[d_in * h + h : d_in * h + 2 * h]
        b2 = float(p[d_in * h + 2 * h])
        return float(np.tanh(x @ W1 + b1) @ W2 + b2)

    if kind_id == KIND_B3_SURPRISE_THRESH:
        return float(feats[0] - (params[0] + params[1] * (1.0 - feats[4])))
    if kind_id == KIND_B4_LEARNING_PROGRESS:
        s_fast, lp_t, b_rem, streak_n = float(feats[0]), float(feats[3]), float(feats[4]), float(feats[10])
        tau_s = float(params[0] + params[1] * (1.0 - b_rem))
        probe_limit = float(0.05 + 0.45 / (1.0 + np.exp(-params[2])))
        tau_lp = float(params[3] + params[4] * (1.0 - b_rem))
        reprobe_bias = float(params[5])
        if s_fast <= tau_s:
            return -1.0 + (s_fast - tau_s)
        if streak_n < probe_limit:
            return 1.0 + (s_fast - tau_s)
        return (lp_t - tau_lp) + 0.1 * reprobe_bias * (s_fast - tau_s)
    if kind_id == KIND_B5_HISTORY_VARIANCE:
        return _mlp(np.array([feats[6], feats[7], feats[8], feats[9], feats[4]]), params, 5, 13)
    if kind_id == KIND_A1_SURPRISE_FAMILY:
        return _mlp(feats[:2], params, 2, 22)
    if kind_id == KIND_A2_NO_FRUSTRATION:
        return _mlp(np.array([feats[0], feats[1], feats[3], feats[4]]), params, 4, 15)
    if kind_id == KIND_A3_LINEAR:
        return float(np.dot(params[:5], feats[:5]) + params[5])
    if kind_id == KIND_A4_BUDGET_TIME_ONLY:
        return _mlp(np.array([feats[4], feats[5]]), params, 2, 22)
    if kind_id == KIND_A5_NO_BUDGET:
        return _mlp(feats[:4], params, 4, 15)
    if kind_id == KIND_A6_REM_BUDGET_ONLY:
        return _mlp(np.array([feats[4]]), params, 1, 30)
    if kind_id == KIND_A7_ADDITIVE_GAM:
        out = float(params[90])
        for k in range(5):
            base = k * 18
            w1 = params[base : base + 6]
            b1 = params[base + 6 : base + 12]
            w2 = params[base + 12 : base + 18]
            out += float(np.tanh(feats[k] * w1 + b1) @ w2)
        return out
    if kind_id == KIND_A8_EXPLICIT_INTERACTION:
        s0, s1, f, lp, b = [float(feats[i]) for i in range(5)]
        vec = np.array([s0, s1, f, lp, b, s0 * f, s0 * lp, s0 * b, f * b, s0 * s1], dtype=np.float64)
        return float(np.dot(params[:10], vec) + params[10])
    if kind_id == KIND_M_IRPN:
        return _mlp(feats[:5], params, 5, 13)
    return -1.0
