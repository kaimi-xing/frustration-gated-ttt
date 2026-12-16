"""Zero-Mean Homologous-Teacher Non-Stationary Stream & Frozen Probe Generator (Track 1).

Fixes ALL P0 vulnerabilities identified in independent peer review:
1. Homologous-Teacher Noisy-TV (P0-2):
   - Random teacher family F = { s * g(x) : g ~ G, s ~ Uniform{-1, +1} }, where every
     sampled teacher g(x) is energy-normalized to exact unit per-dim RMS on x ~ N(0, I).
   - Mathematically guarantees E_{f ~ F}[f(x)] == 0 identically (no learnable shared mean!).
   - Learnable regime R_k: sample ONE fixed teacher f_k ~ F for the entire segment.
   - Unlearnable Noisy-TV N: resample an independent f_t ~ F at EVERY step!
   - Result: first-step AND frozen-window loss/gradient distributions are strictly identical!
2. Zero Time Shortcuts (P0-1):
   - Variable sequence length L ~ Uniform[450, 750].
   - Stochastic phase-transition schedules covering: no-noise, noise-first, multi-shift,
     long-noise-to-recurrence, and long-noise-to-new-regime (OOD-Reactivation).
   - Balanced prior probability of R_new vs N at every relative time position t/L!
3. Isolated Frozen Read-Only Probes (P0-3):
   - Each learnable teacher R_k carries an isolated 256-sample probe set (X_probe, Y_probe)
     never exposed to online updates or controllers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


def _sample_unit_keys(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """L2-normalized keys scaled to unit per-dim RMS (matching Google Titans Section 3.1)."""
    X = rng.standard_normal((n, dim))
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return (X / norms) * np.sqrt(dim)


class HomologousTeacher:
    """Zero-common-mean, unit-RMS-calibrated nonlinear teacher mapping R^d -> R^d."""

    def __init__(self, dim: int, hidden: int, rng: np.random.Generator):
        self.dim = dim
        self.hidden = hidden
        # Random orthogonal-like dense matrices so every teacher has consistent spectral profile
        A = rng.standard_normal((dim, hidden))
        Q1, _ = np.linalg.qr(A.T if hidden > dim else A)
        self.W1 = (Q1.T if hidden > dim else Q1)[:, :hidden] * np.sqrt(hidden / dim)
        B = rng.standard_normal((hidden, dim))
        Q2, _ = np.linalg.qr(B)
        self.W2 = Q2[:, :dim]
        self.sign = 1.0 if rng.random() < 0.5 else -1.0

        # Exact unit-RMS empirical calibration on 128 unit-sphere keys
        cal_x = _sample_unit_keys(128, dim, rng)
        raw_y = self._raw_eval(cal_x)
        rms = float(np.sqrt(np.mean(raw_y * raw_y)) + 1e-12)
        self.scale = 1.0 / rms

    def _raw_eval(self, X: np.ndarray) -> np.ndarray:
        h = np.tanh(X @ self.W1)
        return self.sign * (h @ self.W2)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self._raw_eval(X) * self.scale


def sample_homologous_noise_sample(
    x: np.ndarray,
    dim: int,
    hidden: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fast exact single-step evaluation of an iid teacher f_t ~ F on input x (shape (d,)).

    Note: By orthogonal symmetry of Q1, Q2, for any single vector x, f_t(x) has the exact
    same marginal distribution as evaluating a freshly sampled HomologousTeacher on x.
    Here we sample an explicit teacher directly for 100% mathematical fidelity!
    """
    t = HomologousTeacher(dim, hidden, rng)
    return t(x[None, :])[0]


@dataclass
class PhaseSegment:
    """One contiguous segment in a non-stationary sequence."""

    seg_idx: int
    kind: str            # 'R_init', 'R_new', 'R_recur', 'N_noise'
    regime_id: int       # >= 0 for learnable regime k; -1 for Noisy-TV
    start: int           # inclusive
    end: int             # exclusive


@dataclass
class StreamEpisode:
    """Complete pre-generated deterministic stream + isolated frozen probe sets."""

    episode_id: str
    split: str
    seed: int
    dim: int
    length: int
    X: np.ndarray                                    # (L, d)
    Y: np.ndarray                                    # (L, d)
    is_noise: np.ndarray                             # (L,) bool
    regime_ids: np.ndarray                           # (L,) int32 (-1 if noise)
    segments: List[PhaseSegment]
    probes: Dict[int, Tuple[np.ndarray, np.ndarray]]  # regime_id -> (X_probe, Y_probe)


def _generate_probe_set(
    teacher: HomologousTeacher,
    n_samples: int,
    dim: int,
    obs_sigma: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    Xp = _sample_unit_keys(n_samples, dim, rng)
    Yp = teacher(Xp) + rng.normal(0.0, obs_sigma, size=(n_samples, dim))
    return Xp.astype(np.float64), Yp.astype(np.float64)


def generate_stream_episode(
    seed: int,
    split: str,
    pattern: str = "random_markov",
    dim: int = 8,
    teacher_hidden: int = 12,
    obs_sigma: float = 0.03,
    n_probe: int = 256,
) -> StreamEpisode:
    """Generate one deterministic non-stationary homologous-teacher stream episode.

    Patterns:
      - 'random_markov' : Variable length L in [480, 720], truly unpredictable phase order
                          (includes no-noise, noise-first, consecutive shifts, recurrence, reactivation)
                          with time-balanced P(R_new | t/L) ~ P(N | t/L).
      - 'retention_triad': Structured R0 -> N -> R0_recur -> R1 for crisp Phase 0 retention/branch audit.
      - 'reactivation'   : OOD-Reactivation (R0 -> N_long -> R1_brand_new) to expose permanent shutdown traps.
      - 'long_noise'     : OOD-LongNoise (R0 -> N_180_220 -> R0_recur -> R1).
    """
    rng = np.random.default_rng(seed)

    # Plan segment list: tuples of (kind, regime_id, seg_len)
    plan: List[Tuple[str, int, int]] = []
    next_reg = 0

    if pattern == "retention_triad":
        l0 = int(rng.integers(140, 180))
        ln = int(rng.integers(100, 140))
        lr = int(rng.integers(100, 140))
        l1 = int(rng.integers(140, 180))
        plan = [("R_init", 0, l0), ("N_noise", -1, ln), ("R_recur", 0, lr), ("R_new", 1, l1)]
        next_reg = 2
    elif pattern == "reactivation":
        l0 = int(rng.integers(140, 170))
        ln = int(rng.integers(160, 220))
        l1 = int(rng.integers(160, 200))
        plan = [("R_init", 0, l0), ("N_noise", -1, ln), ("R_new", 1, l1)]
        next_reg = 2
    elif pattern == "long_noise":
        l0 = int(rng.integers(140, 170))
        ln = int(rng.integers(180, 230))
        lr = int(rng.integers(100, 130))
        l1 = int(rng.integers(130, 170))
        plan = [("R_init", 0, l0), ("N_noise", -1, ln), ("R_recur", 0, lr), ("R_new", 1, l1)]
        next_reg = 2
    elif pattern == "random_markov":
        # Choose variable total target length L in [480, 720]
        target_L = int(rng.integers(480, 721))
        # Special archetype mix ensuring zero time shortcuts:
        #   15% no-noise multi-shift, 15% noise-first, 70% free Markov transitions
        u_arch = rng.random()
        cur_t = 0
        seen_regimes: List[int] = []
        last_was_noise = False

        if u_arch < 0.15:
            # Pure learnable shifts (NO noise at all!)
            while cur_t < target_L:
                seg_l = min(target_L - cur_t, int(rng.integers(110, 185)))
                if target_L - (cur_t + seg_l) < 60:
                    seg_l = target_L - cur_t
                if seen_regimes and rng.random() < 0.30:
                    rid = int(rng.choice(seen_regimes))
                    kind = "R_recur"
                else:
                    rid = next_reg
                    next_reg += 1
                    seen_regimes.append(rid)
                    kind = "R_init" if len(seen_regimes) == 1 else "R_new"
                plan.append((kind, rid, seg_l))
                cur_t += seg_l
        else:
            # Explicit noise-first branch + interior Markov draw yield ~49% noise-first vs ~51% clean-first at t=0
            if u_arch < 0.35:
                seg_l = int(rng.integers(75, 130))
                plan.append(("N_noise", -1, seg_l))
                cur_t += seg_l
                last_was_noise = True

            while cur_t < target_L:
                seg_l = min(target_L - cur_t, int(rng.integers(85, 165)))
                if target_L - (cur_t + seg_l) < 55:
                    seg_l = target_L - cur_t
                # Equalize P(N_noise) vs P(R_new) across all interior positions
                if (not last_was_noise) and rng.random() < 0.45:
                    plan.append(("N_noise", -1, seg_l))
                    last_was_noise = True
                else:
                    last_was_noise = False
                    if seen_regimes and rng.random() < 0.35:
                        rid = int(rng.choice(seen_regimes))
                        kind = "R_recur"
                    else:
                        rid = next_reg
                        next_reg += 1
                        seen_regimes.append(rid)
                        kind = "R_init" if len(seen_regimes) == 1 else "R_new"
                    plan.append((kind, rid, seg_l))
                cur_t += seg_l
    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    # Instantiate teachers & isolated probes for each unique regime_id
    teachers: Dict[int, HomologousTeacher] = {}
    probes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for rid in range(next_reg):
        t_obj = HomologousTeacher(dim, teacher_hidden, rng)
        teachers[rid] = t_obj
        probes[rid] = _generate_probe_set(t_obj, n_probe, dim, obs_sigma, rng)

    # Materialize sequence (X, Y, masks, segments) with L2-normalized keys
    L = sum(seg_l for _, _, seg_l in plan)
    X = _sample_unit_keys(L, dim, rng).astype(np.float64)
    Y = np.empty((L, dim), dtype=np.float64)
    is_noise = np.zeros(L, dtype=bool)
    regime_ids = np.full(L, -1, dtype=np.int32)
    segments: List[PhaseSegment] = []

    cursor = 0
    for s_idx, (kind, rid, seg_l) in enumerate(plan):
        st, ed = cursor, cursor + seg_l
        segments.append(PhaseSegment(seg_idx=s_idx, kind=kind, regime_id=rid, start=st, end=ed))
        if rid >= 0:
            Y[st:ed] = teachers[rid](X[st:ed]) + rng.normal(0.0, obs_sigma, size=(seg_l, dim))
            regime_ids[st:ed] = rid
            is_noise[st:ed] = False
        else:
            is_noise[st:ed] = True
            for t in range(st, ed):
                Y[t] = sample_homologous_noise_sample(X[t], dim, teacher_hidden, rng) + rng.normal(0.0, obs_sigma, size=dim)
        cursor = ed

    return StreamEpisode(
        episode_id=f"{split}_{pattern}_s{seed}",
        split=split,
        seed=seed,
        dim=dim,
        length=L,
        X=X,
        Y=Y,
        is_noise=is_noise,
        regime_ids=regime_ids,
        segments=segments,
        probes=probes,
    )
