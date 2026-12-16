"""Track 2: Discrete Associative Key-Value Recall Non-Stationary Stream Generator.

Genuinely distinct from Track 1 (continuous smooth nonlinear function regression):
  - Fixed discrete vocabulary of M = 12 unit-sphere keys {k_0, ..., k_{M-1}} in R^d (d = 8).
  - Learnable Regime R_k: a fixed random discrete codebook mapping each key k_m -> bipolar codeword
    v_m^{(k)} in {-1, +1}^d (exact zero mean E[v]=0, exact unit per-dim RMS = 1.0!).
    No smooth functional structure between keys: memory must bind arbitrary discrete key->codeword pairs.
  - Homologous Discrete Noisy-TV N: presents keys from the EXACT SAME discrete vocabulary {k_0..k_{M-1}}
    with fresh i.i.d. random bipolar codewords y_t ~ Uniform{-1, +1}^d at EVERY step!
    * Mathematically guarantees Step-1 distribution identity (zero common mean, exact unit RMS, exact {-1,+1}^d support!).
  - Isolated Frozen Codebook Probe P_k: exact M-entry noiseless dictionary {(k_0, v_0^{(k)}), ..., (k_{M-1}, v_{M-1}^{(k)})}.
  - Evaluates BOTH continuous MSE (compatible with Track 1 telemetry for true zero-shot transfer!)
    AND discrete Bit-Sign Recall Accuracy (fraction of bits sign(pred_j) == y_j) & Exact-Codeword Match!
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .tasks import PhaseSegment, StreamEpisode, _sample_unit_keys


def _sample_discrete_vocabulary(n_keys: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample M well-separated unit-sphere discrete token keys in R^d (norm = sqrt(d))."""
    if n_keys <= dim:
        A = rng.standard_normal((dim, dim))
        Q, _ = np.linalg.qr(A)
        return (Q[:n_keys] * np.sqrt(dim)).astype(np.float64)
    # First `dim` keys form an exact orthonormal basis; remaining keys are uniform unit-sphere vectors
    A = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(A)
    extra = _sample_unit_keys(n_keys - dim, dim, rng)
    keys = np.vstack([Q * np.sqrt(dim), extra])
    return keys.astype(np.float64)


def _sample_bipolar_codebook(n_keys: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Exact discrete bipolar codewords in {-1, +1}^d (zero mean, exact unit per-dim RMS)."""
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_keys, dim))


def generate_track2_episode(
    seed: int,
    split: str,
    pattern: str = "random_markov",
    dim: int = 8,
    n_keys: int = 12,
) -> StreamEpisode:
    """Generate one deterministic Track 2 Discrete Associative Key-Value Recall episode."""
    rng = np.random.default_rng(seed)

    # Identical variable-length Markov / stress-test phase scheduler as Track 1 (zero time shortcut!)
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
        target_L = int(rng.integers(480, 721))
        u_arch = rng.random()
        cur_t = 0
        seen_regimes: List[int] = []
        last_was_noise = False

        if u_arch < 0.15:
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
            if u_arch < 0.35:
                seg_l = int(rng.integers(75, 130))
                plan.append(("N_noise", -1, seg_l))
                cur_t += seg_l
                last_was_noise = True

            while cur_t < target_L:
                seg_l = min(target_L - cur_t, int(rng.integers(85, 165)))
                if target_L - (cur_t + seg_l) < 55:
                    seg_l = target_L - cur_t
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

    # Episode-specific discrete key vocabulary + one fixed discrete codebook per regime
    keys = _sample_discrete_vocabulary(n_keys, dim, rng)  # (M, d)
    codebooks: Dict[int, np.ndarray] = {}
    probes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for rid in range(next_reg):
        cb = _sample_bipolar_codebook(n_keys, dim, rng)  # (M, d) in {-1, +1}
        codebooks[rid] = cb
        # Exact frozen read-only dictionary probe (all M discrete key->value bindings)
        probes[rid] = (keys.copy(), cb.copy())

    L = sum(seg_l for _, _, seg_l in plan)
    X = np.empty((L, dim), dtype=np.float64)
    Y = np.empty((L, dim), dtype=np.float64)
    is_noise = np.zeros(L, dtype=bool)
    regime_ids = np.full(L, -1, dtype=np.int32)
    segments: List[PhaseSegment] = []

    cursor = 0
    for s_idx, (kind, rid, seg_l) in enumerate(plan):
        st, ed = cursor, cursor + seg_l
        segments.append(PhaseSegment(seg_idx=s_idx, kind=kind, regime_id=rid, start=st, end=ed))
        # Balanced random key presentations (cycles of random permutations so every key appears evenly!)
        idx_list: List[np.ndarray] = []
        rem = seg_l
        while rem > 0:
            perm = rng.permutation(n_keys)
            take = min(rem, n_keys)
            idx_list.append(perm[:take])
            rem -= take
        k_idx = np.concatenate(idx_list)
        X[st:ed] = keys[k_idx]
        if rid >= 0:
            Y[st:ed] = codebooks[rid][k_idx]
            regime_ids[st:ed] = rid
            is_noise[st:ed] = False
        else:
            is_noise[st:ed] = True
            Y[st:ed] = _sample_bipolar_codebook(seg_l, dim, rng)
        cursor = ed

    return StreamEpisode(
        episode_id=f"t2_{split}_{pattern}_{seed}",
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
