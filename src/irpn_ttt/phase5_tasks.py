"""Phase 5 Data & Task Generators:
  1) Controlled Paired Block-Noise Ratio Generator (p_noise in {0%, 10%, 25%, 50%, 75%})
     for Track 2 (Discrete Whole-Codebook Recall, Primary) and Track 1 (Continuous Regression, Replication).
     Within each paired stream group i, ALL 5 noise levels share IDENTICAL total length L_i,
     IDENTICAL clean teacher/codebook sequence, and contiguous block-noise placement (zero scattered noise!).
  2) Jena Climate (2009-2016) Strictly Chronological Real-World Hourly Time-Series Loader
     with SHA-256 integrity verification, exact sentinel/gap audit, and Train-only standardization.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from .fast_rollout import PackedEpisode, pack_episode
from .tasks import HomologousTeacher, PhaseSegment, StreamEpisode, _sample_unit_keys, sample_homologous_noise_sample
from .tasks_track2 import _sample_bipolar_codebook, _sample_discrete_vocabulary

JENA_CSV_SHA256 = "9626D3964F7AFB3FA94B6F3D3A0E92FE96E4A4477C31ED9875CC64D6717C129F"
JENA_ZIP_SHA256 = "63D757501E92284A7DE7CDBEF0337F03B24E13EAD7AC2B5B8C86A18D8E38BA5B"
NOISE_LEVELS = (0.00, 0.10, 0.25, 0.50, 0.75)


def generate_paired_noise_group(
    group_seed: int,
    track: str = "track2",
    split: str = "p5a_test",
    dim: int = 8,
    n_keys: int = 12,
    teacher_hidden: int = 12,
    obs_sigma: float = 0.03,
    noise_levels: Tuple[float, ...] = NOISE_LEVELS,
) -> Dict[float, StreamEpisode]:
    """Generate a paired family of episodes across `noise_levels` sharing L_i, regimes, and block structure.

    Structure per group i:
      - Shared total length L_i ~ Uniform[560, 640] (even, identical across all 5 noise levels!).
      - 4 clean blocks [C0, C1, C2, C3] with regime IDs [0, 1, (0 with 40% prob else 2), new_rid]:
          * At p_noise = 0.00: [C0, C1, C2, C3] (exact 0% noise, 4 contiguous clean regimes).
          * At p_noise > 0.00: [C0, N_block1, C1, N_block2, C2, C3] (or randomized placement of the
            2 contiguous noise blocks among the 3 interior/boundary slots per group so there is NO
            fixed time-location shortcut!), where len(N_block1) + len(N_block2) == round(p_noise * L_i)
            and clean blocks are scaled proportionally from the SAME clean weights to sum to L_i - n_noise.
      - All 5 noise levels reuse the EXACT SAME teacher/codebook objects and isolated frozen probes!
    """
    rng = np.random.default_rng(group_seed)
    L = int(rng.integers(560, 641))
    # 4 clean regime IDs: R0, R1, (recurrence of R0 with 40% prob, else R2), R_final
    has_recur = bool(rng.random() < 0.40)
    rids = [0, 1, 0, 2] if has_recur else [0, 1, 2, 3]
    kinds = ["R_init", "R_new", "R_recur" if has_recur else "R_new", "R_new"]
    n_unique_reg = max(rids) + 1

    # Shared clean block relative weights (sum=1.0), slight group-specific variation
    raw_cw = rng.uniform(0.85, 1.15, size=4)
    cw = raw_cw / raw_cw.sum()

    # Shared randomized choice of WHICH 2 slots (out of 4 possible block slots: before C0, after C0, after C1, after C2)
    # hold the 2 contiguous noise blocks (always including >=1 post-clean slot so D_noise is measurable!)
    slot_choices = [(1, 2), (1, 3), (2, 3), (0, 2), (0, 1)]
    n_slots = slot_choices[int(rng.integers(0, len(slot_choices)))]
    n_split = float(rng.uniform(0.40, 0.60))

    # Instantiate shared underlying clean teachers/codebooks & frozen probes
    probes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if track == "track2":
        keys = _sample_discrete_vocabulary(n_keys, dim, rng)
        codebooks = {rid: _sample_bipolar_codebook(n_keys, dim, rng) for rid in range(n_unique_reg)}
        for rid in range(n_unique_reg):
            probes[rid] = (keys.copy(), codebooks[rid].copy())
        teachers = None
    elif track == "track1":
        teachers = {rid: HomologousTeacher(dim, teacher_hidden, rng) for rid in range(n_unique_reg)}
        for rid in range(n_unique_reg):
            Xp = _sample_unit_keys(256, dim, rng)
            Yp = teachers[rid](Xp) + rng.normal(0.0, obs_sigma, size=(256, dim))
            probes[rid] = (Xp.astype(np.float64), Yp.astype(np.float64))
        keys, codebooks = None, None
    else:
        raise ValueError(f"Unknown track: {track}")

    out: Dict[float, StreamEpisode] = {}
    for lvl_idx, p_n in enumerate(noise_levels):
        rng_lvl = np.random.default_rng(group_seed * 31 + lvl_idx * 7 + 13)
        n_noise = int(round(p_n * L))
        n_clean = L - n_noise

        # Allocate clean lengths across the 4 clean blocks (min 28 steps each so regimes stay learnable even at 75% noise!)
        min_c = min(28, n_clean // 4)
        rem_c = n_clean - 4 * min_c
        c_extra = np.floor(rem_c * cw).astype(int)
        left_c = rem_c - int(c_extra.sum())
        for j in np.argsort(-(rem_c * cw - c_extra))[:left_c]:
            c_extra[j] += 1
        c_lens = [min_c + int(c_extra[j]) for j in range(4)]

        # Allocate contiguous block-noise lengths across the 2 chosen slots
        n1 = int(round(n_noise * n_split))
        n2 = n_noise - n1
        noise_at_slot = {n_slots[0]: n1, n_slots[1]: n2}

        plan: List[Tuple[str, int, int]] = []
        if 0 in noise_at_slot and noise_at_slot[0] > 0:
            plan.append(("N_noise", -1, noise_at_slot[0]))
        for bi in range(4):
            plan.append((kinds[bi], rids[bi], c_lens[bi]))
            slot_after = bi + 1
            if slot_after in noise_at_slot and noise_at_slot[slot_after] > 0:
                plan.append(("N_noise", -1, noise_at_slot[slot_after]))

        assert sum(seg_l for _, _, seg_l in plan) == L
        X = np.empty((L, dim), dtype=np.float64)
        Y = np.empty((L, dim), dtype=np.float64)
        is_noise = np.zeros(L, dtype=bool)
        regime_ids = np.full(L, -1, dtype=np.int32)
        segments: List[PhaseSegment] = []

        cursor = 0
        for s_idx, (knd, rid, slen) in enumerate(plan):
            st, ed = cursor, cursor + slen
            segments.append(PhaseSegment(seg_idx=s_idx, kind=knd, regime_id=rid, start=st, end=ed))
            if track == "track2":
                assert keys is not None and codebooks is not None
                # Balanced key permutations
                idx_chunks = []
                rem = slen
                while rem > 0:
                    perm = rng_lvl.permutation(n_keys)
                    take = min(rem, n_keys)
                    idx_chunks.append(perm[:take])
                    rem -= take
                k_idx = np.concatenate(idx_chunks)
                X[st:ed] = keys[k_idx]
                if rid >= 0:
                    Y[st:ed] = codebooks[rid][k_idx]
                    regime_ids[st:ed] = rid
                    is_noise[st:ed] = False
                else:
                    Y[st:ed] = _sample_bipolar_codebook(slen, dim, rng_lvl)
                    is_noise[st:ed] = True
            else:
                assert teachers is not None
                X[st:ed] = _sample_unit_keys(slen, dim, rng_lvl)
                if rid >= 0:
                    Y[st:ed] = teachers[rid](X[st:ed]) + rng_lvl.normal(0.0, obs_sigma, size=(slen, dim))
                    regime_ids[st:ed] = rid
                    is_noise[st:ed] = False
                else:
                    is_noise[st:ed] = True
                    for t in range(st, ed):
                        Y[t] = sample_homologous_noise_sample(X[t], dim, teacher_hidden, rng_lvl) + rng_lvl.normal(0.0, obs_sigma, size=dim)
            cursor = ed

        out[p_n] = StreamEpisode(
            episode_id=f"p5_{track}_{split}_g{group_seed}_p{int(round(p_n*100)):02d}",
            split=split,
            seed=group_seed * 100 + int(round(p_n * 100)),
            dim=dim,
            length=L,
            X=X,
            Y=Y,
            is_noise=is_noise,
            regime_ids=regime_ids,
            segments=segments,
            probes={k: (v[0].copy(), v[1].copy()) for k, v in probes.items()},
        )
    return out


# -----------------------------------------------------------------------------
# Part 5B: Jena Climate (2009-2016) Strictly Causal Chronological Loader
# -----------------------------------------------------------------------------
@dataclass
class JenaSplitData:
    X: np.ndarray          # (N, 8) float64 causal input: 4 standardized levels + 4 prev-hour deltas (clipped [-4,4])
    Y: np.ndarray          # (N, 8) float64 target: 8 standardized next-hour deltas (clipped [-6,6])
    dates: List[str]
    block_starts: List[int]
    block_ends: List[int]


def load_jena_climate(csv_path: Path) -> Tuple[JenaSplitData, JenaSplitData, JenaSplitData, Dict[str, object]]:
    """Load, verify SHA-256, clean sentinels, and chronologically split Jena Climate (2009-2016).

    - Subsampling: exact hourly top-of-hour df[5::6] matching TensorFlow structured_data tutorial.
    - Cleaning: replace -9999.0 wind velocity sentinels in wv / max. wv with 0.0 (no future leakage).
    - Strict Chronological Partition:
        * Train : 2009-2012 (normalization mean/std fitted EXCLUSIVELY here!)
        * Val   : 2013-2014 (hyperparameter / threshold calibration & checkpoint selection)
        * Test  : 2015-2016 (locked held-out evaluation; 100h cold-start burn-in + 28 x 600h continuous blocks)
    - Causal Formulation (0 extra feedback delay):
        * 8 core physical variables Z_t = [p, T, Tdew, rh, VPdef, rho, wx, wy]
        * Target y_t = standardized 1-hour delta (Z_{t+1} - Z_t) / sd_delta_train (clipped [-6, 6])
        * Input  x_t = [Zn_t(p,T,rh,VPdef), dZn_{t-1}(p,T,rh,VPdef)] (clipped [-4, 4])
        * Naive Persistence baseline (predict next hour == current hour) corresponds to y_hat == 0!
    """
    h = hashlib.sha256()
    with csv_path.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1 << 20), b""):
            h.update(chunk)
    sha_got = h.hexdigest().upper()
    assert sha_got == JENA_CSV_SHA256, f"Jena CSV SHA-256 mismatch: {sha_got} != {JENA_CSV_SHA256}"

    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.reader(f)
        hdr = next(r)
        rows = list(r)

    hrows = rows[5::6]
    dates = [row[0] for row in hrows]
    raw = np.array([[float(x) for x in row[1:]] for row in hrows], dtype=np.float64)

    # Audit timestamp continuity on hourly subsampled stream
    dts = [datetime.strptime(s, "%d.%m.%Y %H:%M:%S") for s in dates]
    dt_secs = np.array([(dts[i + 1] - dts[i]).total_seconds() for i in range(len(dts) - 1)])
    n_non_1h_gaps = int(np.sum(dt_secs != 3600.0))
    max_gap_hours = float(np.max(dt_secs) / 3600.0)
    n_zero_gaps = int(np.sum(dt_secs == 0.0))

    # Replace -9999.0 wind sentinels with 0.0 (same as TF tutorial)
    bad_wv = int(np.sum(raw[:, 11] == -9999.0))
    bad_mwv = int(np.sum(raw[:, 12] == -9999.0))
    raw[:, 11] = np.where(raw[:, 11] == -9999.0, 0.0, raw[:, 11])
    raw[:, 12] = np.where(raw[:, 12] == -9999.0, 0.0, raw[:, 12])

    # Vector wind components
    wd_rad = raw[:, 13] * np.pi / 180.0
    wx = raw[:, 11] * np.cos(wd_rad)
    wy = raw[:, 11] * np.sin(wd_rad)
    Z = np.column_stack([raw[:, 0], raw[:, 1], raw[:, 3], raw[:, 4], raw[:, 7], raw[:, 10], wx, wy])
    years = np.array([dt.year for dt in dts], dtype=np.int32)

    # Strict Train-only normalization (2009-2012)
    tr_row = years <= 2012
    mu_z = Z[tr_row].mean(axis=0)
    sd_z = Z[tr_row].std(axis=0) + 1e-8
    Zn = (Z - mu_z) / sd_z

    # 1-hour deltas dZ[k] = Z[k+1] - Z[k] (length M-1)
    dZ = Z[1:] - Z[:-1]
    tr_d = tr_row[:-1] & tr_row[1:]
    mu_d = dZ[tr_d].mean(axis=0)
    sd_d = dZ[tr_d].std(axis=0) + 1e-8
    dZn = (dZ - mu_d) / sd_d

    # Aligned causal step index t corresponds to original hour idx = t + 1 (predicting hour idx+1 from idx & idx-1)
    X_all = np.clip(np.column_stack([Zn[1:-1, [0, 1, 3, 4]], dZn[:-1, [0, 1, 3, 4]]]), -4.0, 4.0).astype(np.float64)
    Y_all = np.clip(dZn[1:], -6.0, 6.0).astype(np.float64)
    step_years = years[1:-1]
    step_dates = dates[1:-1]

    def _slice_split(mask: np.ndarray, block_len: int = 600, burn_in: int = 0) -> JenaSplitData:
        idx = np.where(mask)[0]
        Xs = np.ascontiguousarray(X_all[idx])
        Ys = np.ascontiguousarray(Y_all[idx])
        ds = [step_dates[i] for i in idx]
        b_st, b_ed = [], []
        cur = burn_in
        while cur + block_len <= len(Xs):
            b_st.append(cur)
            b_ed.append(cur + block_len)
            cur += block_len
        return JenaSplitData(X=Xs, Y=Ys, dates=ds, block_starts=b_st, block_ends=b_ed)

    tr_data = _slice_split(step_years <= 2012, block_len=600, burn_in=0)
    va_data = _slice_split((step_years >= 2013) & (step_years <= 2014), block_len=600, burn_in=100)
    te_data = _slice_split(step_years >= 2015, block_len=600, burn_in=100)

    audit = {
        "source_url": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip",
        "origin": "Max Planck Institute for Biogeochemistry, Jena, Germany (publicly distributed via TensorFlow structured_data tutorial)",
        "zip_sha256": JENA_ZIP_SHA256,
        "csv_sha256": sha_got,
        "raw_10min_rows": len(rows),
        "hourly_rows": len(hrows),
        "bad_wv_replaced_zero": bad_wv,
        "bad_max_wv_replaced_zero": bad_mwv,
        "non_1h_timestamp_gaps": n_non_1h_gaps,
        "zero_timestamp_gaps": n_zero_gaps,
        "max_gap_hours": max_gap_hours,
        "train_2009_2012_steps": len(tr_data.X),
        "train_600h_blocks": len(tr_data.block_starts),
        "val_2013_2014_steps": len(va_data.X),
        "val_600h_blocks_after_100h_burnin": len(va_data.block_starts),
        "test_2015_2016_steps": len(te_data.X),
        "test_600h_blocks_after_100h_burnin": len(te_data.block_starts),
        "feature_names_Z": ["p (mbar)", "T (degC)", "Tdew (degC)", "rh (%)", "VPdef (mbar)", "rho (g/m^3)", "wx (m/s)", "wy (m/s)"],
        "input_X_construction": "[Zn(p,T,rh,VPdef), dZn_prev(p,T,rh,VPdef)] clipped [-4,4]",
        "target_Y_construction": "1-hour delta dZn_next (all 8 vars, Train-only std) clipped [-6,6]",
        "feedback_delay_hours": 1,
        "extra_delay_steps": 0,
    }
    return tr_data, va_data, te_data, audit
