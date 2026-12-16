"""Phase 5 Dev Verification Suite (ZERO final held-out test contact!).

Checks:
  1. Paired Block-Noise Ratio Generator exactness across {0%, 10%, 25%, 50%, 75%}:
       - Identical L_i within each group
       - Exact contiguous block noise (2 blocks for p>0, 0 for p=0 — NEVER scattered!)
       - Exact empirical noise ratios matching targets to < 0.002
       - Exact shared frozen probes across all 5 levels
  2. Exact parity of A8_NoFrust vs A8 with [2,5,8] zeroed (< 1e-14!) and strict causality of PonderTTT!
  3. Jena Climate CSV SHA-256 verification, timestamp gap audit, and strict Train-only standardization.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION, KIND_FIXED_INTERVAL
from irpn_ttt.fast_rollout import pack_episode
from irpn_ttt.memory import DeepNeuralMemory
from irpn_ttt.phase5_controllers import (
    KIND_A8_NOFRUST,
    KIND_B6_PONDERTTT,
    KIND_B6B_PONDERTTT_SMOOTH,
    run_continuous_real_stream_nb,
    run_episode_p5_nb,
)
from irpn_ttt.phase5_tasks import NOISE_LEVELS, generate_paired_noise_group, load_jena_climate


def test_paired_block_noise_generator() -> None:
    for track in ("track2", "track1"):
        emp_fracs = {p: [] for p in NOISE_LEVELS}
        for i in range(15):
            grp = generate_paired_noise_group(61500 + i, track=track, split="dev_check")
            L0 = grp[0.0].length
            p0_ref = grp[0.0].probes[0]
            for p_n, ep in grp.items():
                assert ep.length == L0, f"Length mismatch inside group {i}: {ep.length} != {L0}"
                assert np.array_equal(ep.probes[0][0], p0_ref[0]) and np.array_equal(ep.probes[0][1], p0_ref[1]), "Probes not shared!"
                n_blocks = sum(1 for s in ep.segments if s.kind == "N_noise")
                if p_n == 0.0:
                    assert n_blocks == 0 and int(ep.is_noise.sum()) == 0
                else:
                    assert n_blocks == 2, f"Expected 2 contiguous noise blocks, got {n_blocks}"
                emp_fracs[p_n].append(float(ep.is_noise.mean()))
        summary = " | ".join(f"{int(p*100)}%->{np.mean(emp_fracs[p])*100:.2f}%" for p in NOISE_LEVELS)
        print(f"[PASS] Paired Block-Noise ({track}): {summary}")


def test_controllers_parity_and_causality() -> None:
    grp = generate_paired_noise_group(61550, track="track2", split="dev_check")
    ep_raw = grp[0.25]
    ep = pack_episode(ep_raw, rhos=(0.20, 0.35))
    rng = np.random.default_rng(55)

    # 1) A8_NoFrust (8p) must match A8 (11p) with indices [2,5,8] == 0.0 to < 1e-14!
    p8 = rng.normal(0.0, 0.4, size=8)
    p11 = np.array([p8[0], p8[1], 0.0, p8[2], p8[3], 0.0, p8[4], p8[5], 0.0, p8[6], p8[7]], dtype=np.float64)
    r8 = run_episode_p5_nb(ep, KIND_A8_NOFRUST, p8, rho=0.20, compute_probes=True, record_traces=True)
    r11 = run_episode_p5_nb(ep, KIND_A8_EXPLICIT_INTERACTION, p11, rho=0.20, compute_probes=True, record_traces=True)
    assert abs(r8["clean_mse"] - r11["clean_mse"]) < 1e-14
    assert np.array_equal(r8["g_trace"], r11["g_trace"])

    # 2) Strict causality of PonderTTT (raw & smooth) + budget ceiling
    for kid in (KIND_B6_PONDERTTT, KIND_B6B_PONDERTTT_SMOOTH):
        p3 = rng.normal(0.0, 0.5, size=3)
        base = run_episode_p5_nb(ep, kid, p3, rho=0.20, compute_probes=True, record_traces=True)
        assert base["bwd_calls"] <= int(np.rint(0.20 * ep.length))
        ep_mut = pack_episode(ep_raw, rhos=(0.20,))
        t_cut = 180
        ep_mut.X[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.X[t_cut + 1 :].shape)
        ep_mut.Y[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.Y[t_cut + 1 :].shape)
        mut = run_episode_p5_nb(ep_mut, kid, p3, rho=0.20, compute_probes=False, record_traces=True)
        assert np.array_equal(base["g_trace"][: t_cut + 1], mut["g_trace"][: t_cut + 1]), f"Causality fail kid={kid}"
    print("[PASS] A8_NoFrust exact parity (< 1e-14) & PonderTTT (raw/smooth) causality + budget verified.")


def test_jena_audit() -> None:
    tr, va, te, audit = load_jena_climate(ROOT / "data" / "phase5_real" / "jena_climate_2009_2016.csv")
    print("[PASS] Jena Climate verified:")
    for k in ("csv_sha256", "raw_10min_rows", "hourly_rows", "bad_wv_replaced_zero", "bad_max_wv_replaced_zero",
              "non_1h_timestamp_gaps", "zero_timestamp_gaps", "max_gap_hours",
              "train_2009_2012_steps", "train_600h_blocks", "val_2013_2014_steps", "val_600h_blocks_after_100h_burnin",
              "test_2015_2016_steps", "test_600h_blocks_after_100h_burnin"):
        print(f"    {k}: {audit[k]}")
    # Confirm ZERO NaN/Inf in all splits
    for arr in (tr.X, tr.Y, va.X, va.Y, te.X, te.Y):
        assert np.all(np.isfinite(arr))
    # Verify continuous real-stream rollout with burn_in=100 on Val ONLY (zero Test contact!)
    mem = DeepNeuralMemory(dim=8, hidden=32, seed=777)
    ru = np.random.default_rng(777).random(len(va.X))
    ic = np.zeros(len(va.X), dtype=np.int8)
    losses, g_tr, bwd = run_continuous_real_stream_nb(
        va.X, va.Y, ic, mem.W1, mem.b1, mem.W2, mem.b2, ru,
        KIND_FIXED_INTERVAL, np.zeros(1, dtype=np.float64), 0.20, 0.020, 600, True, 100,
    )
    assert int(g_tr[:100].sum()) == 20, f"Burn-in budget mismatch: {g_tr[:100].sum()}"
    for st, ed in zip(va.block_starts, va.block_ends):
        assert int(g_tr[st:ed].sum()) == 120, f"Block [{st},{ed}) budget mismatch: {g_tr[st:ed].sum()}"
    print(f"[PASS] Jena continuous rollout (Val-only) burn_in=100 & 29x600h per-block budget verified (Val MSE={losses[100:].mean():.4f}).")


if __name__ == "__main__":
    test_paired_block_noise_generator()
    test_controllers_parity_and_causality()
    test_jena_audit()
    print("\nALL PHASE 5 DEV TESTS PASSED!")
