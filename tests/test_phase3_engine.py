"""Strict Unit Verification Suite for Phase 3 Adaptive-LR Engine."""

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

from irpn_ttt.controllers import KIND_A8_EXPLICIT_INTERACTION
from irpn_ttt.fast_rollout import DIM, ETA0, TEACHER_H, pack_episode, run_episode_nb
from irpn_ttt.phase3_rollout import (
    ETA_KIND_BILINEAR,
    ETA_KIND_BILINEAR_NOBUDGET,
    ETA_KIND_BILINEAR_NOFRUST,
    ETA_KIND_FIXED,
    ETA_KIND_LINEAR,
    ETA_KIND_ORACLE_PHASE,
    run_episode_p3_nb,
)
from irpn_ttt.tasks import generate_stream_episode


def test_exact_parity_with_phase1() -> None:
    ep = pack_episode(generate_stream_episode(9301, "u3", "random_markov", DIM, TEACHER_H))
    rng = np.random.default_rng(77)
    g_p = rng.normal(0.0, 0.4, size=11)

    r1 = run_episode_nb(ep, KIND_A8_EXPLICIT_INTERACTION, g_p, rho=0.35, compute_probes=True, record_traces=True)
    r3 = run_episode_p3_nb(
        ep, KIND_A8_EXPLICIT_INTERACTION, g_p,
        ETA_KIND_FIXED, np.zeros(1), ETA0, ETA0, rho=0.35, compute_probes=True, record_traces=True,
    )
    assert abs(r1["clean_mse"] - r3["clean_mse"]) < 1e-14, f"MSE mismatch: {r1['clean_mse']} vs {r3['clean_mse']}"
    assert np.array_equal(r1["g_trace"], r3["g_trace"]), "g_trace mismatch vs Phase 1!"
    assert r1["bwd_calls"] == r3["bwd_calls"]
    assert abs((r1["d_noise"] or 0.0) - (r3["d_noise"] or 0.0)) < 1e-14
    print("[PASS] P3 Test 1: Fixed-eta0 Phase 3 engine matches Phase 1 bit-for-bit (< 1e-14).")


def test_causality_and_bounds() -> None:
    ep_raw = generate_stream_episode(9302, "u3", "long_noise", DIM, TEACHER_H)
    ep = pack_episode(ep_raw)
    rng = np.random.default_rng(88)
    g_p = rng.normal(0.0, 0.4, size=11)

    for ek, n_ep in [(ETA_KIND_LINEAR, 6), (ETA_KIND_BILINEAR, 11), (ETA_KIND_BILINEAR_NOFRUST, 7), (ETA_KIND_BILINEAR_NOBUDGET, 8)]:
        e_p = rng.normal(0.0, 0.5, size=n_ep)
        base = run_episode_p3_nb(ep, KIND_A8_EXPLICIT_INTERACTION, g_p, ek, e_p, 0.004, 0.065, 0.35, True, True)

        # Bounds check
        et = base["eta_trace"]
        gt = base["g_trace"]
        assert np.all(et[gt == 0] == 0.0), "Non-zero eta on skipped step!"
        if np.any(gt == 1):
            assert np.all(et[gt == 1] >= 0.004 - 1e-12) and np.all(et[gt == 1] <= 0.065 + 1e-12), "eta out of bounds!"
        assert base["bwd_calls"] == base["write_calls"] <= int(np.rint(0.35 * ep.length))

        # Causality check: mutate strictly after t_cut = 180
        t_cut = 180
        ep_mut = pack_episode(ep_raw)
        ep_mut.X[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.X[t_cut + 1 :].shape)
        ep_mut.Y[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.Y[t_cut + 1 :].shape)
        mut = run_episode_p3_nb(ep_mut, KIND_A8_EXPLICIT_INTERACTION, g_p, ek, e_p, 0.004, 0.065, 0.35, False, True)
        assert np.array_equal(base["g_trace"][: t_cut + 1], mut["g_trace"][: t_cut + 1]), f"Causality fail g (ek={ek})"
        assert np.array_equal(base["eta_trace"][: t_cut + 1], mut["eta_trace"][: t_cut + 1]), f"Causality fail eta (ek={ek})"

    # Oracle_Eta check
    ora = run_episode_p3_nb(ep, KIND_A8_EXPLICIT_INTERACTION, g_p, ETA_KIND_ORACLE_PHASE, np.zeros(1), 0.004, 0.065, 0.35, True, True)
    if ora["eta_clean_mean"] is not None:
        assert abs(ora["eta_clean_mean"] - 0.065) < 1e-12
    if ora["eta_noise_mean"] is not None:
        assert abs(ora["eta_noise_mean"] - 0.004) < 1e-12
    print("[PASS] P3 Test 2: Strict causality, eta bounds, budget accounting & Oracle_Eta verified for all modulators.")


if __name__ == "__main__":
    test_exact_parity_with_phase1()
    test_causality_and_bounds()
    print("\nALL PHASE 3 ENGINE UNIT TESTS PASSED!")
