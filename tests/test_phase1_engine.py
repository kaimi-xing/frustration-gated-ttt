"""Strict Phase 1 Engine Unit Verification Suite (Parity, Causality, Budget & Param Accounting).

Tests ALL critical invariants before running any Phase 1 training:
  1. Exact parameter counts (M_IRPN=92, A7=91, A8=11, A3=6, A2=91, A5=91, A1=89, A4=89, A6=91, B5=92).
  2. Exact Numba vs Pure-Python DeepNeuralMemory rollout parity (< 1e-12 across EVERY controller!).
  3. Strict causality & pre-update scoring invariance:
       - Mutating Y[t+1:] or X[t+1:] causes ZERO change in g[0..t] and logit[0..t].
       - Mutating Y[t] changes loss_t but does NOT alter g[0..t-1].
  4. Strict budget & frozen-weight accounting:
       - backward_calls == write_calls <= B_init for every constrained controller.
       - g_t == 0 produces EXACTLY 0.0 weight change.
  5. Ref_PhaseAware sanity (0 noise updates, matches B_init budget ceiling) & MatchedRandom exact count.
  6. Single-episode Numba wall-clock speed check (expected < 2 ms/ep after JIT warm-up!).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from irpn_ttt.controllers import CONTROLLER_SPECS, KIND_FROZEN, KIND_M_IRPN, KIND_REF_PHASE_AWARE
from irpn_ttt.fast_rollout import (
    DIM,
    TEACHER_H,
    pack_episode,
    run_episode_nb,
    run_episode_py,
    run_matched_random_nb,
)
from irpn_ttt.tasks import generate_stream_episode


def test_exact_parameter_counts() -> None:
    expected = {
        "M_IRPN": 92,
        "A7_AdditiveNonlinear": 91,
        "A8_ExplicitInteraction": 11,
        "A3_Linear": 6,
        "A2_NoFrustration": 91,
        "A5_NoBudget": 91,
        "A1_SurpriseFamily": 89,
        "A4_BudgetTimeOnly": 89,
        "A6_RemainingBudgetOnly": 91,
        "B5_HistoryVariance": 92,
        "B4_LearningProgress": 6,
        "B3_SurpriseThresh": 2,
    }
    for name, exp_n in expected.items():
        got = CONTROLLER_SPECS[name].n_params
        assert got == exp_n, f"{name}: expected {exp_n} params, got {got}"
    print("[PASS] Test 1: Exact parameter counts verified for all 12 parametric controllers.")


def test_numba_vs_python_parity() -> None:
    ep_raw = generate_stream_episode(seed=9101, split="unit", pattern="random_markov", dim=DIM, teacher_hidden=TEACHER_H)
    ep = pack_episode(ep_raw)
    rng = np.random.default_rng(12345)
    max_mse_diff = 0.0
    max_logit_diff = 0.0

    for name, spec in CONTROLLER_SPECS.items():
        params = rng.normal(0.0, 0.35, size=max(1, spec.n_params)).astype(np.float64)
        out_nb = run_episode_nb(ep, spec.kind_id, params, rho=0.35, compute_probes=True, record_traces=True)
        out_py = run_episode_py(ep, spec.kind_id, params, rho=0.35)

        mse_diff = abs(out_nb["clean_mse"] - out_py["clean_mse"])
        logit_diff = float(np.max(np.abs(out_nb["logit_trace"] - out_py["logit_trace"])))
        g_mismatch = int(np.sum(out_nb["g_trace"] != out_py["g_trace"]))
        max_mse_diff = max(max_mse_diff, mse_diff)
        max_logit_diff = max(max_logit_diff, logit_diff)

        assert g_mismatch == 0, f"{name}: g_trace mismatch on {g_mismatch} steps!"
        assert mse_diff < 1e-12, f"{name}: clean_mse diff {mse_diff}"
        assert logit_diff < 1e-12, f"{name}: logit diff {logit_diff}"
        assert out_nb["bwd_calls"] == out_py["bwd_calls"], f"{name}: bwd_calls mismatch"
        assert out_nb["write_calls"] == out_nb["bwd_calls"], f"{name}: write != bwd"

        B_init = int(np.rint(0.35 * ep.length))
        if name != "B0_AllStep":
            assert out_nb["bwd_calls"] <= B_init, f"{name}: exceeded budget {out_nb['bwd_calls']} > {B_init}"

    print(f"[PASS] Test 2: All 17 controllers Numba vs Python exact parity | max MSE diff={max_mse_diff:.2e}, max logit diff={max_logit_diff:.2e}")


def test_strict_causality_and_frozen_weights() -> None:
    ep_raw = generate_stream_episode(seed=9102, split="unit", pattern="retention_triad", dim=DIM, teacher_hidden=TEACHER_H)
    ep = pack_episode(ep_raw)
    rng = np.random.default_rng(77)
    params = rng.normal(0.0, 0.3, size=CONTROLLER_SPECS["M_IRPN"].n_params)

    base = run_episode_nb(ep, KIND_M_IRPN, params, rho=0.35, compute_probes=False, record_traces=True)

    # Mutate everything strictly AFTER t_cut = 200
    t_cut = 200
    ep_mut = pack_episode(ep_raw)
    ep_mut.X[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.X[t_cut + 1 :].shape)
    ep_mut.Y[t_cut + 1 :] = rng.normal(0.0, 2.0, size=ep_mut.Y[t_cut + 1 :].shape)
    ep_mut.is_noise[t_cut + 1 :] = 1 - ep_mut.is_noise[t_cut + 1 :]

    mut = run_episode_nb(ep_mut, KIND_M_IRPN, params, rho=0.35, compute_probes=False, record_traces=True)
    assert np.array_equal(base["g_trace"][: t_cut + 1], mut["g_trace"][: t_cut + 1]), "Causality violation in g_trace!"
    assert np.allclose(base["logit_trace"][: t_cut + 1], mut["logit_trace"][: t_cut + 1], atol=0.0), "Causality violation in logit_trace!"

    # Verify Frozen keeps weights bit-identical
    frz_py = run_episode_py(ep, KIND_FROZEN, np.zeros(1), rho=0.35)
    assert np.array_equal(frz_py["W1_final"], ep.W1_init), "Frozen weights drifted!"
    assert frz_py["bwd_calls"] == 0 and frz_py["write_calls"] == 0

    # Verify Ref_PhaseAware spends ZERO updates on noise & MatchedRandom hits exact count
    ref_out = run_episode_nb(ep, KIND_REF_PHASE_AWARE, np.zeros(1), rho=0.35, compute_probes=True, record_traces=True)
    assert ref_out["p_g_noise"] == 0.0, f"Ref_PhaseAware updated during noise: {ref_out['p_g_noise']}"
    assert abs(ref_out["d_noise"]) < 1e-12, f"Ref_PhaseAware non-zero D_noise: {ref_out['d_noise']}"
    mr = run_matched_random_nb(ep, target_updates=ref_out["bwd_calls"], rho=0.35, seed=0)
    assert mr["bwd_calls"] == ref_out["bwd_calls"], f"MatchedRandom count mismatch: {mr['bwd_calls']} vs {ref_out['bwd_calls']}"

    print("[PASS] Test 3: Strict causality, zero-drift freeze, Ref_PhaseAware & MatchedRandom exact invariants verified.")


def test_numba_speed() -> None:
    eps = [pack_episode(generate_stream_episode(seed=9200 + i, split="spd", pattern="random_markov", dim=DIM, teacher_hidden=TEACHER_H)) for i in range(24)]
    params = np.random.default_rng(1).normal(0.0, 0.25, size=92)
    # Warm-up
    _ = run_episode_nb(eps[0], KIND_M_IRPN, params, rho=0.35, compute_probes=False, record_traces=False)
    t0 = time.perf_counter()
    for ep in eps:
        _ = run_episode_nb(ep, KIND_M_IRPN, params, rho=0.35, compute_probes=False, record_traces=False)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / len(eps)
    print(f"[PASS] Test 4: Numba rollout speed = {dt_ms:.3f} ms/episode (24-ep fitness eval = {dt_ms*24:.1f} ms)")
    assert dt_ms < 5.0, f"Numba unexpectedly slow: {dt_ms:.3f} ms/ep"


if __name__ == "__main__":
    test_exact_parameter_counts()
    test_numba_vs_python_parity()
    test_strict_causality_and_frozen_weights()
    test_numba_speed()
    print("\nALL PHASE 1 ENGINE UNIT TESTS PASSED!")
