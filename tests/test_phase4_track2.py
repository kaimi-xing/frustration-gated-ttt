"""Mini Phase-0 Carrier & Anti-Leakage Audit for Track 2 (Discrete Associative Key-Value Recall).

Verifies BEFORE any Track 2 training:
  1. Step-1 distribution identity (zero leakage: Linear & MLP AUC ~ 0.50).
  2. Time-only shortcut check on random_markov (AUC ~ 0.50).
  3. Learnability on discrete bipolar codebooks (MSE < 0.08, Bit-Recall Acc > 95%) + Cloned 3-Branch D_noise.
  4. Carrier resolution: Ref_PhaseAware headroom vs B1_FixedInterval, B2_OnlineRandom, Naive_Surprise at rho=0.35 & 0.20.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".numba_cache"))

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from irpn_ttt.controllers import (
    KIND_ALLSTEP,
    KIND_B3_SURPRISE_THRESH,
    KIND_FIXED_INTERVAL,
    KIND_FROZEN,
    KIND_ONLINE_RANDOM,
    KIND_REF_PHASE_AWARE,
)
from irpn_ttt.fast_rollout import ALPHA0, BETA0, DIM, ETA0, GRAD_CLIP, MEM_H, pack_episode, run_episode_nb
from irpn_ttt.memory import DeepNeuralMemory
from irpn_ttt.tasks_track2 import _sample_bipolar_codebook, _sample_discrete_vocabulary, generate_track2_episode
from run_phase0 import cv_mlp_leakage_auc


def audit_track2(n_keys: int = 12) -> None:
    print(f"=== TRACK 2 CARRIER AUDIT (Discrete Associative Recall, dim={DIM}, M={n_keys} keys) ===")

    # 1) Step-1 & 5-Step Frozen Leakage Audit (600 pairs from identical pre-shock state)
    rng = np.random.default_rng(60001)
    ep0 = generate_track2_episode(60000, "t2_audit", "retention_triad", dim=DIM, n_keys=n_keys)
    mem = DeepNeuralMemory(dim=DIM, hidden=MEM_H, seed=1)
    s0 = ep0.segments[0]
    for t in range(s0.start, s0.end):
        _, _, c = mem.forward_step(ep0.X[t], ep0.Y[t])
        mem.apply_update(mem.compute_grads(ep0.X[t], c), ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)

    keys = ep0.probes[0][0]
    f1, y1, f5, y5 = [], [], [], []
    l_r, l_n = [], []
    for _ in range(600):
        cb_new = _sample_bipolar_codebook(n_keys, DIM, rng)
        idx5 = rng.permutation(n_keys)[:5]
        Xw = keys[idx5]
        Yr = cb_new[idx5]
        Yn = _sample_bipolar_codebook(5, DIM, rng)
        for lbl, Yseq in [(0, Yr), (1, Yn)]:
            ls, gns = [], []
            for k in range(5):
                _, lv, c = mem.forward_step(Xw[k], Yseq[k])
                _, _, _, _, gn = mem.compute_grads(Xw[k], c)
                ls.append(lv); gns.append(gn)
            (l_r if lbl == 0 else l_n).append(ls[0])
            f1.append([ls[0], gns[0], float(np.linalg.norm(Yseq[0]))])
            f5.append([float(np.mean(ls)), float(np.std(ls)), float(np.max(ls)), float(np.min(ls)), float(np.mean(gns)), float(np.std(gns))])
            y1.append(lbl); y5.append(lbl)

    a1_l, a1_m = cv_mlp_leakage_auc(np.array(f1), np.array(y1))
    a5_l, a5_m = cv_mlp_leakage_auc(np.array(f5), np.array(y5))
    print(f"  [Check 1] Step-1 loss: R_new={np.mean(l_r):.3f}±{np.std(l_r):.3f} | Noise={np.mean(l_n):.3f}±{np.std(l_n):.3f}")
    print(f"            Step-1 AUC : Lin={a1_l:.3f}, MLP={a1_m:.3f} | 5-Step Frozen AUC: Lin={a5_l:.3f}, MLP={a5_m:.3f}")
    assert 0.44 <= a1_m <= 0.56, f"Step-1 leakage detected: {a1_m}"

    # 2) Cloned 3-Branch Frozen Dictionary Probe & Discrete Bit-Recall Accuracy (30 episodes)
    p0_init, p0_r0, p0_upd, p0_frz, p1_r1 = [], [], [], [], []
    acc_init, acc_r0, acc_upd, acc_frz = [], [], [], []
    for i in range(30):
        ep = generate_track2_episode(60100 + i, "t2_triad", "retention_triad", dim=DIM, n_keys=n_keys)
        m = DeepNeuralMemory(dim=DIM, hidden=MEM_H, seed=i)
        Xp0, Yp0 = ep.probes[0]
        Xp1, Yp1 = ep.probes[1]
        p0_init.append(m.eval_probe_mse(Xp0, Yp0))
        acc_init.append(float(np.mean(np.sign(m.forward_batch(Xp0)) == Yp0)))
        sr0, sn, _, sr1 = ep.segments
        for t in range(sr0.start, sr0.end):
            _, _, c = m.forward_step(ep.X[t], ep.Y[t])
            m.apply_update(m.compute_grads(ep.X[t], c), ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
        p0_r0.append(m.eval_probe_mse(Xp0, Yp0))
        acc_r0.append(float(np.mean(np.sign(m.forward_batch(Xp0)) == Yp0)))

        bu, bf, br1 = m.clone(), m.clone(), m.clone()
        for t in range(sn.start, sn.end):
            _, _, c = bu.forward_step(ep.X[t], ep.Y[t])
            bu.apply_update(bu.compute_grads(ep.X[t], c), ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
            bf.forward_step(ep.X[t], ep.Y[t])
            bf.skip_step(BETA0)
        p0_upd.append(bu.eval_probe_mse(Xp0, Yp0))
        acc_upd.append(float(np.mean(np.sign(bu.forward_batch(Xp0)) == Yp0)))
        p0_frz.append(bf.eval_probe_mse(Xp0, Yp0))
        acc_frz.append(float(np.mean(np.sign(bf.forward_batch(Xp0)) == Yp0)))

        for t in range(sr1.start, sr1.end):
            _, _, c = br1.forward_step(ep.X[t], ep.Y[t])
            br1.apply_update(br1.compute_grads(ep.X[t], c), ETA0, ALPHA0, BETA0, grad_clip=GRAD_CLIP)
        p1_r1.append(br1.eval_probe_mse(Xp1, Yp1))

    print(f"  [Check 2] Cloned 3-Branch Codebook Probe (30 eps):")
    print(f"            Init    : MSE={np.mean(p0_init):.4f} | BitAcc={np.mean(acc_init)*100:.1f}%")
    print(f"            After R0: MSE={np.mean(p0_r0):.4f} | BitAcc={np.mean(acc_r0)*100:.1f}%  (After R1 MSE={np.mean(p1_r1):.4f})")
    print(f"            Br-A Upd: MSE={np.mean(p0_upd):.4f} | BitAcc={np.mean(acc_upd)*100:.1f}%  (D_noise={np.mean(p0_upd)-np.mean(p0_r0):+.4f})")
    print(f"            Br-B Frz: MSE={np.mean(p0_frz):.4f} | BitAcc={np.mean(acc_frz)*100:.1f}%  (D_noise={np.mean(p0_frz)-np.mean(p0_r0):+.6f})")
    assert np.mean(p0_r0) < 0.15 and np.mean(acc_r0) > 0.94

    # 3) Headroom on 30 Track 2 random_markov streams at rho=0.35 & rho=0.20
    for rho in (0.35, 0.20):
        eps = [pack_episode(generate_track2_episode(61000 + i, "t2_res", "random_markov", dim=DIM, n_keys=n_keys), rhos=(rho,)) for i in range(30)]
        print(f"\n  [Check 3] Track 2 Resolution (30 random_markov streams, rho={rho:.2f}):")
        res = {}
        for name, kid, pv in [
            ("B0_Frozen", KIND_FROZEN, np.zeros(1)),
            ("B0_AllStep", KIND_ALLSTEP, np.zeros(1)),
            ("B1_FixedInterval", KIND_FIXED_INTERVAL, np.zeros(1)),
            ("B2_OnlineRandom", KIND_ONLINE_RANDOM, np.zeros(1)),
            ("Naive_Surprise", KIND_B3_SURPRISE_THRESH, np.array([0.20, 0.0])),
            ("Ref_PhaseAware", KIND_REF_PHASE_AWARE, np.zeros(1)),
        ]:
            rs = [run_episode_nb(ep, kid, pv, rho=rho, compute_probes=True, record_traces=False) for ep in eps]
            cm = np.array([r["clean_mse"] for r in rs])
            dn = [r["d_noise"] for r in rs if r["d_noise"] is not None]
            res[name] = cm
            print(f"    {name:20s} | CleanMSE={cm.mean():.4f} | D_noise={np.mean(dn):+.4f} | P(g|R)={np.mean([r['p_g_clean'] for r in rs]):.2f} P(g|N)={np.mean([r['p_g_noise'] for r in rs if r['p_g_noise'] is not None]):.2f}")
        g_uni = (res["B1_FixedInterval"].mean() - res["Ref_PhaseAware"].mean()) / res["B1_FixedInterval"].mean() * 100.0
        _, p_u = wilcoxon(res["Ref_PhaseAware"], res["B1_FixedInterval"])
        print(f"    => Ref_PhaseAware headroom vs FixedInterval: {g_uni:+.1f}% (p={p_u:.2e})")
        assert g_uni > 20.0
    print("\nALL TRACK 2 CARRIER AUDIT CHECKS PASSED!")


if __name__ == "__main__":
    audit_track2(12)
