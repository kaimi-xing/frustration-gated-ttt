# IRPN-TTT · Phase 5 Locked Experimental Protocol (`IRPN-P5-20261215-01`)

- **Run ID**: `IRPN-P5-20261215-01`
- **Target Short Paper (Working Title)**: *Learning When to Learn: Compute-Constrained Online Learning with Frustration Feedback* (《学会何时学习：计算受限的在线学习与挫败反馈》)
- **Protocol Freeze Timestamp**: `2026-12-15T23:10:00+09:00`
- **Lock Rule**: This protocol snapshot is written and SHA-256 hashed **before** running any Phase 5A held-out evaluation (`group_seed 80000..80059`, `85000..85059`) or touching the locked Jena Climate `2015–2016` Test partition. All prior Phases 0–4 code, checkpoints, and results remain untouched.
- **Stop Boundary**: Phase 5 closes the evidence package for the first short paper. Do NOT start Phase 6 automatically. Honest negative, narrow, or mixed outcomes are preserved without post-hoc protocol edits.

---

## 1. Pre-Registered Research Questions

1. **Q1 (Noise-Ratio Moderation of Gating Advantage — 5A)**: Under strict update-count budgets ($\rho \in \{0.20, 0.35\}$), does the CleanMSE advantage of `A8_ExplicitInteraction (11p)` over learning-progress gating (`B4_LearningProgress`) and dynamic loss-threshold gating (`B6_PonderTTT` / `B6b_PonderTTT_Smooth`) change systematically as contiguous unlearnable block-noise increases across $p_{\text{noise}} \in \{0\%, 10\%, 25\%, 50\%, 75\%\}$?
2. **Q2 (Equal-Budget Retrained Frustration Attribution — 5A)**: How much of `A8`'s advantage genuinely requires its frustration channel (`frust`, `s_fast * frust`, `frust * b_rem`) when compared against an exact 8-parameter structural ablation **`A8_NoFrust_Retrain (8p)`** re-trained from scratch under the exact same training distribution, validation selection rule, and CMA-ES evaluation budget?
3. **Q3 (Real-World Online Time Series & Wall-Clock Cost — 5B)**: On a public, traceable real-world hourly meteorological forecasting stream (**Jena Climate 2009–2016**, strictly chronological split, 100% untouched natural `2015–2016` Test as primary), what are the realized online forecasting accuracy, multi-block stability, and actual single-thread wall-clock time / controller-overhead costs across both Numba C-speed and PyTorch CPU implementations?

---

## 2. Locked Carrier & Shared Dynamics

- **Fast-Weight Memory Carrier**: `DeepNeuralMemory(dim=8, hidden=32, 552 parameters)`, 2-layer `SiLU` MLP with Titans-style momentum `SW = BETA0 * SW - eff_eta * gW`, `W = (1 - ALPHA0) * W + SW`, L2 gradient norm clipping `GRAD_CLIP = 4.0`, `ALPHA0 = 5e-4`, `BETA0 = 0.45`.
- **Step Size**:
  - Part 5A (Tracks 2 & 1): `ETA0 = 0.065` (identical to Phases 0–4).
  - Part 5B (Jena Climate): `ETA_JENA = 0.020` (pre-selected exclusively on `Val 2013–2014` during dev verification; zero `Test 2015–2016` contact).
- **Strict Causality**: At every step $t$, predict $\hat{y}_t = M_t(x_t)$, observe $y_t$, record pre-update squared error $\ell_t = \frac{1}{d}\|\hat{y}_t - y_t\|_2^2$, update causal telemetry, compute binary gate $g_t \in \{0, 1\}$, and apply the backward update iff $g_t = 1$ and remaining budget $B_{\text{rem}} > 0$.

---

## 3. Part 5A · Controlled Paired Block-Noise Ratio Sweep & Strong Baselines

### 3.1 Paired Block-Noise Stream Design (`src/irpn_ttt/phase5_tasks.py`)
- **Primary Task**: **Track 2** discrete whole-codebook associative recall (`n_keys=12`, bipolar `±1` codebooks, balanced key permutations, noise blocks draw independent random bipolar targets per step).
  - Held-out fresh paired groups: `N = 60`, `group_seed = 80000..80059` (`60 × 5 = 300` streams).
- **Replication Check**: **Track 1** continuous homologous-teacher regression (`dim=8`, `teacher_hidden=12`, `obs_sigma=0.03`, noise blocks draw fresh random homologous teacher per step).
  - Held-out fresh paired groups: `N = 60`, `group_seed = 85000..85059` (`60 × 5 = 300` streams).
- **Paired Structure per Group $i$**:
  - Noise ratios: $p_{\text{noise}} \in \{0\%, 10\%, 25\%, 50\%, 75\%\}$.
  - All 5 noise levels in group $i$ share: (a) identical total length $L_i \sim \text{Uniform}[560, 640]$, (b) identical 4 clean regime teachers/codebooks and frozen probes (with 40% probability of `R0` recurrence at block 3), (c) identical clean relative length weights (each clean block $\ge 28$ steps), and (d) identical randomized choice of 2 contiguous block-noise slots (0 blocks at `0%` noise; **zero scattered point-wise noise**; always $\ge 1$ post-clean noise block so `D_noise` is measurable for all $p_{\text{noise}} > 0$).
- **Budgets & Clean-Step-Matched Sensitivity Control**:
  - Primary budgets: $\rho \in \{0.20, 0.35\}$, where $B_{\text{init}} = \text{round}(\rho L_i)$.
  - Required disclosure at every noise level: empirical noise fraction, mean `N_clean`, `B_init / N_clean` budget-widening ratio, and actual `bwd_calls`.
  - **Clean-Step-Matched Budget Control**: At $p_{\text{noise}} = 50\%$ and $\rho = 0.20$ (both Track 2 and Track 1), re-evaluate all models with `b_init_override = round(0.20 * N_clean)` so `B_init / N_clean == 0.20` (matching the `0%` noise regime) to separate budget widening from true noise-avoidance gating.

### 3.2 Complete Model Roster (ZERO per-noise-level hyperparameter tuning!)
- **Non-learned baselines**: `B0_Frozen`, `B0_AllStep (100%)`, `B1_FixedInterval`, `B2_OnlineRandom`, `Ref_PhaseAware` (upper non-causal reference).
- **Frozen Prior Checkpoints (unmodified, clearly labeled by training origin)**:
  - Track 2 same-track (`results/phase4/checkpoints_t2_{rho35,rho20}/`, 8 seeds, train `62000+s*100..+23`, val `65000..65029`, `3,600` CMA-ES evals): `T2_Retrain_B3_Surp (4p)`, `T2_Retrain_B4_LP (5p)`, `T2_Retrain_A8 (11p)`, `T2_Retrain_A5 (91p)`.
  - Track 1 -> Track 2 gating zero-shot transfer (`results/checkpoints_{rho35,rho20}/`, 8 seeds, train `10000+s*100..+23`, val `20000..20029`, `4,320` CMA-ES evals): `ZeroShot_T1_B4_LP (5p)`, `ZeroShot_T1_A8 (11p)`, `ZeroShot_T1_A5 (91p)`.
  - Track 1 replication: `T1_B3_Surp (4p)`, `T1_B4_LP (5p)`, `T1_A8 (11p)`, `T1_A5 (91p)`.
- **Newly Trained Phase 5A Controls (saved under `results/phase5/checkpoints_5a_*/`)**:
  1. **`A8_NoFrust_Retrain (8p)`**: Exact structural ablation of `A8` removing ALL 3 frustration terms (`frust`, `s_fast * frust`, `frust * b_rem`) while retaining `[s_fast, s_slow, lp, b_rem, s_fast*lp, s_fast*b, s_fast*s_slow, bias]`. Verified `< 1e-14` identical to `A8` with indices `[2, 5, 8] = 0`. Trained from scratch with **identical** training streams, validation set, and CMA-ES budget (`3,600` evals on Track 2; `4,320` evals on Track 1; `S = 8` seeds).
  2. **`B6_PonderTTT (3p)` & `B6b_PonderTTT_Smooth (3p)`**: Dynamic Loss Threshold adapted from PonderTTT (*arXiv:2601.00894*): triggers $g_t = \mathbb{I}[\text{loss}_t > \tau_t]$ (raw) or $\mathbb{I}[\text{ema\_fast}_t > \tau_t]$ (smoothed), updates causal EMA update rate $r_t = (1-\gamma) r_{t-1} + \gamma g_t$ (init $r_0 = \rho_{\text{eff}}$), and adapts $\tau_{t+1} = \text{clip}(\tau_t + \kappa (r_t - \rho_{\text{eff}}),\ 0.02,\ 4.0)$. Evaluated under TWO calibration modes (zero test contact!):
     - **ValCal (1 profile, primary PonderTTT adaptation)**: calibrated exclusively on the 30 Dev/Val streams (`65000..65029` on Track 2; `20000..20029` on Track 1) via deterministic grid + Nelder-Mead (`~150` evals).
     - **Equal-Budget 8-Seed (`_8s`)**: ALSO trained across `S = 8` seeds with the identical CMA-ES Train/Val pipeline as `A8`/`B4` to rule out any under-optimization objection.

### 3.3 Pre-Registered Primary Contrasts & Statistical Protocol
- **Primary Metric**: Stream-mean pre-update **CleanMSE** on clean steps.
- **Secondary Metrics**: Track 2 `BitAcc`, post-noise forgetting `D_noise` (reporting exact `N_dn`), `P(g=1|clean)`, `P(g=1|noise)`, `bwd_calls`, `N_clean`, `B_init / N_clean`.
- **Pre-Registered Primary Interaction Contrasts (Difference-in-Differences, DiD)** on **Track 2** at **$\rho = 0.20$**:
  $$\text{DiD}_{50-0}(M_A, M_B) = \big[\text{CleanMSE}_{50\%}(M_A) - \text{CleanMSE}_{50\%}(M_B)\big] - \big[\text{CleanMSE}_{0\%}(M_A) - \text{CleanMSE}_{0\%}(M_B)\big]$$
  1. **Primary DiD-1**: `(T2_Retrain_B4_LP, T2_Retrain_A8)` — moderation of `A8` vs learning-progress `B4` across `50%` vs `0%` noise.
  2. **Primary DiD-2**: `(T2_Retrain_A8_NoFrust, T2_Retrain_A8)` — direct equal-budget attribution to the frustration channel across `50%` vs `0%` noise (plus direct point difference at `50%` and `75%` noise).
  3. **Primary DiD-3**: `(B6b_PonderTTT_Smooth_ValCal, T2_Retrain_A8)` (and raw `B6_PonderTTT_ValCal`, plus `_8s` variants) — moderation of `A8` vs dynamic loss threshold across `50%` vs `0%` noise.
  - Also report: `50%(clean-step-matched) - 0%` DiD, `ZeroShot_T1_A8` DiD checks, full `{0, 10, 25, 50, 75}%` curves at $\rho \in \{0.20, 0.35\}$, and Track 1 replication DiD.
- **Crossed Bootstrap (`B = 10,000`, deterministic seed `20261215`)**:
  - Resample `N = 60` paired stream-group columns jointly across models and noise levels.
  - Resample `S = 8` seed rows **jointly** ONLY when two models share the same training stream source; draw **independent** seed rows for cross-track (`ZeroShot_T1_*` vs `T2_Retrain_*`) or `ValCal (1-profile)` vs `8-seed` comparisons.
  - Report finite-sample conservative two-sided `p >= 2 / (B + 1) = 0.0002` (never `0.0000`).

---

## 4. Part 5B · Real-World Time Series (Jena Climate) & Wall-Clock Cost Audit

### 4.1 Dataset Provenance & Preprocessing (`src/irpn_ttt/phase5_tasks.py::load_jena_climate`)
- **Dataset**: Jena Climate (2009–2016), Weather Station at the Max Planck Institute for Biogeochemistry, Jena, Germany.
- **Public Distribution**: TensorFlow structured_data time-series tutorial mirror (`https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`, public educational/research release).
- **Cryptographic Integrity**:
  - ZIP (`13,568,290` bytes) SHA-256: `63D757501E92284A7DE7CDBEF0337F03B24E13EAD7AC2B5B8C86A18D8E38BA5B`
  - CSV (`420,551` 10-min rows, `15` cols) SHA-256: `9626D3964F7AFB3FA94B6F3D3A0E92FE96E4A4477C31ED9875CC64D6717C129F`
- **Subsampling & Hygiene**:
  - Top-of-hour subsampling `df[5::6]` $\to$ `70,091` hourly observations (matches TensorFlow tutorial).
  - Sentinel replacement: `-9999.0` wind velocity values (`bad_wv = 3`, `bad_max_wv = 4`) replaced with `0.0` (causal point-wise cleaning; `0` NaNs/Infs).
  - Timestamp continuity audit: `7` non-1h timestamp gaps (`max_gap_hours = 75.17h`, `0` duplicate/zero gaps), preserved as natural stream discontinuities without future interpolation.
- **Strict Chronological Partition & Causal Formulation**:
  - 8 physical state variables: $Z_t = [p, T, T_{\text{dew}}, rh, VP_{\text{def}}, \rho_{\text{air}}, w_x, w_y]$.
  - Standardization `mu_z, sd_z, mu_d, sd_d` fitted **EXCLUSIVELY** on `Train (2009–2012)`.
  - Causal input $x_t = [Z_n(p, T, rh, VP_{\text{def}})_t,\ \Delta Z_n(p, T, rh, VP_{\text{def}})_{t-1}]$ (clipped `[-4, 4]`).
  - Target $y_t = \Delta Z_n(\text{all 8 vars})_{t+1}$ (standardized 1-hour change, clipped `[-6, 6]`). Naive persistence ($\hat{Z}_{t+1} = Z_t$) corresponds identically to $\hat{y}_t = \mathbf{0}$.
  - Feedback delay: `1 hour` (standard 1-step-ahead online forecasting, `0` extra delayed steps).
  - Splits:
    - `Train (2009–2012)`: `35,086` aligned hourly steps (`58` non-overlapping `600h` training blocks).
    - `Val (2013–2014)`: `17,534` hourly steps (`100h` cold-start burn-in + `29` consecutive `600h` blocks, zero weight reset).
    - `Test (2015–2016)` (LOCKED): `17,469` hourly steps (`100h` cold-start burn-in + `28` consecutive `600h` blocks, **zero weight reset** across the entire 2-year horizon!).
  - Rolling budget pacing: burn-in `[0, 100)` has ceiling `round(rho * 100)`; each `600h` block `[100 + 600k, 100 + 600(k+1))` has ceiling `round(rho * 600)` (`120` updates at $\rho=0.20$; `210` at $\rho=0.35$) while memory weights, momentum, and controller states carry over continuously.

### 4.2 Jena Evaluation Scope & Models
- **Primary Result**: **100% Untouched Natural Jena Climate `2015–2016`** (`28` consecutive `600h` blocks = `16,800` post-burn-in evaluation hours), at $\rho \in \{0.20, 0.35\}$.
  - Models: `Naive_Persistence`, `B0_Frozen`, `B0_AllStep (100%)`, `B1_FixedInterval`, `B2_OnlineRandom`, `ZeroShot_T1_B4_LP`, `ZeroShot_T1_A8`, `ZeroShot_T1_A5`, `Jena_B6_PonderTTT_ValCal`, `Jena_B6b_PonderTTT_Smooth_ValCal`, `Jena_B6_PonderTTT_8s`, `Jena_B6b_PonderTTT_Smooth_8s`, `Jena_B3_Surp`, `Jena_B4_LP`, `Jena_A8_NoFrust_Retrain (8p)`, `Jena_A8_Retrain (11p)`, `Jena_A5_Retrain (91p)`.
  - Jena-retrained models use `S = 8` seeds (`2,400` CMA-ES evals = 2 restarts × 50 gens × 24 pop on 24 sampled `600h` Train blocks per seed, selecting best checkpoint strictly on full continuous `Val 2013–2014`!).
  - Stability metrics: overall mean MSE across the `16,800` evaluation hours, per-block (`N = 28`) mean ± block-SE, block-wise win rate vs `B1_FixedInterval` and `Jena_B4_LP`, paired block bootstrap 95% CI (and crossed seed × block bootstrap for multi-seed models), and actual realized update ratio.
- **Secondary Diagnostic (explicitly separated, NEVER replacing Natural Primary)**:
  - **Jena 2015–2016 + 20% Contiguous Sensor-Corruption Stress**: inject `12` deterministic `48h` contiguous sensor-fault blocks (total `576h`? No, to hit exact `20%` of `16,800h` = `3,360h`: `14` deterministic `240h` or `35` deterministic `96h` or `70` deterministic `48h` contiguous blocks — specifically `14` deterministic `240h` = 10-day contiguous telemetry outage bursts placed across the 28 blocks, replacing `Y` with independent `N(0, 1.5)` corrupted readings during fault hours, while scoring MSE **strictly on the untouched 80% natural hours**!). Wait: `48h` (2-day) sensor outages (`70` blocks? Too frequent) vs `72h` (3-day) or `120h` (5-day) outages: let's lock **`28` deterministic `120h` (5-day) contiguous sensor-outage blocks** (1 per 600h block at randomized non-boundary offset within each block = exact `20.0%` corrupted hours, matching the contiguous-block regime structure!) and score MSE strictly on the `80.0%` uncorrupted natural hours!

### 4.3 Repeated Single-Thread Wall-Clock & Controller-Overhead Audit
- **Hardware & Isolation**: Local CPU, single-threaded (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`), evaluated over the full `17,469`-step Jena Test stream (`rho = 0.20`).
- **Timing Protocol**: `2` unmeasured warm-up passes + `10` randomized interleaved timed passes using `time.perf_counter()`, reporting median, mean ± std (ms), $\mu\text{s}$/step, realized update ratio, net wall-clock speedup vs `AllStep (100%)`, and isolated Forward / Backward / Controller-Overhead breakdown (%).
- **Minimal-Path Fairness**: Every controller executes ONLY the telemetry operations it mathematically needs (`Frozen`: fwd only; `AllStep`: fwd + bwd; `FixedInterval`: fwd + modulo + conditional bwd; `PonderTTT`: fwd + 2-op EMA threshold + conditional bwd; `B4_LP` / `A8_NoFrust`: fwd + EMA + linear/bilinear + conditional bwd; `A8`: fwd + 5-feat EMA/frust + 11p bilinear + conditional bwd; `A5`: fwd + 11-feat incl. 8-step window + 91p MLP + conditional bwd).
- **Two Runtime Implementations**:
  1. **Numba C-speed (`float64`, `hidden=32`, `552 params`)** — exact engine used in all Phase 1–5 experiments.
  2. **Real PyTorch CPU (`nn.Sequential` + `autograd` + momentum SGD, `torch.set_num_threads(1)`)** — at carrier `hidden=32` (`552 params`, exact match) PLUS scaling audit at `hidden=128` (`2,184 params`) and `hidden=512` (`8,712 params`) over `4,000` Jena Test steps to measure how fixed `O(1)` gate overhead scales with carrier compute cost!
