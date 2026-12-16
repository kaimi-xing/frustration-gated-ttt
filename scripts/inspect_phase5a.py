"""Print comprehensive diagnostic tables from phase5a_noise_sweep_results.json."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "results" / "phase5" / "phase5a_noise_sweep_results.json").read_text(encoding="utf-8"))

for key in ("track2_rho20", "track2_rho35", "track1_rho20", "track1_rho35"):
    ev = d["evaluations"][key]
    print(f"\n==================== {key} ====================")
    is_t2 = key.startswith("track2")
    models = (
        [
            "B0_Frozen", "B0_AllStep", "Ref_PhaseAware", "B1_FixedInterval", "B2_OnlineRandom",
            "B6_PonderTTT_ValCal", "B6b_PonderTTT_Smooth_ValCal",
            "T2_B6_PonderTTT_8s", "T2_B6b_PonderTTT_Smooth_8s",
            "T2_B3_Surp", "T2_B4_LP", "T2_A8_NoFrust_Retrain", "T2_A8_Retrain", "T2_A5_Retrain",
            "ZeroShot_T1_B4_LP", "ZeroShot_T1_A8_NoFrust", "ZeroShot_T1_A8", "ZeroShot_T1_A5",
        ]
        if is_t2 else
        [
            "B0_Frozen", "B0_AllStep", "Ref_PhaseAware", "B1_FixedInterval", "B2_OnlineRandom",
            "B6_PonderTTT_ValCal", "B6b_PonderTTT_Smooth_ValCal",
            "T1_B6_PonderTTT_8s", "T1_B6b_PonderTTT_Smooth_8s",
            "T1_B3_Surp", "T1_B4_LP", "T1_A8_NoFrust_Retrain", "T1_A8", "T1_A5",
        ]
    )
    for lvl in ("00", "10", "25", "50", "75", "50_matched"):
        if lvl not in ev["metrics_by_level"]:
            continue
        meta = ev["level_metadata"][lvl]
        print(
            f"\n--- p={lvl} | emp_noise={meta['empirical_noise_frac_mean']*100:.2f}% "
            f"| L={meta['length_mean']:.1f} | N_cl={meta['n_clean_mean']:.1f} "
            f"| B_init={meta['b_init_mean']:.1f} | B/N_cl={meta['b_init_over_n_clean_mean']:.3f} ---"
        )
        ml = ev["metrics_by_level"][lvl]
        for m in models:
            r = ml[m]
            pgn = f"{r['p_g_noise_mean']:.3f}" if r["p_g_noise_mean"] is not None else "  -  "
            dn = f"{r['d_noise_mean']:+.3f}" if r["d_noise_mean"] is not None else "   -  "
            print(
                f"  {m:28s} | MSE={r['clean_mse_mean']:.4f} (sd={r['clean_mse_seed_std']:.4f}) "
                f"| Bit={r['bit_acc_mean']*100:5.1f}% | bwd={r['bwd_calls_mean']:5.1f} "
                f"| pgC={r['p_g_clean_mean']:.3f} pgN={pgn} | Dn={dn} (N_dn={r['n_dn_valid_per_seed']})"
            )

    print(f"\n--- Key Point Diffs & DiD ({key}) ---")
    for pk, ddict in ev["did_contrasts_crossed_boot"].items():
        if any(tag in pk for tag in ("B4_LP__vs__", "NoFrust", "PonderTTT_Smooth_ValCal__vs__", "PonderTTT_ValCal__vs__", "PonderTTT_Smooth_8s__vs__", "FixedInterval__vs__", "ZeroShot_T1_A8__vs__T2_A8")):
            d50 = ddict["50_minus_00"]
            d25 = ddict["25_minus_00"]
            d75 = ddict["75_minus_00"]
            p00 = ev["point_diffs_crossed_boot"][pk]["00"]
            p50 = ev["point_diffs_crossed_boot"][pk]["50"]
            dm_str = ""
            if "50_matched_minus_00" in ddict:
                dm = ddict["50_matched_minus_00"]
                dm_str = f" | DiD_50m={dm['did_hi_minus_lo']:+.4f} [{dm['did_ci95'][0]:+.4f},{dm['did_ci95'][1]:+.4f}] p={dm['p_did_crossed_boot']:.4f}"
            print(
                f"  {pk:56s} | gap00={p00['diff_A_minus_B']:+.4f}(p={p00['p_crossed_boot']:.4f}) "
                f"| gap50={p50['diff_A_minus_B']:+.4f}(p={p50['p_crossed_boot']:.4f}) "
                f"| DiD25={d25['did_hi_minus_lo']:+.4f}(p={d25['p_did_crossed_boot']:.4f}) "
                f"| DiD50={d50['did_hi_minus_lo']:+.4f} [{d50['did_ci95'][0]:+.4f},{d50['did_ci95'][1]:+.4f}] p={d50['p_did_crossed_boot']:.4f}"
                f"{dm_str}"
            )
