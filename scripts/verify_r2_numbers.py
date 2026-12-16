"""Verify exact 5A single-level CIs for A8_NoFrust vs A8 and PonderTTT variants for R2 Erratum 007."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "results" / "phase5" / "phase5a_noise_sweep_results.json").read_text(encoding="utf-8"))
for rk in ("track2_rho20", "track2_rho35", "track1_rho20", "track1_rho35"):
    ev = d["evaluations"][rk]
    a8 = "T2_A8_Retrain" if rk.startswith("track2") else "T1_A8"
    nf = "T2_A8_NoFrust_Retrain" if rk.startswith("track2") else "T1_A8_NoFrust_Retrain"
    print(f"\n=== {rk} ===")
    for pk in (f"{nf}__vs__{a8}", f"B6_PonderTTT_ValCal__vs__{a8}", f"B6b_PonderTTT_Smooth_ValCal__vs__{a8}"):
        pd = ev["point_diffs_crossed_boot"][pk]
        parts = []
        for l in ("00", "25", "50", "75", "50_matched"):
            if l in pd:
                r = pd[l]
                parts.append(f"{l}:{r['diff_A_minus_B']:+.4f}[{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}](p={r['p_crossed_boot']:.4f})")
        print(f"  {pk:44s} | " + " | ".join(parts))
