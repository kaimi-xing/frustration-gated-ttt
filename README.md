# When Is an Online Update Worth the Compute? (Code & Protocol Release)

Official code, pre-registered experimental protocol, unit tests, and lightweight result summaries accompanying the short paper:
**"When Is an Online Update Worth the Compute? Efficacy, Boundaries, and Real-Series Evaluation of Frustration-Gated Test-Time Training"**.

- **Author**: Keming Xing ([ORCID: 0009-0009-3193-343X](https://orcid.org/0009-0009-3193-343X))
- **Contact**: `kaimi2026@yeah.net`
- **Preprint (Zenodo)**: [https://zenodo.org/records/25269905](https://zenodo.org/records/25269905) (`DOI: 10.5281/zenodo.25269905`)
- **Zenodo Artifacts Archive**: [https://zenodo.org/records/25268129](https://zenodo.org/records/25268129) (`DOI: 10.5281/zenodo.25268129`)

## Repository Layout

- `PROTOCOL_PHASE5_LOCKED.md`: Pre-registered Phase 5 protocol (SHA-256: `285C919930BCEA9D67EFB38CC98D696F7AF9304D872EAF43B0823E6D2D181B58`).
- `src/irpn_ttt/`:
  - `memory.py`: Fixed 552-parameter Titans-style 2-layer `SiLU` neural memory (`DeepNeuralMemory`) with exact analytic gradients.
  - `controllers.py` & `phase5_controllers.py`: 11-parameter bilinear gate (`A8`), 8-parameter retrained no-frustration ablation (`A8_NoFrust_Retrain`), local 6-parameter learning-progress gate (`B4_LearningProgress`), and locally adapted 3-parameter PonderTTT-style dynamic threshold gates (`B6_PonderTTT`, `B6b_PonderTTT_Smooth`).
  - `tasks.py`, `tasks_track2.py`, `phase5_tasks.py`: Zero-mean homologous-noise continuous/discrete generators and chronological Jena Climate loader.
  - `fast_rollout.py` & `phase3_rollout.py`: Numba-accelerated rollout engines verified against pure-Python mirrors.
- `scripts/`: Reproducible training, evaluation, statistical verification (`verify_r2_numbers.py`, `inspect_phase5a.py`), and plotting (`plot_phase5.py`) scripts.
- `tests/`: Unit and causality parity tests (`pytest`).
- `results/phase5/`: Summary JSON files and publication figures (`phase5a_fig1_noise_ratio_and_did.png`, `phase5b_fig2_jena_natural_and_stress.png`).

## Frozen Checkpoints & Raw Error Matrices (Zenodo Archive)

Frozen multi-seed checkpoints and raw `.npz` stream/block error matrices (`phase5a_raw_clean_mse_matrices.npz`, `phase5b_jena_block_matrices.npz`) are archived on Zenodo:
- Zenodo Archive: [https://zenodo.org/records/25268129](https://zenodo.org/records/25268129) (DOI: `10.5281/zenodo.25268129`)

To run full bootstrap re-verification locally, extract the Zenodo archive's `results/` folder into the repository root.

## Quick Verification

```bash
pip install -r requirements.txt
pytest tests/test_phase5_dev.py
python scripts/verify_r2_numbers.py
python scripts/inspect_phase5a.py
```

## Public Dataset Acquisition (Jena Climate 2009-2016)

We do **not** redistribute the raw Jena Climate CSV. To reproduce Phase 5B from scratch, download the public TensorFlow mirror file into `data/phase5_real/`:

- URL: `https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip`
- Expected ZIP SHA-256: `63D757501E92284A7DE7CDBEF0337F03B24E13EAD7AC2B5B8C86A18D8E38BA5B`
- Expected extracted CSV SHA-256: `9626D3964F7AFB3FA94B6F3D3A0E92FE96E4A4477C31ED9875CC64D6717C129F`

`src/irpn_ttt/phase5_tasks.py::load_jena_climate` verifies the CSV SHA-256 automatically before running.

## Implementation Notes

- **PonderTTT Adaptation**: `B6_PonderTTT` and `B6b_PonderTTT_Smooth` are local supervised-feedback adaptations with validation-set MSE calibration and additive clipped threshold updates (distinct from the original self-supervised quantile initialization and `|tau|`-scaled update in Sim, arXiv:2601.00894).
- **Timing Proxy Note**: The `B4_LP` entries in `phase5b_jena_results.json["wallclock_audit"]` correspond to a simplified 6-term proxy in `scripts/run_phase5b_jena.py` (lines 434, 673) and are excluded from the paper's timing table; all formal prediction results and `A8` timings are unaffected.

## Citation

```bibtex
@misc{xing2026frustrationttt,
  title={When Is an Online Update Worth the Compute? Efficacy, Boundaries, and Real-Series Evaluation of Frustration-Gated Test-Time Training},
  author={Xing, Keming},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.25269905},
  url={https://doi.org/10.5281/zenodo.25269905}
}
```
