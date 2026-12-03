# BOF Soft Sensor — Journal of Process Control Reproducibility Package

> Research code and aggregate results. The raw workbooks are not stored in the Git source tree.

This package accompanies *Reliability-Gated Multimodal Soft Sensing and Delayed-Feedback Replay for Basic Oxygen Furnace Off-Gas Estimation: A Causal Whole-Heat Evaluation*. It evaluates causal soft sensors and offline analyzer-feedback replay using a publicly available ten-heat industrial BOF dataset obtained online.

## Scope and limitations

- Reported predictive metrics use nested leave-one-heat-out (LOHO) evaluation across ten heats. Stress tests are synthetic/controlled analyses; replay is offline. These results do **not** establish real-time deployment or performance on a production plant.
- Runtime figures depend on hardware, software builds, and thread settings; they are not guaranteed timing specifications.
- The archived benchmark stores aggregate fold metrics, not frame-level prediction outputs. `scripts/rebuild_reference_archive.py` reconstructs a frozen benchmark using archived fold leads and selected expert settings; it does not rerun the original lag-selection and complete historical model-selection process. Some legacy baseline settings are tuned at the frozen lead.
- The included JSON/CSV files are aggregate, per-heat, per-model, or other summarized results. No raw workbooks or frame-level NPZ caches are included in Git. Re-running analyses creates private, raw-derived NPZ caches; do not redistribute those caches or generated plots without reviewing rights and data terms.
- The software is a research artifact, not a controller and not suitable for direct connection to a live plant.

## Repository layout

```text
src/            Shared workbook loader, feature construction, and model implementations
scripts/        Frozen-reference reconstruction and auxiliary benchmark runner
experiments/    Benchmark, ablation, extension, and diagnostic analyses
figures/        Manuscript figure-generation script
results/        Reviewed aggregate JSON/CSV tables and legacy benchmark references
data/README.md  Official workbook access instructions
```

## Environment

The existing workflow was exercised using Python 3.14.0 with these installed versions: NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, Numba 0.68.1, Matplotlib 3.10.9, Pillow 12.2.0, python-calamine 0.9.1, and threadpoolctl 3.8.0. A clean environment installation from `requirements.txt` has **not** been verified. A virtual environment and `pip install -r requirements.txt` are suggested, but package compatibility may vary by Python and platform.

## Data access

The ten third-party `.xlsb` workbooks are available through the original online data source under its terms. The [data access guide](data/README.md) lists the exact filenames and installation options. If you already have the separate workbook ZIP, extract it at the repository root to populate `data/Data/`. Otherwise, place the workbooks in that directory or set `BOF_DATA_DIR` to their location. `scripts/rebuild_reference_archive.py` verifies the ten workbook SHA-256 digests before reading them. The repository's MIT license covers original software, not the workbooks.

## Figures

From the package root, the default summary mode uses included aggregate results and skips figures requiring official data or generated frame caches:

```bash
python figures/make_figures.py
# equivalent:
python figures/make_figures.py --mode summary
```

The summary mode generates nine outputs: `fig1_framework`, `fig2_forecast_timing`, `fig5_paired_effects`, `fig6_baseline_comparison`, `fig8_smith_frontier`, `fig9_fault_monitoring`, `fig10_stress_and_stages`, `fig12_gating_mechanism`, and `graphical_abstract`. It skips the four data- or cache-dependent figures. The numbered prefixes are script identifiers, not necessarily the manuscript order: `fig1_framework.pdf` is manuscript Fig. 1, `fig12_gating_mechanism.pdf` is manuscript Fig. 3, and `fig4_clock_and_breaks.pdf` is manuscript Fig. 4. Outputs go to `figures/output/` (PDF and graphical-abstract PNG) and `figures/preview/` (color and grayscale PNG previews).

`--mode full` requires the authorized workbooks plus generated local caches from the workflow below. It checks prerequisites before generating the full figure set:

```bash
python figures/make_figures.py --mode full
```

## Reproduction workflow

Run commands from the package root. `BOF_DATA_DIR` may instead point to the dedicated directory containing the ten workbooks; when unset, the package checks `data/Data/`.

```bash
python scripts/rebuild_reference_archive.py
python experiments/benchmark.py
python experiments/ablation.py spectral
python experiments/ablation.py gate
python experiments/extra_baselines.py
python experiments/extensions.py
python experiments/phase3_diagnostics.py
python experiments/hard_switch_ablation.py
python figures/make_figures.py --mode full
```

The first command rebuilds a private NPZ cache at `results/archive/task3_moe_predictions.npz` and an aggregate JSON report at `results/task3_smith_gate_eval.json`. The NPZ contains frame-level raw-derived measurements/predictions and is ignored by version control; do not share it. Later experiment commands also write caches and aggregate outputs, and may overwrite files in `results/` or generated figure directories. Back up any outputs you want to retain.

Optionally, after the cache is rebuilt, `python experiments/benchmark.py --archive-only` checks the included legacy printed Table 7 reference. This check depends on the reconstructed cache and aggregate reference files; it is not a standalone validation of the manuscript's JPC tables.

### Table-by-table reproducibility boundary

| Manuscript / supplement result | Inputs and reproduction boundary |
| --- | --- |
| Main Table 1 and Supplementary Table S5: benchmarks | `experiments/benchmark.py` and `experiments/extra_baselines.py` use the workbooks and archived fold leads, and use the reconstructed reference predictions where needed for matched support. |
| Supplementary Table S2: spectral conditioning and clipping | The conditioning and clipping-policy routines in `src/solve_task1.py` and `src/solve_task3.py` operate from the workbooks. The legacy clipping analysis calibrates leads rather than reading the frozen outer-fold lead map; it is not a separate command in the workflow above. |
| Supplementary Tables S6 and S8: fixed-lead sensitivity (30 s and 35 s) | The 30 s and 35 s sensitivity runs in `experiments/extensions.py` use prespecified leads; they do not estimate or read frozen fold leads for these runs. Other matched ablations and sensitivity audits in Supplementary Tables S6–S10 use archived leads and reconstructed reference predictions where needed. |
| Main Table 2 and Supplementary Tables S11–S13: stress tests and hard-switch comparisons | `experiments/phase3_diagnostics.py` and `experiments/hard_switch_ablation.py` use archived fold leads, fold selections, and the locally generated spectral-ablation matched-row masks. `results/hard_switch_ablation.json` stores per-heat MAE, matched-row non-default routed-frame counts, and route-transition counts across successive matched rows for the clean baseline and all eight perturbations. The hard-switch script checks pre-existing stress MAEs before writing its aggregate report. |
| Main Table 3 and Supplementary Table S14: offline Smith replay, EMA gain sweep, and latency | `experiments/extensions.py` and `experiments/phase3_diagnostics.py` reproduce the replay, gain sweep, and single-thread latency measurements using archived leads and reconstructed or locally fitted model predictions as applicable. |
| Main Table 4: zero-horizon analyzer fault monitoring | `experiments/phase3_diagnostics.py` reproduces the injected-fault detection delays and healthy out-of-fold false-alarm rates using archived leads and locally fitted or reconstructed model predictions. |

The frozen lead map is in `results/archive/task3/step3_nested_benchmark.json` (the V3 archive has the same fold leads). `scripts/rebuild_reference_archive.py` reconstructs reference predictions using archived leads and selected settings; it does not rerun the original lag search or the full legacy model selection.

## Citation and rights

Please cite this repository and the version or commit used. No final publication citation is currently available.

The original software is distributed under the MIT [LICENSE](LICENSE), copyright 2026 plji. The included result files are computed summaries, not the underlying third-party dataset. No rights to the workbooks are granted by this repository.
