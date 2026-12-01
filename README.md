# BOF Soft Sensor — Journal of Process Control Reproducibility Package

> Research code and aggregate results accompanying a manuscript. The competition data are not redistributed.

This package accompanies a research manuscript on offline BOF soft-sensor benchmarking, causal process features, reliability-gated forecasting, and retrospective analyzer-feedback replay. This is an independent research extension of work on 2026 APMCM Problem B.

## Scope and limitations

- Reported predictive metrics use nested leave-one-heat-out (LOHO) evaluation across ten heats. Stress tests are synthetic/controlled analyses; replay is offline. These results do **not** establish real-time deployment or performance on a production plant.
- Runtime figures depend on hardware, software builds, and thread settings; they are not guaranteed timing specifications.
- The archived benchmark stores aggregate fold metrics, not frame-level prediction outputs. `scripts/rebuild_reference_archive.py` reconstructs a frozen benchmark using archived fold leads and selected expert settings; it does not rerun the original lag-selection and complete historical model-selection process. Some legacy baseline settings are tuned at the frozen lead.
- The included JSON/CSV files are aggregate, per-heat, per-model, or other summarized results. No raw competition workbooks or frame-level NPZ caches are included. Re-running analyses creates private, raw-derived NPZ caches; do not redistribute those caches or generated plots without reviewing rights and data terms.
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

The ten official APMCM Problem B `.xlsb` workbooks are intentionally not included. Visit the [APMCM official website](http://www.apmcm.org/), then navigate to Contest Problems, select 2026, and locate Problem B, *Dual-modal Temporal Information Fusion Modeling for Converter Steelmaking Process*, and its official attachments. Use the attachments under the organizer's terms. See [`data/README.md`](data/README.md) for the expected filenames and the `BOF_DATA_DIR` option. The prepared reference manifest records expected SHA-256 digests; the reconstruction script checks all ten files before reading them.

## Figures

From the package root, the default summary mode uses included aggregate results and skips figures requiring official data or generated frame caches:

```bash
python figures/make_figures.py
# equivalent:
python figures/make_figures.py --mode summary
```

It generates Figs. 1, 2, 5, 6, 8, 9, 10, and the graphical abstract. Figures 3, 4, 7, and 11 are skipped with a notice. Outputs go to `figures/output/` (PDF and graphical-abstract PNG) and `figures/preview/` (color and grayscale PNG previews).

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
python figures/make_figures.py --mode full
```

The first command rebuilds a private NPZ cache at `results/archive/task3_moe_predictions.npz` and an aggregate JSON report at `results/task3_smith_gate_eval.json`. The NPZ contains frame-level raw-derived measurements/predictions and is ignored by version control; do not share it. Later experiment commands also write caches and aggregate outputs, and may overwrite files in `results/` or generated figure directories. Back up any outputs you want to retain.

Optionally, after the cache is rebuilt, `python experiments/benchmark.py --archive-only` checks the included legacy printed Table 7 reference. This check depends on the reconstructed cache and aggregate reference files; it is not a standalone validation of the manuscript's JPC tables.

## Citation and rights

Please cite this repository and the version or commit used. No final publication citation is currently available.

The original software is distributed under the MIT [LICENSE](LICENSE), copyright 2026 plji. The included result files are computed summaries, not the underlying competition dataset. No rights are granted to competition data, problem materials, or other organizer content.
