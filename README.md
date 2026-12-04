# Ice Worlds or Ocean Worlds?

A diagnostic audit of machine-learning climate emulators for tidally locked exoplanets.

Luis Antonio Bala · Independent Researcher

[ThousandWorlds](https://arxiv.org/abs/2606.18338) (Stevenson et al., 2026) is a benchmark in which
emulators learn to reproduce the output of 3-D climate models (GCMs). It scores them mainly on map
accuracy. This repository asks whether the released baseline predictions also get the things a
planetary scientist would care about:

| | Diagnostic | Question |
|---|---|---|
| D1 | Temperature bias | Is the emulator too warm or too cold, and where on the planet? |
| D2 | Open-ocean fraction | Does it tell frozen planets from partly or fully unfrozen ones? |
| D3 | Radiation consistency | Do its absorbed-starlight and emitted-heat maps make physical sense? |
| D4 | Inter-GCM yardstick | How large is its error compared with the disagreement between two GCMs? |

No model is trained or tuned here. Ten released baseline methods and a training-mean reference are
evaluated as released.

**Status:** work in progress, not peer reviewed.

![Accuracy against energy balance](results/figures/talk/t5_accuracy_vs_physics.png)

## Main results so far

All on the `multi-partial` test set. The named table in [`results/tables/`](results/tables/) holds the
numbers and their 95 % intervals.

| Result | Table |
|---|---|
| GPLFR, PPCA-ICM and PCA-MLP are 2.2–2.9 K too warm on average, with a larger bias at night than by day. | `d1_ts_bias.csv`, `day_night_contrast.csv` |
| The best Snowball scores find 10 of 13 truly frozen cases; the training-mean reference finds none. | `gate_c_regime_counts.csv` |
| Mean top-of-atmosphere imbalance is 0.6–1.0 W m⁻² for the five compressed-pattern methods and 4.0–26.3 W m⁻² for the four direct-field neural networks (true GCMs: 0.8 W m⁻²). | `d3_consistency.csv`, `truth_toa_imbalance.csv` |
| At a stated 90 %, global-temperature intervals contain the truth 82 % of the time for GPLFR and 67 % for PPCA-ICM (a perfect 64-sample ensemble: 87 %). | `ensemble_coverage.csv` |
| GPLFR's error is below the UM–ExoCAM disagreement for global temperature (ratio 0.58) and albedo (0.46), but not clearly for open ocean (0.74) or the greenhouse parameter (1.05). | `d4_yardstick.csv` |

**Read these with their limits:**

- "Truth" means a climate model, not an observed planet.
- The dataset has no sea-ice variable. "Open ocean" is a surface-temperature threshold only.
- One training seed is released. Intervals reflect which planets were sampled, not retraining.
- Snowball and Ice-Free cases are few, and each comes mostly from one GCM.
- Many comparisons are made without a multiple-testing correction.
- Several results differ between subsets or GCMs. Check the tables before generalising.
- The audit describes what the predictions do. It does not establish why.

## Repository layout

```
METHODS.md          definitions, decision rules, dataset notes and references
requirements.txt    pinned Python packages
src/metrics.py      all diagnostic mathematics
src/plotstyle.py    shared figure style
scripts/            numbered pipeline, run in order
tests/              checks of src/metrics.py on synthetic planets with known answers
results/tables/     every number, as CSV       (column guide: results/tables/README.md)
results/figures/    figures and captions       (figure guide: results/figures/README.md)
data/               local ensemble samples     (created by script 00, not tracked)
```

## Installation

The scripts expect the benchmark to be checked out **next to** this repository:

```
some-folder/
├── ThousandWorlds/      the benchmark (code, dataset, released predictions)
└── ice-or-ocean-exoplanet-emulator/   this repository (any folder name works)
```

Starting inside `some-folder/`:

```bash
git clone https://github.com/astroautomata/ThousandWorlds.git
git -C ThousandWorlds checkout 4b4fe292d06d26f2ed936b41876ef5ce4ced5971

git clone https://github.com/lbala73/ice-or-ocean-exoplanet-emulator.git
cd ice-or-ocean-exoplanet-emulator
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`
(macOS, Linux), then:

```bash
pip install -r requirements.txt
pip install -e ../ThousandWorlds
python -m pytest -q
```

The tests need no data. Only Windows with Python 3.14 has been tried.

## Data

Nothing from the benchmark is stored in this repository except derived values in `results/`. Allow
about 6 GB of disk, plus at least 5 GB free while script 00 runs.

**1. Dataset and deterministic baselines**, with the official downloader:

```bash
python -c "import thousandworlds as tw; tw.download_dataset()"
python -c "import thousandworlds as tw; tw.download_baselines(archives=['results-baselines-multi-partial-deterministic.tar.gz', 'results-baselines-multi-complete-deterministic.tar.gz', 'results-baselines-single-complete-deterministic.tar.gz', 'results-baselines-multi-partial-gplfr.tar.gz'])"
```

Always pass `archives=`; without it every archive is downloaded.

**2. The three large probabilistic archives.** Script 00 streams each one, keeps the mean predictions
in `../ThousandWorlds/results/` and keeps the temperature and radiation fields of the samples in
`data/`. The archive itself is never saved.

```bash
python scripts/00_fetch_archive.py multi-partial ppca_icm
python scripts/00_fetch_archive.py multi-complete ppca_icm
python scripts/00_fetch_archive.py multi-complete gplfr
```

## Running the audit

Run from the repository root, in this order. Later steps read earlier outputs.

| Step | Command | What it does | Writes |
|---|---|---|---|
| 1 | `python scripts/01_inspect_data.py` | Prints shapes, units, masks and available predictions | nothing |
| 2 | `python scripts/02_check_truth.py` | Describes the true test planets; counts Snowballs (Gate A) | `gate_a_*`, `truth_*` |
| 2b | `python scripts/02b_bin_counts.py` | Counts planets per temperature and stellar-flux bin | `d1_bin_counts.csv` |
| 3 | `python scripts/03_audit_models.py` | Reproduces released errors (Gate B), then D1–D3 | `gate_b`, `d1_*`, `d2_*`, `d3_*` and others |
| 4 | `python scripts/04_shared_planets.py` | D4 on planets simulated by both GCMs | `d4_*` |
| 5 | `python scripts/05_sensitivity.py` | Threshold sensitivity (Gate C) and paired comparisons | `gate_c_*`, `paired_comparisons.csv` |
| 6 | `python scripts/06_make_figures.py` | Core figures | `results/figures/fig*` |
| 7 | `python scripts/07_extra_figure_data.py` | Numbers for the extra figures, calibration, day–night contrast | several CSVs |
| 8 | `python scripts/08_extra_figures.py` | Talk and supplementary figures | `results/figures/talk/`, `paper_extra/` |

Steps 6 and 8 need only the committed CSVs, so the figures can be redrawn without downloading data.

The bootstrap uses fixed random seeds. Redrawn PDF files differ from the committed ones in their
embedded timestamps even when the figure is unchanged.

## Credits and licence

- **Citing this work:** see [`CITATION.cff`](CITATION.cff).
- **Benchmark:** Stevenson et al. (2026), *ThousandWorlds*, arXiv:2606.18338. The dataset
  ([doi:10.57967/hf/8695](https://doi.org/10.57967/hf/8695)) is licensed CC BY 4.0 and the benchmark
  code is MIT. Tables and figures here are derived from that dataset and its released predictions.
  If you use them, cite the benchmark.
- **Colour maps:** F. Crameri's Scientific colour maps. Full references are in
  [`METHODS.md`](METHODS.md).
- **Code** in this repository: MIT ([`LICENSE`](LICENSE)).
- **Tables, figures and text:** CC BY 4.0 ([`LICENSE-CC-BY-4.0.md`](LICENSE-CC-BY-4.0.md)).
