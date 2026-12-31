# FAMDrift — Family-Level Android Malware Drift

[![CI](https://github.com/shrihxn/famdrift/actions/workflows/ci.yml/badge.svg)](https://github.com/shrihxn/famdrift/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reproducible benchmark measuring how duplicate leakage, shifting family priors, anomalous build dates, and tree-sampling variance drive accuracy collapse (`84.8%` → `28.1%`) in static Android malware family classification on KronoDroid (`2008–2020`, `172` static features: `6` manifest totals + `166` binary permissions).

> **Scope:** Pipeline-level study on KronoDroid's pre-extracted static features (no API-package features or raw APKs). Full tables, confidence intervals, and caveats live in [docs/results.md](docs/results.md) and [docs/limitations.md](docs/limitations.md).

## Headline Results (`POOLED_2017_2020`, `n=8,921`; `excl_SMSreg`, `n=4,335`)

| Track | Model | Pooled Acc (%) | Kappa (%) | Macro-F1 (%) | Excl. `SMSreg` (%) | Dedup Temp. (%) |
|---|---|---:|---:|---:|---:|---:|
| Baseline (10-seed) | `ET18` (`RFECV`) | 28.07 ± 3.76 | 14.60 | 21.56 | 41.37 | 26.41 |
| Baseline (10-seed) | `ET500_all172` | 30.11 ± 0.99 | 14.81 | 23.73 | 40.91 | 29.76 |
| Fast Track (10-seed) | `FastDriftBlend` | 27.61 | 14.47 | **26.17** | 45.60 | **30.10** |
| `v2` Inductive (10-seed) | **`ET500_rich182`** | 29.68 ± 0.60 | 18.56 | 22.15 | **52.25** | 29.97 |
| `v2` Inductive (10-seed) | `RF500_tfidf_u` | 29.59 ± 0.74 | 17.96 | 23.34 | 49.43 | 28.30 |
| `v2` Label-Shift (10-seed)¹ | **`ET500_rich182_RegSLD_pooled`** | **53.51 ± 10.28** | **26.13** | 24.81 | 21.90 | 29.33 |

¹ *Uses unlabeled `X_batch` only (zero `y_test`). See [docs/limitations.md](docs/limitations.md) for the `SMSreg`-vs-`excl_SMSreg` trade-off and residual `Fjcon` variance (`q_hat = 0.103 ± 0.042`).*

## Visual Highlights

<table>
  <tr>
    <td align="center" width="52%">
      <img src="results/figures/v2_inductive_and_shift_comparison.png" alt="Dual-track v2 model comparison against baselines" width="460">
      <br><sub><b>Dual-track <code>v2</code> comparison</b> — Baselines vs. Track 1 Inductive vs. Track 2 Label-Shift.</sub>
    </td>
    <td align="center" width="48%">
      <img src="results/figures/v2_calibration_rejection_priors.png" alt="v2 calibration ECE, selective rejection, and label-shift priors" width="420">
      <br><sub><b>Calibration, rejection &amp; priors</b> — ECE vs. coverage, AURC, and Track 2 <code>q_hat</code>.</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Show baseline, fast-track &amp; extended plots</b> (12 more figures in <code>results/figures/</code>)</summary>
<br>
<p align="center">
  <img src="results/figures/fast_speed_vs_accuracy.png" alt="Fast Track vs. Baseline Speed-Accuracy Pareto Frontier" width="720">
  <br><sub><b>Fast Track Pareto frontier</b> — wall-clock time/seed vs. accuracy and Macro-F1.</sub>
</p>
<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/accuracy_across_splits.png" alt="ET18 accuracy across splits" width="350">
      <br><sub><b>Accuracy across splits</b> — random, dedup, and temporal.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/dedup_gap_decomposition.png" alt="Matched-35 dedup gap ladder" width="365">
      <br><sub><b>Matched-35 dedup ladder</b> — <code>28.35</code>-pt gap decomposition.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/et18_vs_et500_variance.png" alt="ET18 vs ET500 variance" width="310">
      <br><sub><b>Tree-sampling noise</b> — <code>ET(18)</code> vs. <code>ET(500)</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/top3_family_shares.png" alt="Top-3 family shares" width="360">
      <br><sub><b>Family share shift</b> — <code>SMSreg</code> is <code>51.4%</code> of pooled test.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/june15_2018_scenarios.png" alt="6/15/2018 batch effect" width="350">
      <br><sub><b>6/15/2018 batch effect</b> — pooled Acc &amp; Macro-F1.</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/extended_model_comparison.png" alt="Extended benchmark comparison" width="330">
      <br><sub><b>Extended benchmark (Seed 42)</b> — pooled Acc, excl. <code>SMSreg</code> &amp; MF1.</sub>
    </td>
  </tr>
</table>
<p align="center">
  <img src="results/figures/extended_calibration_rejection_aut.png" alt="Extended calibration, rejection, and AUT" width="720">
  <br><sub><b>Extended diagnostics (Seed 42)</b> — ECE, risk-coverage abstention, and AUT.</sub>
</p>
</details>

## Quickstart

Clone this repo (no APKs or datasets are redistributed; see [data/README.md](data/README.md)). Full script order and flags are in [docs/reproducing.md](docs/reproducing.md).

```bash
git clone https://github.com/shrihxn/famdrift.git && cd famdrift
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-lock.txt -r requirements-dev.txt  # Windows: .venv\Scripts\python.exe

# Run synthetic test suite (76 tests, no KronoDroid download needed) & lint
.venv/bin/python -m pytest tests/ -v
.venv/bin/python -m ruff check src tests

# Synthetic CLI smoke run (no dataset required)
.venv/bin/python src/fast_models.py --dataset synthetic --seeds 42 --skip-write --no-cache

# Full KronoDroid runs (after cloning https://github.com/aleguma/kronodroid into data/kronodroid)
.venv/bin/python src/benchmark.py --mode fast   # 10-seed fast track (~23.6 min)
.venv/bin/python src/benchmark.py --mode v2     # 10-seed dual-track v2 (~2 h 23 min)
.venv/bin/python src/make_figures.py --mode all
```

## Repository Map

| Path | What's inside |
|---|---|
| `src/` | CLI entry point [`benchmark.py`](src/benchmark.py), dual-track [`drift_models_v2.py`](src/drift_models_v2.py), baseline/control/fast/extended pipelines, and [`make_figures.py`](src/make_figures.py) |
| `tests/` | `76` KronoDroid-free `pytest` unit, schema-regression, docs-link, audit-script, and synthetic E2E tests |
| `docs/` | [`results.md`](docs/results.md), [`methodology.md`](docs/methodology.md), [`limitations.md`](docs/limitations.md), [`reproducing.md`](docs/reproducing.md), [`glossary.md`](docs/glossary.md) |
| `results/` | Complete inventory in [`results/README.md`](results/README.md) (`27` CSVs, `9` text audits, `14` PNGs; `cache/` gitignored) |
| `.github/` | Automated CI workflow ([`ci.yml`](.github/workflows/ci.yml)) and [`PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) |

## Key Caveats

1. **Duplicate & time-split effects:** The `28.35`-pt matched-35 dedup gap decomposes into `-12.95` pts family-proportion shift, `+2.29` pts date grouping, and `-17.69` pts time-ordered split effect (bundling drift with cross-family vector collisions).
2. **Tree-sampling noise & CI precedence:** Cite `ET500_all172` (`30.11 ± 0.99%`) alongside `ET18` (`28.07 ± 3.76%`; no-RFECV `ET18_all172` spans `25.0–68.2%` across seeds). Prefer [`metrics_summary.csv`](results/tables/metrics_summary.csv) CIs.
3. **Date clusters & Macro-F1 bias:** Keeping `'2/29/2008'` shifts pooled `ET18` (`32.28%` vs. `28.07%`); `'6/15/2018'` lifts Macro-F1 (`15.09%†` → `21.56%`).
4. **`v2` trade-offs:** `ET500_rich182` wins inductive `excl_SMSreg` (`52.25%`) while multi-family stacking dilutes under drift (`38.70%`); `RegSLD` boosts pooled accuracy (`53.51%`) while trading off `excl_SMSreg` (`21.90%`).

## Citation & License

- **License:** MIT ([LICENSE](LICENSE)) · **Changes:** [CHANGELOG.md](CHANGELOG.md) · **Cite:** [CITATION.cff](CITATION.cff)
- Built on **KronoDroid** (Guerra-Manzanares et al., *Computers & Security* 110, 2021; thesis-extract notes in [kronodroid_definitions.txt](results/diagnostics/kronodroid_definitions.txt)), evaluating **MAPFam**'s static pipeline (Kumar et al., IEEE SIN 2021), motivated by **TESSERACT** (Pendlebury et al., USENIX Security 2019).
- **Release policy:** Only the latest GitHub release is shown on the Releases page; all historical git tags remain in git history ([docs/reproducing.md](docs/reproducing.md#5-release--tag-policy)).
