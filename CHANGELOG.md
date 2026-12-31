# Changelog

All notable releases of `FAMDrift` are listed below. Only the latest release is kept on the GitHub Releases page; all historical git tags remain intact in git history.

## [2.0.0] - 2026-12-31
### Added
- Dual-track `v2` drift suite ([`src/drift_models_v2.py`](src/drift_models_v2.py)) strictly separating **Track 1 (`inductive`, zero test access)** from **Track 2 (`transductive_label_shift`, unlabeled `X_batch` only)**.
- 10-seed (`42–51`) `v2` tables (`results/tables/v2_*.csv`) and figures (`results/figures/v2_*.png`).
  - `ET500_rich182` (inductive): **`52.25%` `excl_SMSreg`** (`+10.88` pts vs. `ET18`), `18.56%` pooled Kappa.
  - `ET500_rich182_RegSLD_pooled` (label-shift): **`53.51 ± 10.28%`** pooled, **`26.13%`** Kappa, **`24.81%`** Macro-F1.
- GitHub Actions CI (`.github/workflows/ci.yml`), `pyproject.toml` (`pytest` + `ruff`), `.gitattributes` (LF line endings), and `.github/PULL_REQUEST_TEMPLATE.md`.
- Expanded test suite (`53` → `76` tests): `v2` CSV schema regression, markdown link & `results/README.md` completeness checks, `CITATION.cff` check, `RegSLD` temperature-flattening stability, `AURC`/`AUT` arithmetic, and unit tests for `audit_dataset.py`, `cv_and_batch_diagnostics.py`, and `label_consistency_probe.py`.

### Fixed
- Removed cross-model temperature flattening on `ET500_rich182_RegSLD_pooled` (which had fed `T = 1.63–1.93` NLL-scaled probabilities into `reg_sld_em` tuned on `DriftStack`'s `T ≈ 0.865`, inflating `Fjcon` to `0.395` and collapsing accuracy to `11.32%`).

### Changed
- Simplified [README.md](README.md) with CI/Python/MIT badges, one compact headline table, hero `v2` charts, and collapsible `<details>` for older plots.
- Synced [results/README.md](results/README.md), [docs/reproducing.md](docs/reproducing.md), and [CITATION.cff](CITATION.cff).

## [1.3.1] - 2026-12-19
- Consolidated all figures into `results/figures/`, varied figure orientations, simplified docs, and updated `CITATION.cff`.

## [1.3.0] - 2026-12-18
- Added 10-seed fast drift model track (`src/fast_models.py`), synthetic CI fixtures (`tests/synthetic_fixtures.py`), Pareto figure, and keep-latest release policy.

## [1.2.0] - 2026-12-17
- Added Seed-42 extended drift suite (`src/extended_models.py`), vectorized bootstrap/annealing, RFECV disk caching, and initial `pytest` suite.

## [1.1.4] - 2026-12-16
- Re-verified `metrics_summary.csv` end-to-end via `src/benchmark.py` and added environment summary helper.

## [1.1.0] - 2026-12-15
- Packaged repository with `LICENSE`, `CITATION.cff`, `docs/`, rewritten `README.md`, and compact summary figures.

## [1.0.1] - 2026-12-14
- Archived superseded 5-seed outputs and updated README layout.

## [1.0] - 2026-12-13
- Initial 10-seed KronoDroid benchmark with Macro-F1 upward-bias markers (`†`) and `ET18_all172` caveat.
