"""Repository hygiene, docs integrity, v2 CSV schema regression, and figure smoke tests."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import drift_models_v2  # noqa: E402
import make_figures  # noqa: E402


def test_v2_csv_schemas_and_integrity() -> None:
    tables = REPO_ROOT / "results" / "tables"
    specs = {
        "v2_metrics_summary.csv": (drift_models_v2.METRICS_SUMMARY_COLS, 298),
        "v2_calibration_rejection_aut.csv": (drift_models_v2.CAL_REJ_AUT_COLS, 688),
        "v2_label_shift_priors.csv": (drift_models_v2.LABEL_SHIFT_PRIORS_COLS, 603),
        "v2_vs_baseline_comparison.csv": (drift_models_v2.COMPARISON_COLS, 302),
        "v2_timing_log.csv": (drift_models_v2.TIMING_COLS, 890),
    }

    loaded: dict[str, pd.DataFrame] = {}
    for fname, (expected_cols, expected_rows) in specs.items():
        path = tables / fname
        assert path.exists(), f"Missing {path}"
        df = pd.read_csv(path)
        assert list(df.columns) == list(expected_cols), f"Column mismatch in {fname}"
        assert len(df) == expected_rows, f"Row count mismatch in {fname}: {len(df)} != {expected_rows}"
        loaded[fname] = df

    ms = loaded["v2_metrics_summary.csv"]
    assert set(ms["track"]) == {drift_models_v2.TRACK_INDUCTIVE, drift_models_v2.TRACK_SHIFT}
    assert ms["acc_mean"].between(0.0, 100.0).all()
    assert ms["kappa_mean"].between(-100.0, 100.0).all()
    assert ms["mf1_present_mean"].between(0.0, 100.0).all()
    assert np.all(np.isfinite(ms["acc_mean"]))

    priors = loaded["v2_label_shift_priors.csv"]
    assert set(priors["track"]) == {drift_models_v2.TRACK_SHIFT}
    sums = priors.groupby(["model", "window"])["q_hat_mean"].sum()
    assert np.allclose(sums.to_numpy(dtype=np.float64), 1.0, atol=1e-3)
    actual_sums = priors.groupby(["model", "window"])["q_actual"].sum()
    assert np.allclose(actual_sums.to_numpy(dtype=np.float64), 1.0, atol=1e-3)

    cal = loaded["v2_calibration_rejection_aut.csv"]
    assert set(cal["record_type"]) == {"calibration", "rejection", "topk", "aut"}

    tm = loaded["v2_timing_log.csv"]
    assert (tm["total_sec"] >= 0.0).all()
    assert np.all(np.isfinite(tm["total_sec"]))


def test_markdown_internal_links_valid() -> None:
    md_files = sorted(
        p for p in REPO_ROOT.rglob("*.md")
        if ".venv" not in p.parts and "data" not in p.parts and ".pytest_cache" not in p.parts
    )
    assert len(md_files) >= 8
    broken: list[tuple[str, str]] = []
    for mf in md_files:
        text = mf.read_text(encoding="utf-8")
        for m in re.finditer(r"\]\(([^)#]+)(?:#[^)]*)?\)", text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if not (mf.parent / target).resolve().exists():
                broken.append((str(mf.relative_to(REPO_ROOT)), target))
        for m in re.finditer(r'src="([^"]+)"', text):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://")):
                continue
            if not (mf.parent / target).resolve().exists():
                broken.append((str(mf.relative_to(REPO_ROOT)), target))
    assert broken == [], f"Broken markdown/image links: {broken}"


def test_results_readme_lists_all_figures_and_tables() -> None:
    readme_text = (REPO_ROOT / "results" / "README.md").read_text(encoding="utf-8")
    tables = sorted(p.name for p in (REPO_ROOT / "results" / "tables").glob("*.csv"))
    figures = sorted(p.name for p in (REPO_ROOT / "results" / "figures").glob("*.png"))
    missing_tables = [t for t in tables if f"tables/{t}" not in readme_text]
    missing_figs = [f for f in figures if f"figures/{f}" not in readme_text]
    assert missing_tables == [], f"Unlisted CSVs in results/README.md: {missing_tables}"
    assert missing_figs == [], f"Unlisted PNGs in results/README.md: {missing_figs}"


def test_citation_cff_has_required_fields() -> None:
    text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    for field in ("cff-version:", "title: FAMDrift", "version:", "date-released:", "license: MIT", "repository-code:"):
        assert field in text, f"Missing {field!r} in CITATION.cff"
    assert re.search(r'^version:\s*2\.0\.0\s*$', text, re.MULTILINE)
    assert re.search(r'^date-released:\s*"\d{4}-\d{2}-\d{2}"\s*$', text, re.MULTILINE)


def test_no_large_tracked_artifacts_or_cache() -> None:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO_ROOT, text=True).splitlines()
    bad_cache = [f for f in tracked if f.startswith("results/cache/")]
    bad_data = [f for f in tracked if f.startswith("data/") and f != "data/README.md"]
    assert bad_cache == [], f"Tracked cache files: {bad_cache}"
    assert bad_data == [], f"Tracked raw data files: {bad_data}"

    for f in tracked:
        if f.endswith(".png"):
            size = (REPO_ROOT / f).stat().st_size
            assert 0 < size < 350 * 1024, f"PNG too large ({size} bytes): {f}"


@pytest.mark.parametrize(
    ("mode", "expected_pngs"),
    [
        ("v2", ("v2_inductive_and_shift_comparison.png", "v2_calibration_rejection_priors.png")),
        ("fast", ("fast_speed_vs_accuracy.png",)),
        ("extended", ("extended_model_comparison.png", "extended_calibration_rejection_aut.png")),
        (
            "baseline",
            (
                "accuracy_across_splits.png",
                "dedup_gap_decomposition.png",
                "et18_vs_et500_variance.png",
                "june15_2018_scenarios.png",
                "top3_family_shares.png",
            ),
        ),
    ],
)
def test_make_figures_modes_on_real_tables_to_tmp(
    tmp_path: Path,
    mode: str,
    expected_pngs: tuple[str, ...],
) -> None:
    out_dir = tmp_path / mode
    out_dir.mkdir()
    make_figures.main(
        ["--mode", mode],
        tables_dir=REPO_ROOT / "results" / "tables",
        docs_out_dir=out_dir,
        results_out_dir=out_dir,
    )
    for png in expected_pngs:
        p = out_dir / png
        assert p.exists(), f"Missing generated figure {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert 0 < len(raw) < 350 * 1024
