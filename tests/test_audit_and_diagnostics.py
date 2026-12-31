"""Unit tests covering audit_dataset, cv_and_batch_diagnostics, label_consistency_probe, and data_prep edge cases."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import audit_dataset  # noqa: E402
import cv_and_batch_diagnostics  # noqa: E402
import data_prep  # noqa: E402
import label_consistency_probe  # noqa: E402


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("15/3/2018", "D/M/YYYY (first>12)"),
        ("6/15/2018", "M/D/YYYY (second>12)"),
        ("5/6/2017", "X/Y/YYYY (both<=12)"),
        ("2018-06-15 12:00:00", "ISO YYYY-MM-DD..."),
        ("1980-00-00", "ISO YYYY-MM-DD..."),
        ("not-a-date", "OTHER:not-a-date"),
    ],
)
def test_audit_classify_date_shape(raw: str, expected: str) -> None:
    assert audit_dataset.classify_date_shape(raw) == expected


def test_cv_diagnostics_eval_split_counts_and_metrics() -> None:
    # 3 classes; sms_idx = 2. True: [0, 0, 1, 2, 2], Pred: [0, 1, 1, 2, 0]
    yt = np.array([0, 0, 1, 2, 2], dtype=np.int64)
    yp = np.array([0, 1, 1, 2, 0], dtype=np.int64)
    present = np.array([0, 1, 2], dtype=np.int64)
    res = cv_and_batch_diagnostics.eval_split(yt, yp, sms_idx=2, present=present, n_classes=3)
    assert np.isclose(res["acc"], 60.0)
    # Non-SMSreg indices [0, 1, 2]: pred matches at 0 and 2 -> 2/3
    assert np.isclose(res["acc_excl_smsreg"], 200.0 / 3.0)
    assert res["sms_correct"] == 1
    assert res["sms_total"] == 2
    assert res["sms_pred_total"] == 1
    assert 0.0 <= res["mf1"] <= 100.0


def test_label_consistency_ceiling_unique_and_colliding() -> None:
    X_unique = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    y_unique = np.array([0, 1, 2], dtype=np.int64)
    c, n, u, pct = label_consistency_probe.consistency_ceiling(X_unique, y_unique)
    assert (c, n, u) == (3, 3, 3)
    assert np.isclose(pct, 100.0)

    # First vector collides 2x class 0 vs 1x class 1 -> majority ceiling 2/4 + 1/4 = 75%
    X_coll = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    y_coll = np.array([0, 0, 1, 2], dtype=np.int64)
    c2, n2, u2, pct2 = label_consistency_probe.consistency_ceiling(X_coll, y_coll)
    assert (c2, n2, u2) == (3, 4, 2)
    assert np.isclose(pct2, 75.0)


def test_data_prep_cutoff_filter_boundary() -> None:
    rows = (
        [{"_h_year": 2016, "MalFamily": "Keep20"} for _ in range(20)]
        + [{"_h_year": 2016, "MalFamily": "Drop19"} for _ in range(19)]
        + [{"_h_year": 2017, "MalFamily": "Drop19"} for _ in range(5)]
    )
    df = pd.DataFrame(rows)
    out, kept = data_prep.apply_cutoff_filter(df, cutoff_year=2016)
    assert kept == ["Keep20"]
    assert len(out) == 20


def test_data_prep_parse_clean_dates_feb29_toggle() -> None:
    df = pd.DataFrame(
        {
            "HighestModDate": ["2/29/2008", "6/15/2018", "1980-00-00", "5/10/2025", "3/1/2016"],
            "MalFamily": ["A", "B", "C", "D", "E"],
        }
    )
    dropped = data_prep.parse_clean_dates(df.copy(), drop_feb29=True)
    kept = data_prep.parse_clean_dates(df.copy(), drop_feb29=False)
    assert list(dropped["MalFamily"]) == ["B", "E"]
    assert list(kept["MalFamily"]) == ["A", "B", "E"]


def test_data_prep_recency_weights_monotonic_and_floored() -> None:
    years = np.array([2016, 2015, 2014, 2008], dtype=np.int64)
    w = data_prep.compute_temporal_recency_weights(years, cutoff_year=2016, half_life=2.0, min_weight=0.2)
    assert np.isclose(w.mean(), 1.0)
    # Ratios before normalization: 2016=1.0, 2014=0.5, 2008=floored at 0.2
    assert np.isclose(w[2] / w[0], 0.5)
    assert np.isclose(w[3] / w[0], 0.2)
    assert w[0] > w[1] > w[2] > w[3]
    with pytest.raises(ValueError):
        data_prep.compute_temporal_recency_weights(years, half_life=0.0)
    with pytest.raises(ValueError):
        data_prep.compute_temporal_recency_weights(years, min_weight=-0.1)
