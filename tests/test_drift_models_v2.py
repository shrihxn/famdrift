"""Unit, regression, CLI, and synthetic E2E tests for FAMDrift v2 and M1-M2C fixes."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import (
    ExtraTreesClassifier as _SkExtraTreesClassifier,
    RandomForestClassifier as _SkRandomForestClassifier,
)
from sklearn.neural_network import MLPClassifier as _SkMLPClassifier
import xgboost as xgb

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _path in (str(REPO_ROOT), str(SRC_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from src import (  # noqa: E402
    benchmark,
    data_prep,
    drift_models_v2,
    eval_utils,
    extended_models,
    fast_models,
    make_figures,
)
from tests.synthetic_fixtures import make_synthetic_kronodroid_frame  # noqa: E402


# ---------------------------------------------------------------------------
# 1. fit_transform_rich_172
# ---------------------------------------------------------------------------

def test_fit_transform_rich_172_leak_freedom_clamping_and_dims() -> None:
    rng = np.random.default_rng(42)
    n_num = 6
    n_perms = 166
    X_tr = np.hstack([
        rng.integers(0, 25, size=(16, n_num)).astype(np.float32),
        rng.integers(0, 2, size=(16, n_perms)).astype(np.float32),
    ])
    # Inject negative numeric, negative perm, and an all-zero perm row
    X_tr[0, 0] = -5.0
    X_tr[0, n_num:] = 0.0
    X_tr[1, n_num] = -2.0

    X_ev_a = np.hstack([
        rng.integers(0, 25, size=(6, n_num)).astype(np.float32),
        rng.integers(0, 2, size=(6, n_perms)).astype(np.float32),
    ])
    X_ev_a[0, 2] = -3.0
    X_ev_a[0, n_num:] = 0.0

    X_ev_b = np.hstack([
        rng.integers(0, 25, size=(5, n_num)).astype(np.float32),
        rng.integers(0, 2, size=(5, n_perms)).astype(np.float32),
    ])
    X_ev_empty = np.empty((0, n_num + n_perms), dtype=np.float32)

    tr_182, [ev_a_182, ev_b_182, ev_e_182], meta_182 = data_prep.fit_transform_rich_172(
        X_tr, [X_ev_a, X_ev_b, X_ev_empty], n_numeric=n_num, include_perm_groups=False,
    )
    assert tr_182.shape == (16, 182) and tr_182.dtype == np.float32
    assert ev_a_182.shape == (6, 182) and ev_a_182.dtype == np.float32
    assert ev_b_182.shape == (5, 182) and ev_b_182.dtype == np.float32
    assert ev_e_182.shape == (0, 182) and ev_e_182.dtype == np.float32
    assert meta_182["n_features_in"] == 172
    assert meta_182["n_features_out"] == 182
    assert len(meta_182["feature_names"]) == 182
    assert np.all(np.isfinite(tr_182))
    assert np.all(np.isfinite(ev_a_182))

    # Zero/negative clamping: negative numeric -> log1p(0)=0; 0-perm rows -> 0 stats + 0 tfidf
    assert tr_182[0, 0] == 0.0
    assert ev_a_182[0, 2] == 0.0
    assert np.all(tr_182[0, 11:182] == 0.0)
    assert np.all(ev_a_182[0, 11:182] == 0.0)

    # Leak-freedom: radically shifting X_ev_b must leave X_tr and X_ev_a bit-identical
    X_ev_b_mod = np.full((25, n_num + n_perms), 1.0, dtype=np.float32)
    X_ev_a_partial_mod = X_ev_a.copy()
    X_ev_a_partial_mod[2, n_num + 5] = 1.0 - X_ev_a_partial_mod[2, n_num + 5]
    tr_2, [ev_a_2, _], _ = data_prep.fit_transform_rich_172(
        X_tr, [X_ev_a_partial_mod, X_ev_b_mod], n_numeric=n_num, include_perm_groups=False,
    )
    assert np.array_equal(tr_182, tr_2)
    for row_idx in (0, 1, 3, 4, 5):
        assert np.array_equal(ev_a_182[row_idx], ev_a_2[row_idx])

    # 190-dim with include_perm_groups=True
    tr_190, [ev_a_190], meta_190 = data_prep.fit_transform_rich_172(
        X_tr, [X_ev_a], n_numeric=n_num, include_perm_groups=True,
    )
    assert tr_190.shape == (16, 190) and ev_a_190.shape == (6, 190)
    assert meta_190["n_features_out"] == 190
    assert len(meta_190["feature_names"]) == 190
    assert np.array_equal(tr_190[:, :182], tr_182)


def test_fit_transform_rich_172_perm_group_counts_and_validation() -> None:
    perm_cols = list(data_prep.CANONICAL_PERM_COLS_166)
    X_tr = np.zeros((3, 172), dtype=np.float32)
    X_tr[0, :6] = [2.0, 1.0, 1.0, 4.0, 3.0, 1.0]
    # Activate one permission per group explicitly on row 1
    chosen = {
        "sms": perm_cols.index("SEND_SMS"),
        "telephony": perm_cols.index("CALL_PHONE"),
        "location": perm_cols.index("ACCESS_FINE_LOCATION"),
        "network_wifi": perm_cols.index("INTERNET"),
        "storage": perm_cols.index("READ_EXTERNAL_STORAGE"),
        "contacts_calendar": perm_cols.index("READ_CONTACTS"),
        "admin_system": perm_cols.index("RECEIVE_BOOT_COMPLETED"),
        "install_pkg": perm_cols.index("INSTALL_PACKAGES"),
    }
    for idx in chosen.values():
        X_tr[1, 6 + idx] = 1.0
    # Add a second SMS permission on row 2
    X_tr[2, 6 + perm_cols.index("SEND_SMS")] = 1.0
    X_tr[2, 6 + perm_cols.index("RECEIVE_MMS")] = 1.0

    tr_190, _, meta = data_prep.fit_transform_rich_172(
        X_tr, [], perm_cols=perm_cols, n_numeric=6, include_perm_groups=True,
    )
    group_names = list(data_prep.PERM_GROUP_PATTERNS.keys())
    assert meta["group_names"] == group_names
    for g_idx, g_name in enumerate(group_names):
        pat = data_prep.PERM_GROUP_PATTERNS[g_name]
        expected_indices = [i for i, name in enumerate(perm_cols) if re.search(pat, name, re.IGNORECASE)]
        assert meta["group_col_indices"][g_name] == expected_indices
        for r_idx in range(3):
            expected_cnt = float((X_tr[r_idx, 6:][expected_indices] > 0).sum())
            assert tr_190[r_idx, 182 + g_idx] == pytest.approx(expected_cnt)
    assert tr_190[2, 182 + group_names.index("sms")] == pytest.approx(2.0)

    # Validation errors
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(np.empty((0, 172), dtype=np.float32), [])
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(np.ones(10, dtype=np.float32), [])
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(X_tr, [], n_numeric=-1)
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(X_tr, [], n_numeric=173)
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(X_tr, [np.ones((2, 170), dtype=np.float32)])
    with pytest.raises(ValueError):
        data_prep.fit_transform_rich_172(X_tr, [], perm_cols=["A", "B"], n_numeric=6)
    with pytest.raises(ValueError, match="perm_cols must be provided"):
        data_prep.fit_transform_rich_172(np.ones((3, 12), dtype=np.float32), [], n_numeric=6, include_perm_groups=True)


# ---------------------------------------------------------------------------
# 2. collapse_exact_xy_summed
# ---------------------------------------------------------------------------

def test_collapse_exact_xy_summed_parity_precision_and_errors() -> None:
    X = np.array([
        [1.0, 2.0],
        [1.0, 2.0],
        [1.0, 2.0],  # label collision on same X
        [3.0, 4.0],
        [3.0, 4.0],
    ], dtype=np.float32)
    y = np.array([0, 0, 1, 2, 2], dtype=np.int64)
    w = np.array([0.25, 0.75, 1.5, 2.0, 3.5], dtype=np.float64)

    X_u, y_u, w_sum = data_prep.collapse_exact_xy_summed(X, y, w)
    assert X_u.dtype == np.float32 and y_u.dtype == np.int64 and w_sum.dtype == np.float64
    assert X_u.shape == (3, 2)
    assert np.isclose(w_sum.sum(), w.sum(), atol=1e-12)
    pair_map = {(r.tobytes(), int(lbl)): float(wt) for r, lbl, wt in zip(X_u, y_u, w_sum)}
    assert pair_map[(X[0].tobytes(), 0)] == pytest.approx(1.0)
    assert pair_map[(X[2].tobytes(), 1)] == pytest.approx(1.5)
    assert pair_map[(X[3].tobytes(), 2)] == pytest.approx(5.5)

    # int64 precision beyond 2**24 (float32 loses the +1 bit)
    big0, big1 = np.int64(2**25), np.int64(2**25 + 1)
    assert np.float32(big0) == np.float32(big1)
    X_big = np.array([[5.0, 6.0], [5.0, 6.0], [5.0, 6.0]], dtype=np.float32)
    y_big = np.array([big0, big1, big0], dtype=np.int64)
    w_big = np.array([1.2, 3.4, 2.8], dtype=np.float64)
    _, y_big_u, w_big_u = data_prep.collapse_exact_xy_summed(X_big, y_big, w_big)
    assert {int(lbl): float(v) for lbl, v in zip(y_big_u, w_big_u)} == {
        int(big0): pytest.approx(4.0),
        int(big1): pytest.approx(3.4),
    }

    # Empty & 0-column matrix safety
    Xe, ye, we = data_prep.collapse_exact_xy_summed(
        np.empty((0, 4), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64),
    )
    assert Xe.shape == (0, 4) and ye.shape == (0,) and we.shape == (0,)

    X0 = np.empty((4, 0), dtype=np.float32)
    y0 = np.array([1, 2, 1, 1], dtype=np.int64)
    w0 = np.array([0.5, 2.0, 1.5, 3.0], dtype=np.float64)
    X0_u, y0_u, w0_u = data_prep.collapse_exact_xy_summed(X0, y0, w0)
    assert X0_u.shape == (2, 0)
    assert {int(lbl): float(v) for lbl, v in zip(y0_u, w0_u)} == {1: pytest.approx(5.0), 2: pytest.approx(2.0)}

    # Shape / NaN validation errors
    with pytest.raises(ValueError):
        data_prep.collapse_exact_xy_summed(np.ones(4, dtype=np.float32), y[:4], w[:4])
    with pytest.raises(ValueError):
        data_prep.collapse_exact_xy_summed(X, y[:, None], w)
    with pytest.raises(ValueError):
        data_prep.collapse_exact_xy_summed(X, y[:3], w)
    with pytest.raises(ValueError):
        data_prep.collapse_exact_xy_summed(X, y, w[:3])
    with pytest.raises(ValueError, match="finite"):
        data_prep.collapse_exact_xy_summed(X, y, np.array([1.0, np.nan, 1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        data_prep.collapse_exact_xy_summed(X, y, np.array([1.0, np.inf, 1.0, 1.0, 1.0]))


# ---------------------------------------------------------------------------
# 3. smooth_probs, fit_ls_temperature_scaling, apply_ls_temperature_scaling
# ---------------------------------------------------------------------------

def test_ls_temperature_scaling_prevents_extreme_collapse_and_validates() -> None:
    # 10-class validation set: 15 confident correct rows + 8 extreme p=0 misclassified outliers.
    n_cls = 10
    p_correct = np.full((15, n_cls), 0.01 / (n_cls - 1), dtype=np.float64)
    p_correct[:, 0] = 0.99
    p_outlier = np.zeros((8, n_cls), dtype=np.float64)
    p_outlier[:, 1] = 1.0  # true class 0 has exact p=0 -> extreme log(1e-12) penalty when eps=0

    p_val = np.vstack([p_correct, p_outlier])
    y_val = np.zeros(len(p_val), dtype=np.int64)

    # Unbounded & unsmoothed T shoots > 5.0 and collapses tau >= 0.3 coverage on confident test predictions.
    t_unbounded = eval_utils.fit_ls_temperature_scaling(p_val, y_val, eps=0.0, bounds=(0.05, 20.0))
    assert t_unbounded > 5.0

    # Bounded LS-TS stays within [0.5, 5.0] and retains non-zero tau >= 0.3 coverage.
    t_ls = eval_utils.fit_ls_temperature_scaling(p_val, y_val, eps=1e-3, bounds=(0.5, 5.0))
    assert 0.5 <= t_ls <= 5.0

    p_test = np.full((20, n_cls), 0.05 / (n_cls - 1), dtype=np.float64)
    p_test[:, 0] = 0.95
    p_cal_unb = eval_utils.apply_ls_temperature_scaling(p_test, t_unbounded, eps=0.0)
    p_cal_ls = eval_utils.apply_ls_temperature_scaling(p_test, t_ls, eps=1e-3)

    assert np.allclose(p_cal_ls.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.isfinite(p_cal_ls))
    assert float((p_cal_unb.max(axis=1) >= 0.3).mean()) == 0.0
    assert float((p_cal_ls.max(axis=1) >= 0.3).mean()) > 0.0

    nll_ls = drift_models_v2.calibration_metrics(p_cal_ls, np.zeros(20, dtype=np.int64))["nll"]
    assert np.isfinite(nll_ls)

    # Empty & validation checks
    assert eval_utils.fit_ls_temperature_scaling(np.empty((0, 4)), []) == 1.0
    assert eval_utils.apply_ls_temperature_scaling(np.empty((0, 4)), 1.5).shape == (0, 4)

    with pytest.raises(ValueError):
        eval_utils.smooth_probs(p_test, eps=-0.1)
    with pytest.raises(ValueError):
        eval_utils.smooth_probs(p_test, eps=1.0)
    with pytest.raises(ValueError):
        eval_utils.smooth_probs(p_test, eps=1e-3, prior=np.zeros(n_cls))
    with pytest.raises(ValueError):
        eval_utils.fit_ls_temperature_scaling(p_val, y_val[:5])
    with pytest.raises(ValueError):
        eval_utils.fit_ls_temperature_scaling(p_val, y_val, bounds=(5.0, 1.0))
    with pytest.raises(ValueError):
        eval_utils.fit_ls_temperature_scaling(p_val, y_val, bounds=(0.0, 5.0))
    with pytest.raises(ValueError, match="temp must be finite"):
        eval_utils.apply_ls_temperature_scaling(p_test, 0.0)
    with pytest.raises(ValueError, match="temp must be finite"):
        eval_utils.apply_ls_temperature_scaling(p_test, np.nan)


# ---------------------------------------------------------------------------
# 4. predictive_entropy
# ---------------------------------------------------------------------------

def test_predictive_entropy_bounds_and_edge_cases() -> None:
    C = 4
    probs = np.array([
        [1.0, 0.0, 0.0, 0.0],              # one-hot -> 0
        [0.25, 0.25, 0.25, 0.25],          # uniform -> log(4)
        [0.0, 0.0, 0.0, 0.0],              # zero-sum -> uniform fallback -> log(4)
        [np.nan, 0.5, 0.5, 0.0],           # NaN row -> uniform fallback -> log(4)
        [np.inf, 0.0, 0.0, 0.0],           # Inf row -> uniform fallback -> log(4)
        [0.7, 0.2, 0.1, 0.0],              # interior
    ], dtype=np.float64)

    ent = eval_utils.predictive_entropy(probs, normalize=False)
    ent_norm = eval_utils.predictive_entropy(probs, normalize=True)

    assert ent.shape == (6,) and ent.dtype == np.float64
    assert np.all(np.isfinite(ent)) and np.all(np.isfinite(ent_norm))
    assert np.all((ent >= 0.0) & (ent <= np.log(C) + 1e-12))
    assert np.all((ent_norm >= 0.0) & (ent_norm <= 1.0 + 1e-12))

    assert ent[0] == pytest.approx(0.0, abs=1e-12)
    assert ent_norm[0] == pytest.approx(0.0, abs=1e-12)
    for idx in (1, 2, 3, 4):
        assert ent[idx] == pytest.approx(np.log(C), abs=1e-12)
        assert ent_norm[idx] == pytest.approx(1.0, abs=1e-12)

    # C=1 edge case
    ent_c1 = eval_utils.predictive_entropy(np.array([[1.0], [2.0]]), normalize=True)
    np.testing.assert_allclose(ent_c1, [0.0, 0.0], atol=1e-12)

    # Empty & invalid inputs
    assert eval_utils.predictive_entropy(np.empty((0, 3))).shape == (0,)
    with pytest.raises(ValueError):
        eval_utils.predictive_entropy(np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        eval_utils.predictive_entropy(np.empty((3, 0)))


# ---------------------------------------------------------------------------
# 5. reg_sld_em (exact synthetic shift recovery + rare-class stability)
# ---------------------------------------------------------------------------

def test_reg_sld_em_recovers_shift_and_protects_rare_classes() -> None:
    # A) Exact recovery of known label shift: p_train=[0.8, 0.15, 0.05] -> p_test=[0.1, 0.2, 0.7]
    rng = np.random.default_rng(123)
    p_train = np.array([0.8, 0.15, 0.05], dtype=np.float64)
    q_true = np.array([0.1, 0.2, 0.7], dtype=np.float64)
    n_train_counts = (p_train * 10000.0).astype(np.float64)

    n_test = 6000
    y_test_hidden = rng.choice(3, size=n_test, p=q_true)
    # Well-separated class-conditional likelihoods P(x | y=c) ~ N(mu_c, I)
    means = np.array([[2.2, 0.0], [0.0, 2.2], [-2.2, -2.2]], dtype=np.float64)
    X_test = means[y_test_hidden] + rng.normal(0.0, 0.75, size=(n_test, 2))
    # Exact Bayesian posterior under p_train
    log_lik = -0.5 * np.sum((X_test[:, None, :] - means[None, :, :]) ** 2, axis=2) / (0.75**2)
    log_post_train = log_lik + np.log(p_train)[None, :]
    log_post_train -= log_post_train.max(axis=1, keepdims=True)
    probs_inductive = np.exp(log_post_train)
    probs_inductive /= probs_inductive.sum(axis=1, keepdims=True)

    # Note: reg_sld_em signature has ZERO access to y_test_hidden
    probs_ad, q_hat = drift_models_v2.reg_sld_em(
        probs_inductive,
        p_train,
        n_train_counts,
        eps_mix=1e-3,
        prior_strength=5.0,
        damp=0.7,
        max_iter=200,
    )
    assert probs_ad.shape == probs_inductive.shape
    assert np.allclose(probs_ad.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(q_hat.sum(), 1.0, atol=1e-12)
    assert np.max(np.abs(q_hat - q_true)) < 0.025

    acc_before = float((probs_inductive.argmax(axis=1) == y_test_hidden).mean())
    acc_after = float((probs_ad.argmax(axis=1) == y_test_hidden).mean())
    assert acc_after >= acc_before

    # B) Rare-class stability: n=20 rare class under large N=5000 shifted batch must not explode
    p_tr_rare = np.array([0.80, 0.198, 0.002], dtype=np.float64)
    n_tr_rare = np.array([8000.0, 1980.0, 20.0], dtype=np.float64)
    # Construct large N=5000 batch where true rare class is absent, but 8% of rows carry moderate
    # noisy leakage (p=0.18) on the rare class that unregularized EM would amplify.
    p_batch = np.tile([0.20, 0.799, 0.001], (5000, 1))
    p_batch[:400] = np.array([0.42, 0.40, 0.18], dtype=np.float64)

    _, q_unreg = drift_models_v2.reg_sld_em(
        p_batch, p_tr_rare, n_tr_rare, eps_mix=1e-2, prior_strength=0.0, damp=0.8, max_iter=150,
    )
    _, q_reg = drift_models_v2.reg_sld_em(
        p_batch, p_tr_rare, n_tr_rare, eps_mix=1e-2, prior_strength=50.0, damp=0.7, max_iter=150,
    )
    assert q_unreg[2] > 0.03  # unregularized EM inflates the n=20 class
    assert q_reg[2] < 0.015   # count-aware prior anchors n=20 class
    assert q_reg[1] > p_tr_rare[1]  # common shifted class still adapts upward

    # Edge cases & validation
    p_e, q_e = drift_models_v2.reg_sld_em(np.empty((0, 3)), p_train, n_train_counts)
    assert p_e.shape == (0, 3) and np.allclose(q_e, p_train)
    with pytest.raises(ValueError):
        drift_models_v2.reg_sld_em(probs_inductive, p_train[:2], n_train_counts)
    with pytest.raises(ValueError):
        drift_models_v2.reg_sld_em(probs_inductive, p_train, n_train_counts, eps_mix=1.0)
    with pytest.raises(ValueError):
        drift_models_v2.reg_sld_em(probs_inductive, p_train, n_train_counts, prior_strength=-1.0)
    with pytest.raises(ValueError):
        drift_models_v2.reg_sld_em(probs_inductive, p_train, n_train_counts, damp=0.0)


# ---------------------------------------------------------------------------
# 6. rlls_bbse (invertible recovery + singular matrix safety)
# ---------------------------------------------------------------------------

def test_rlls_bbse_invertible_recovery_and_singular_safety() -> None:
    p_train = np.array([0.70, 0.20, 0.10], dtype=np.float64)
    n_train_counts = np.array([7000.0, 2000.0, 1000.0], dtype=np.float64)
    q_true = np.array([0.15, 0.30, 0.55], dtype=np.float64)

    # Invertible joint matrix C_val[:, j] = P(y_hat | y=j) * p_train[j]
    cond = np.array([
        [0.85, 0.10, 0.05],
        [0.10, 0.80, 0.10],
        [0.05, 0.10, 0.85],
    ], dtype=np.float64)
    C_val = cond * p_train[None, :]
    w_true = q_true / p_train
    mu_test = C_val @ w_true

    n_test = 2000
    counts_pred = np.rint(mu_test * n_test).astype(int)
    counts_pred[2] += n_test - int(counts_pred.sum())
    y_hats = np.concatenate([np.full(c, k, dtype=np.int64) for k, c in enumerate(counts_pred)])
    probs_batch = np.full((n_test, 3), 0.05, dtype=np.float64)
    probs_batch[np.arange(n_test), y_hats] = 0.90

    probs_ad, q_hat = drift_models_v2.rlls_bbse(
        probs_batch, C_val, p_train, n_train_counts, reg_lambda=1e-6,
    )
    assert probs_ad.shape == (n_test, 3)
    assert np.allclose(probs_ad.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(q_hat.sum(), 1.0, atol=1e-12)
    assert np.max(np.abs(q_hat - q_true)) < 0.01

    # Singular / rank-deficient C_val (identical columns & zero row)
    C_sing = np.array([
        [0.40, 0.10, 0.05],
        [0.30, 0.10, 0.05],
        [0.00, 0.00, 0.00],
    ], dtype=np.float64)
    probs_sing, q_sing = drift_models_v2.rlls_bbse(
        probs_batch, C_sing, p_train, n_train_counts, reg_lambda=1e-2,
    )
    assert np.all(np.isfinite(probs_sing)) and np.all(np.isfinite(q_sing))
    assert np.all(q_sing >= 0.0) and np.allclose(q_sing.sum(), 1.0, atol=1e-12)
    assert np.allclose(probs_sing.sum(axis=1), 1.0, atol=1e-12)

    # Empty & validation
    p_e, q_e = drift_models_v2.rlls_bbse(np.empty((0, 3)), C_val, p_train, n_train_counts)
    assert p_e.shape == (0, 3) and np.allclose(q_e, p_train)
    with pytest.raises(ValueError):
        drift_models_v2.rlls_bbse(probs_batch, np.eye(2), p_train, n_train_counts)


# ---------------------------------------------------------------------------
# 7. extended_models, fast_models, and benchmark regressions
# ---------------------------------------------------------------------------

def test_extended_models_fast_rfecv_u_skip_warning_and_dynamic_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df_syn, base_cols, fams = make_synthetic_kronodroid_frame(seed=7, n_rows=260, n_families=5, n_perms=10)

    class _FastET(_SkExtraTreesClassifier):
        def __init__(self, n_estimators=5, **kwargs):
            super().__init__(n_estimators=min(int(n_estimators), 5), **kwargs)

    class _FastRF(_SkRandomForestClassifier):
        def __init__(self, n_estimators=5, **kwargs):
            super().__init__(n_estimators=min(int(n_estimators), 5), **kwargs)

    monkeypatch.setattr(extended_models, "ExtraTreesClassifier", _FastET)
    monkeypatch.setattr(extended_models, "RandomForestClassifier", _FastRF)
    monkeypatch.setattr(
        extended_models,
        "tune_temporal_hyperparams",
        lambda *args, **kwargs: {
            "RF500_tuned": {"n_estimators": 5, "max_depth": 8, "min_samples_leaf": 1, "max_features": "sqrt"},
            "LightGBM_tuned": {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 2},
            "XGBoost_tuned": {"n_estimators": 5, "learning_rate": 0.1, "max_depth": 3, "min_child_weight": 1},
            "LightGBM_weighted_tuned": {"n_estimators": 5, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 2},
            "XGBoost_weighted_tuned": {"n_estimators": 5, "learning_rate": 0.1, "max_depth": 3, "min_child_weight": 1},
        },
    )
    orig_boot = extended_models.build_date_cluster_boot_weights
    orig_shared = extended_models.build_shared_date_cluster_mult
    monkeypatch.setattr(extended_models, "build_date_cluster_boot_weights", lambda d, s, n_boot=20: orig_boot(d, s, n_boot=20))
    monkeypatch.setattr(extended_models, "build_shared_date_cluster_mult", lambda d, s, n_boot=20: orig_shared(d, s, n_boot=20))

    sel_methods: list[str] = []

    def _spy_selector(X_tr, y_tr, *, seed, method="mdi_et100", use_cache=True, n_jobs=-1):
        sel_methods.append(method)
        mask = np.zeros(X_tr.shape[1], dtype=bool)
        mask[: min(4, X_tr.shape[1])] = True
        return mask

    monkeypatch.setattr(extended_models, "_select_features_fast_lazy", _spy_selector)

    with pytest.warns(RuntimeWarning, match=r"Skipping time-ordered RFECV ablations"):
        metrics_df, _ = extended_models.run_extended_benchmark_on_frame(
            df_syn,
            base_cols,
            fams,
            use_cache=False,
            deterministic=True,
            seeds=[42],
            n_jobs=1,
            write_outputs=False,
            tables_dir=tmp_path / "tables",
            cache_dir=tmp_path / "cache",
            fast=True,
        )

    assert len(sel_methods) >= 3
    assert all(m == "rfecv_u" for m in sel_methods)
    emitted_models = set(metrics_df["model"])
    assert "ET500_rfecv" in emitted_models
    assert "LightGBM_invdup_veclbl_p10" in emitted_models
    assert "ET500_mdi_et100" not in emitted_models
    assert not any(m.startswith("ET500_to_rfecv_") for m in emitted_models)

    rand_windows = set(metrics_df.loc[metrics_df["regime"] == "random_70_30", "window"])
    assert rand_windows == {f"all_{len(fams)}_families"}


def test_extended_models_empty_fold_guards_and_dedup_cv_and_parity() -> None:
    rng = np.random.default_rng(19)
    X_small = rng.normal(size=(30, 6)).astype(np.float32)
    y_small = np.tile(np.arange(3, dtype=np.int64), 10)
    empty_splits = [(np.arange(0), np.arange(0)), (np.arange(10), np.arange(0))]

    with pytest.raises(ValueError, match="No non-empty expanding CV folds"):
        extended_models._tune_model_on_expanding_cv(
            "rf", [{"n_estimators": 5}], X_small, y_small, empty_splits, n_classes=3, seed=42, n_jobs=1,
        )

    # All rows in 2016 -> expanding CV splits (<=2012->2013, etc.) are all empty
    years_small = np.full(30, 2016, dtype=np.int64)
    with pytest.warns(RuntimeWarning, match="falling back"):
        tuned_small = extended_models.tune_temporal_hyperparams(
            X_small, y_small, years_small, n_classes=3, seed=42, n_jobs=1, fast=True,
        )
    assert "LightGBM_weighted_tuned" in tuned_small
    assert "XGBoost_weighted_tuned" in tuned_small

    X_big = np.zeros((1000, 4), dtype=np.float32)
    y_big = np.tile(np.arange(4, dtype=np.int64), 250)
    years_big = np.full(1000, 2016, dtype=np.int64)
    with pytest.raises(ValueError, match=">=1000-row dataset"):
        extended_models.tune_temporal_hyperparams(X_big, y_big, years_big, n_classes=4, seed=42, n_jobs=1, fast=True)

    # Vector-grouped OOF calibration (dedup_cv=True): identical feature vectors must never cross fold boundaries
    protos = rng.normal(size=(12, 4)).astype(np.float32)
    X_dup = np.repeat(protos, 3, axis=0)
    y_dup = np.repeat(np.tile(np.arange(3, dtype=np.int64), 4), 3)
    X_unseen_te = rng.normal(size=(4, 4)).astype(np.float32) + 100.0
    observed_overlaps: list[int] = []

    from sklearn.base import BaseEstimator, ClassifierMixin

    class _LeakCheckEst(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            self._tr_keys = set(data_prep.row_bytes_keys(X))
            return self

        def predict_proba(self, X):
            val_keys = set(data_prep.row_bytes_keys(X))
            observed_overlaps.append(len(self._tr_keys & val_keys))
            return np.full((len(X), len(self.classes_)), 1.0 / len(self.classes_), dtype=np.float64)

    cal_out = extended_models._calibrate_oof_sigmoid_cv3(
        _LeakCheckEst(), X_dup, y_dup, {"te": X_unseen_te}, n_classes=3, seed=42, dedup_cv=True,
    )
    assert len(observed_overlaps) == 6 and all(ov == 0 for ov in observed_overlaps)
    assert cal_out["te"].shape == (4, 3)

    observed_overlaps.clear()
    extended_models._calibrate_oof_sigmoid_cv3(
        _LeakCheckEst(), X_dup, y_dup, {"te": X_unseen_te}, n_classes=3, seed=42, dedup_cv=False,
    )
    assert any(ov > 0 for ov in observed_overlaps[:3])

    # pad_proba_to_full_classes float32 atol=1e-12 parity (normalize=False wrapper)
    p_f32 = np.array([[0.33333334, 0.33333334, 0.33333334], [0.7, 0.2, 0.1]], dtype=np.float32)
    padded = extended_models.pad_proba_to_full_classes(p_f32, [0, 2, 4], n_classes=5)
    np.testing.assert_allclose(padded[:, [0, 2, 4]], p_f32, atol=1e-12)
    np.testing.assert_allclose(padded[:, [1, 3]], 0.0, atol=1e-12)


def test_fast_models_single_collapse_and_atomic_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_tr = np.array([[1.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]] * 6 + [[3.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    y_tr = np.array([0] * 6 + [1] * 4, dtype=np.int64)
    X_te = X_tr[:3].copy()

    collapse_calls = 0
    orig_collapse = fast_models.collapse_exact_xy

    def _counting_collapse(*args, **kwargs):
        nonlocal collapse_calls
        collapse_calls += 1
        return orig_collapse(*args, **kwargs)

    monkeypatch.setattr(fast_models, "collapse_exact_xy", _counting_collapse)
    fast_models._fit_predict_fast_suite_for_seed(
        X_tr, y_tr, X_te, n_classes=2, seed=42, selector="none", include_gbdt=False, use_cache=False, n_jobs=1,
    )
    assert collapse_calls == 1

    # Atomic save: normal write creates file without leftover .tmp; failed write preserves existing target & cleans .tmp
    npz_path = tmp_path / "cache" / "sample.npz"
    eval_utils.atomic_save_npz(npz_path, arr=np.array([1, 2, 3]))
    assert npz_path.exists()
    assert list(npz_path.parent.glob("*.tmp")) == []

    json_path = tmp_path / "cache" / "meta.json"
    eval_utils.atomic_save_json(json_path, {"ok": True})
    assert json_path.exists()

    def _fail_dump(*args, **kwargs):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(eval_utils.json, "dump", _fail_dump)
    with pytest.raises(RuntimeError, match="simulated crash"):
        eval_utils.atomic_save_json(json_path, {"ok": False})
    assert json_path.read_text(encoding="utf-8") == '{\n  "ok": true\n}'
    assert list(json_path.parent.glob("*.tmp")) == []


def test_benchmark_v2_cli_parsing_and_dataset_guard() -> None:
    args_comma = benchmark.parse_args(["--mode", "v2", "--seeds", "42,43", "--dataset", "synthetic", "--no-transductive", "--n-jobs", "1"])
    assert args_comma.mode == "v2"
    assert benchmark._parse_seed_tokens(args_comma.seeds) == [42, 43]
    assert args_comma.dataset == "synthetic"
    assert args_comma.no_transductive is True
    assert args_comma.n_jobs == 1

    args_space = benchmark.parse_args(["--mode", "extended", "--seeds", "42", "43", "--fast"])
    assert args_space.mode == "extended"
    assert benchmark._parse_seed_tokens(args_space.seeds) == [42, 43]
    assert args_space.fast is True

    args_fast_syn = benchmark.parse_args(["--mode", "fast", "--dataset", "synthetic"])
    assert args_fast_syn.mode == "fast" and args_fast_syn.dataset == "synthetic"

    for bad_mode in ("baseline", "extended", "all"):
        with pytest.raises(SystemExit) as exc:
            benchmark.parse_args(["--mode", bad_mode, "--dataset", "synthetic"])
        assert exc.value.code == 2


# ---------------------------------------------------------------------------
# 8. Synthetic E2E smoke test: drift_models_v2 + make_figures --mode v2
# ---------------------------------------------------------------------------

def _patch_lightweight_v2_estimators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cap estimator tree counts/iters & bootstrap draws so full synthetic E2E runs in a few seconds."""
    monkeypatch.setattr(
        drift_models_v2,
        "ExtraTreesClassifier",
        lambda **kwargs: _SkExtraTreesClassifier(**{**kwargs, "n_estimators": min(int(kwargs.get("n_estimators", 5)), 5)}),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "RandomForestClassifier",
        lambda **kwargs: _SkRandomForestClassifier(**{**kwargs, "n_estimators": min(int(kwargs.get("n_estimators", 5)), 5)}),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "MLPClassifier",
        lambda **kwargs: _SkMLPClassifier(**{**kwargs, "hidden_layer_sizes": (16,), "max_iter": min(int(kwargs.get("max_iter", 15)), 15)}),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "_make_lgb_clf",
        lambda cfg, seed, n_jobs: lgb.LGBMClassifier(
            n_estimators=5, learning_rate=0.1, num_leaves=7, min_child_samples=2, max_bin=63,
            random_state=int(seed), n_jobs=1, verbose=-1,
        ),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "_make_xgb_clf",
        lambda cfg, seed, n_jobs: xgb.XGBClassifier(
            n_estimators=5, learning_rate=0.1, max_depth=3, min_child_weight=1, max_bin=64,
            tree_method="hist", eval_metric="mlogloss", random_state=int(seed), n_jobs=1,
        ),
    )
    orig_boot = drift_models_v2.build_date_cluster_boot_weights
    orig_shared = drift_models_v2.build_shared_date_cluster_mult
    monkeypatch.setattr(drift_models_v2, "build_date_cluster_boot_weights", lambda d, s, n_boot=25: orig_boot(d, s, n_boot=25))
    monkeypatch.setattr(drift_models_v2, "build_shared_date_cluster_mult", lambda d, s, n_boot=25: orig_shared(d, s, n_boot=25))


def test_synthetic_e2e_v2_benchmark_and_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_lightweight_v2_estimators(monkeypatch)
    df_syn, feat_cols, kept_fams = make_synthetic_kronodroid_frame(
        seed=42, n_rows=360, n_families=6, n_perms=20,
    )
    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figures"
    cache_dir = tmp_path / "cache"

    res = drift_models_v2.run_v2_benchmark_on_frame(
        df_syn,
        feat_cols,
        kept_fams,
        seeds=[42],
        include_transductive=True,
        use_cache=True,
        n_jobs=1,
        write_outputs=True,
        tables_dir=tables_dir,
        cache_dir=cache_dir,
        include_timing=True,
        dataset_label="synthetic",
    )

    expected_files = {
        "metrics": ("v2_metrics_summary.csv", drift_models_v2.METRICS_SUMMARY_COLS),
        "calibration_rejection_aut": ("v2_calibration_rejection_aut.csv", drift_models_v2.CAL_REJ_AUT_COLS),
        "label_shift_priors": ("v2_label_shift_priors.csv", drift_models_v2.LABEL_SHIFT_PRIORS_COLS),
        "comparison": ("v2_vs_baseline_comparison.csv", drift_models_v2.COMPARISON_COLS),
        "timing": ("v2_timing_log.csv", drift_models_v2.TIMING_COLS),
    }
    for key, (fname, cols) in expected_files.items():
        fpath = tables_dir / fname
        assert fpath.exists(), f"Missing output CSV: {fpath}"
        df_disk = pd.read_csv(fpath)
        assert list(df_disk.columns) == list(cols)
        assert list(res[key].columns) == list(cols)

    metrics_df = res["metrics"]
    cal_df = res["calibration_rejection_aut"]
    priors_df = res["label_shift_priors"]
    timing_df = res["timing"]

    assert set(metrics_df["track"]) == {drift_models_v2.TRACK_INDUCTIVE, drift_models_v2.TRACK_SHIFT}
    assert set(metrics_df["adaptation_mode"]) == {
        drift_models_v2.ADAPT_NONE,
        drift_models_v2.ADAPT_POOLED,
        drift_models_v2.ADAPT_PERWIN,
    }
    assert set(metrics_df["regime"]) == {
        "temporal_le2016",
        "random_70_30",
        "dedup_random_70_30",
        "dedup_temporal_le2016",
        "non_generic_63",
    }
    assert set(cal_df["record_type"]) == {"calibration", "rejection", "topk", "aut"}
    assert set(cal_df.loc[cal_df["record_type"] == "rejection", "score_kind"]) == {"max_prob", "neg_entropy"}
    assert not priors_df.empty and set(priors_df["track"]) == {drift_models_v2.TRACK_SHIFT}
    assert not timing_df.empty

    # Figures via make_figures --mode v2
    make_figures.apply_style()
    ok = make_figures.run_v2_figures(tables_dir=tables_dir, out_dir=figs_dir, require=True)
    assert ok is True
    for png_name in ("v2_inductive_and_shift_comparison.png", "v2_calibration_rejection_priors.png"):
        png_path = figs_dir / png_name
        assert png_path.exists()
        raw = png_path.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
        assert 0 < len(raw) < 300 * 1024

    # Verify graceful Track 2 absence (--no-transductive) in make_figures
    figs_no_t2 = tmp_path / "figures_no_t2"
    tables_no_t2 = tmp_path / "tables_no_t2"
    tables_no_t2.mkdir(parents=True)
    metrics_df[metrics_df["track"] == drift_models_v2.TRACK_INDUCTIVE].to_csv(
        tables_no_t2 / "v2_metrics_summary.csv", index=False,
    )
    cal_df[cal_df["track"] == drift_models_v2.TRACK_INDUCTIVE].to_csv(
        tables_no_t2 / "v2_calibration_rejection_aut.csv", index=False,
    )
    pd.DataFrame(columns=list(drift_models_v2.LABEL_SHIFT_PRIORS_COLS)).to_csv(
        tables_no_t2 / "v2_label_shift_priors.csv", index=False,
    )
    assert make_figures.run_v2_figures(tables_dir=tables_no_t2, out_dir=figs_no_t2, require=True) is True
    for png_name in ("v2_inductive_and_shift_comparison.png", "v2_calibration_rejection_priors.png"):
        png_path = figs_no_t2 / png_name
        assert png_path.exists() and 0 < png_path.stat().st_size < 300 * 1024


def test_et_rich_regsld_ignores_mismatched_expcv_temp(monkeypatch: pytest.MonkeyPatch) -> None:
    """ET500_rich182_RegSLD_pooled must pass raw ET500_rich182 probs, not flattened expcv_temps."""
    df_syn, base_cols, fams = make_synthetic_kronodroid_frame(seed=19, n_rows=200, n_families=5, n_perms=10)
    f2i = {f: i for i, f in enumerate(fams)}
    tr_df = df_syn[df_syn["_h_year"] <= 2016]
    te_df = df_syn[df_syn["_h_year"] > 2016]
    X_tr = tr_df[base_cols].to_numpy(dtype=np.float32)
    y_tr = np.array([f2i[f] for f in tr_df["MalFamily"]], dtype=np.int64)
    yr_tr = tr_df["_h_year"].to_numpy(dtype=np.int64)
    X_te = te_df[base_cols].to_numpy(dtype=np.float32)
    perm_cols = base_cols[6:]
    n_cls = len(fams)

    def _tiny_et(**kwargs):
        kw = dict(kwargs)
        kw["n_estimators"] = min(int(kw.get("n_estimators", 5)), 5)
        return _SkExtraTreesClassifier(**kw)

    def _tiny_rf(**kwargs):
        kw = dict(kwargs)
        kw["n_estimators"] = min(int(kw.get("n_estimators", 5)), 5)
        return _SkRandomForestClassifier(**kw)

    seen_sld_inputs: list[np.ndarray] = []
    orig_reg_sld = drift_models_v2.reg_sld_em

    def _spy_reg_sld(probs, *args, **kwargs):
        seen_sld_inputs.append(np.asarray(probs, dtype=np.float64).copy())
        return orig_reg_sld(probs, *args, **kwargs)

    monkeypatch.setattr(drift_models_v2, "ExtraTreesClassifier", _tiny_et)
    monkeypatch.setattr(drift_models_v2, "RandomForestClassifier", _tiny_rf)
    monkeypatch.setattr(drift_models_v2, "reg_sld_em", _spy_reg_sld)
    monkeypatch.setattr(
        drift_models_v2,
        "_make_lgb_clf",
        lambda cfg, seed, n_jobs: _tiny_et(n_estimators=4, random_state=seed),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "_make_xgb_clf",
        lambda cfg, seed, n_jobs: _tiny_et(n_estimators=4, random_state=seed),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "_fit_predict_mlp_u",
        lambda X_u, y_u, X_ev_u_list, ev_inv_list, n_c, seed, fallback_prior: (
            [np.full((len(inv), n_c), 1.0 / n_c, dtype=np.float64) for inv in ev_inv_list],
            0.0,
            0.0,
        ),
    )
    monkeypatch.setattr(
        drift_models_v2,
        "_fit_predict_knn_cos_u",
        lambda P_tr_u, y_tr_u, P_ev_u_list, ev_inv_list, n_c, n_jobs, fallback_prior: (
            [np.full((len(inv), n_c), 1.0 / n_c, dtype=np.float64) for inv in ev_inv_list],
            0.0,
            0.0,
        ),
    )

    def _base_artifacts(et_temp: float) -> dict:
        return {
            "lgb_cfg": {"n_estimators": 4, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 2},
            "xgb_cfg": {"n_estimators": 4, "learning_rate": 0.1, "max_depth": 3, "min_child_weight": 1},
            "member_temps": [1.0] * len(drift_models_v2.ENSEMBLE_MEMBERS),
            "stack_weights": [1.0 / len(drift_models_v2.ENSEMBLE_MEMBERS)] * len(drift_models_v2.ENSEMBLE_MEMBERS),
            "stack_expcv_temp": 1.0,
            "best_half_life": 1.0,
            "rec_member_temps": [1.0] * len(drift_models_v2.ENSEMBLE_MEMBERS),
            "rec_stack_weights": [1.0 / len(drift_models_v2.ENSEMBLE_MEMBERS)] * len(drift_models_v2.ENSEMBLE_MEMBERS),
            "sld_cfg": {"eps_mix": 1e-3, "prior_strength": 20.0, "damp": 0.5},
            "rlls_cfg": {"reg_lambda": 0.01},
            "expcv_temps": {"ET500_rich182": et_temp},
            "c_val": np.eye(n_cls, dtype=np.float64) / float(n_cls),
        }

    res_t1 = drift_models_v2._fit_predict_v2_suite_for_seed(
        X_tr, y_tr, yr_tr, X_te, perm_cols, n_cls, 42, 1, _base_artifacts(1.0),
        include_groups=False, include_recency=False, include_cal_extras=False, include_transductive=True,
    )
    et_sld_input_t1 = seen_sld_inputs[1]
    seen_sld_inputs.clear()
    res_t50 = drift_models_v2._fit_predict_v2_suite_for_seed(
        X_tr, y_tr, yr_tr, X_te, perm_cols, n_cls, 42, 1, _base_artifacts(50.0),
        include_groups=False, include_recency=False, include_cal_extras=False, include_transductive=True,
    )
    et_sld_input_t50 = seen_sld_inputs[1]
    assert np.std(res_t1["probs"]["ET500_rich182"]) > 0.01
    assert np.allclose(et_sld_input_t1, res_t1["probs"]["ET500_rich182"], atol=1e-12)
    assert np.allclose(et_sld_input_t50, res_t50["probs"]["ET500_rich182"], atol=1e-12)
    assert np.allclose(
        res_t1["probs"]["ET500_rich182_RegSLD_pooled"],
        res_t50["probs"]["ET500_rich182_RegSLD_pooled"],
        atol=1e-12,
    )
    assert np.allclose(
        res_t1["q_hats"]["ET500_rich182_RegSLD_pooled"]["POOLED_2017_2020"],
        res_t50["q_hats"]["ET500_rich182_RegSLD_pooled"]["POOLED_2017_2020"],
        atol=1e-12,
    )


def test_reg_sld_em_temp_flattening_amplifies_rare_class() -> None:
    """Flattening probabilities (T > 1) amplifies tiny rare-class p/p_train ratios under weak prior_strength."""
    from eval_utils import apply_ls_temperature_scaling

    p_train = np.array([0.85, 0.149, 0.001], dtype=np.float64)
    n_train = np.array([8500.0, 1490.0, 10.0], dtype=np.float64)
    # Typical ET forest output: rare class carries small residual mass (0.015), common class dominates
    probs_raw = np.tile([0.48, 0.505, 0.015], (1000, 1))
    probs_flat = apply_ls_temperature_scaling(probs_raw, temp=1.8, eps=1e-3, prior=p_train)

    assert probs_flat[:, 2].mean() > probs_raw[:, 2].mean()
    _, q_raw = drift_models_v2.reg_sld_em(
        probs_raw, p_train, n_train, eps_mix=1e-3, prior_strength=20.0, damp=0.5,
    )
    _, q_flat = drift_models_v2.reg_sld_em(
        probs_flat, p_train, n_train, eps_mix=1e-3, prior_strength=20.0, damp=0.5,
    )
    assert q_flat[2] > q_raw[2]


def test_compute_selective_metrics_max_prob_vs_neg_entropy() -> None:
    probs = np.array([
        [0.95, 0.025, 0.025],
        [0.80, 0.10, 0.10],
        [0.50, 0.45, 0.05],
        [0.40, 0.30, 0.30],
    ], dtype=np.float64)
    y_true = np.array([0, 0, 1, 2], dtype=np.int64)
    res_mp = drift_models_v2.compute_selective_metrics(
        probs, y_true, score_kind="max_prob", taus=(0.0, 0.5, 0.9), coverages=(1.0, 0.5),
    )
    res_ne = drift_models_v2.compute_selective_metrics(
        probs, y_true, score_kind="neg_entropy", taus=(0.0, 0.5), coverages=(1.0, 0.5),
    )
    # Exact discrete trapezoid for [1, 1, 0, 0] over cov=[0, 0.25, 0.5, 0.75, 1.0]:
    # risk=[0, 0, 0, 1/3, 1/2] -> area = 0.25 * (0 + 0 + 1/6 + 5/12) = 7/48
    assert np.isclose(res_mp["aurc"], 7.0 / 48.0)
    assert np.isclose(res_ne["aurc"], 7.0 / 48.0)
    assert np.isclose(res_mp["e_aurc"], res_mp["aurc"] - (0.5 + 0.5 * np.log(0.5)))
    # At tau=0.9 only row 0 (correct) is retained -> 100% accuracy, 0.25 coverage
    row_09 = next(r for r in res_mp["tau_rows"] if np.isclose(r["tau"], 0.9))
    assert row_09["n_retained"] == 1
    assert np.isclose(row_09["coverage"], 0.25)
    assert np.isclose(row_09["retained_acc"], 100.0)
    # Coverage target 0.5 retains top 2 rows (both correct)
    cov_05 = next(r for r in res_mp["coverage_rows"] if np.isclose(r["target_coverage"], 0.5))
    assert cov_05["n_retained"] == 2
    assert np.isclose(cov_05["retained_acc"], 100.0)
    with pytest.raises(ValueError):
        drift_models_v2.compute_selective_metrics(probs, y_true, score_kind="unknown")


def test_compute_aut_equal_span_vs_sample_weighted() -> None:
    vals = [10.0, 40.0, 30.0]
    counts = [100, 800, 100]
    # Trapezoid over x=[0,1,2] / 2 = (0.5*10 + 40 + 0.5*30) / 2 = 30.0
    assert np.isclose(drift_models_v2.compute_aut(vals, counts, weighting="equal_span"), 30.0)
    # Sample-weighted = 0.1*10 + 0.8*40 + 0.1*30 = 36.0
    assert np.isclose(drift_models_v2.compute_aut(vals, counts, weighting="sample_weighted"), 36.0)
    assert np.isclose(drift_models_v2.compute_aut([42.5], weighting="equal_span"), 42.5)
    with pytest.raises(ValueError):
        drift_models_v2.compute_aut(vals, weighting="sample_weighted")
    with pytest.raises(ValueError):
        drift_models_v2.compute_aut(vals, weighting="bad_mode")
