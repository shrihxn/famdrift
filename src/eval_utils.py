"""Shared evaluation metrics, date-clustered bootstrap, decomposition, and split utilities."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import warnings

import numpy as np
from scipy.optimize import minimize_scalar
import scipy.sparse as sp
from scipy.special import logsumexp

try:
    from data_prep import row_bytes_keys
except ImportError:  # pragma: no cover
    from src.data_prep import row_bytes_keys

N_BOOT: int = 1000
BOOT_SEED: int = 20261212

# Unified bootstrap offsets for extended_* outputs (kept separate from baseline +777/+888/+999/+6150/+5777).
CANONICAL_BOOT_OFFSETS: dict[str, int | dict[str, int]] = {
    "temporal_le2016": 10000,
    "random_70_30": 10100,
    "dedup_temporal_le2016": 10200,
    "dedup_random_70_30": 10300,
    "non_generic_63": 10400,
    "2017": 10001,
    "2018": 10002,
    "2019-2020": 10003,
    "2018_excl_6_15_2018": 10004,
    "POOLED_2017_2020": 10005,
    "POOLED_2017_2020_excl_6_15_2018": 10006,
    "POOLED_2017_2020_excl_SMSreg": 10007,
    "aut": 10500,
    "v2": {
        "temporal_le2016": 20000,
        "2017": 20001,
        "2018": 20002,
        "2019-2020": 20003,
        "2018_excl_6_15_2018": 20004,
        "POOLED_2017_2020": 20005,
        "POOLED_2017_2020_excl_6_15_2018": 20006,
        "POOLED_2017_2020_excl_SMSreg": 20007,
        "random_70_30": 20100,
        "dedup_temporal_le2016": 20200,
        "dedup_random_70_30": 20300,
        "non_generic_63": 20400,
        "aut": 20500,
    },
}


def cm_metrics(
    cm: np.ndarray,
    present_labels: np.ndarray | Sequence[int],
) -> tuple[float, float, float, float, float]:
    """Return (acc, kappa, weighted_f1, macro_f1_present, test_majority_acc) in % from C x C CM."""
    n = float(cm.sum())
    if n <= 0.0:
        nan = float("nan")
        return nan, nan, nan, nan, nan

    pres = np.asarray(present_labels, dtype=np.intp)
    row_sums = cm.sum(axis=1).astype(np.float64)
    col_sums = cm.sum(axis=0).astype(np.float64)
    tp = np.diag(cm).astype(np.float64)

    acc = float(tp.sum() / n)
    pe = float(np.dot(row_sums, col_sums) / (n * n))
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    denom = 2.0 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0)
    wf1 = float(np.dot(f1_c, row_sums) / n)
    mf1 = float(f1_c[pres].mean()) if len(pres) > 0 else float("nan")
    maj_acc = float(row_sums.max() / n)
    return 100.0 * acc, 100.0 * kappa, 100.0 * wf1, 100.0 * mf1, 100.0 * maj_acc


def point_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    present_labels: np.ndarray | Sequence[int],
) -> tuple[float, float, float, float, float]:
    """Compute (acc, kappa, weighted_f1, macro_f1_present, test_majority_acc) in % using int64 pair indexing."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n_cls = int(n_classes)
    pair_idx = yt * np.int64(n_cls) + yp
    cm = np.bincount(pair_idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return cm_metrics(cm, present_labels)


def build_date_cluster_boot_weights(
    date_strs: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> tuple[np.ndarray, int]:
    """Resample distinct HighestModDate strings with replacement and map back to row weights."""
    _, inv = np.unique(date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot).astype(np.float64)
    row_weights = date_mult[:, inv]
    return row_weights, n_dates


def build_shared_date_cluster_mult(
    all_date_strs: np.ndarray,
    seed: int,
    n_boot: int = N_BOOT,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Draw one shared cluster-multinomial table over all unique dates for cross-seed consistent bootstrap."""
    _, inv = np.unique(all_date_strs, return_inverse=True)
    n_dates = int(inv.max() + 1)
    rng = np.random.default_rng(seed)
    date_mult = rng.multinomial(n_dates, np.full(n_dates, 1.0 / n_dates), size=n_boot).astype(np.float64)
    return date_mult, inv, n_dates


def _cm_metrics_batch(cm: np.ndarray, pres: np.ndarray) -> np.ndarray:
    """Compute (B, 4) [acc, kappa, wf1, mf1_present] in % from batched (B, C, C) confusion matrices."""
    n_boot = cm.shape[0]
    row_sums = cm.sum(axis=2)
    col_sums = cm.sum(axis=1)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    n = row_sums.sum(axis=1)
    valid = n > 0.0

    acc = np.divide(tp.sum(axis=1), n, out=np.full(n_boot, np.nan, dtype=np.float64), where=valid)
    dot_rc = np.einsum("bc,bc->b", row_sums, col_sums)
    pe = np.divide(dot_rc, n * n, out=np.full(n_boot, np.nan, dtype=np.float64), where=valid)
    pe_lt1 = valid & (pe < 1.0)
    kappa = np.where(
        valid,
        np.where(pe_lt1, (acc - pe) / np.where(pe_lt1, 1.0 - pe, 1.0), 0.0),
        np.nan,
    )

    denom = 2.0 * tp + (col_sums - tp) + (row_sums - tp)
    f1_c = np.divide(2.0 * tp, denom, out=np.zeros_like(tp, dtype=np.float64), where=denom > 0.0)
    wf1 = np.divide(
        np.einsum("bc,bc->b", f1_c, row_sums),
        n,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid,
    )

    if len(pres) > 0:
        active_mask = row_sums[:, pres] > 0.0
        active_count = active_mask.sum(axis=1)
        f1_sum = np.where(active_mask, f1_c[:, pres], 0.0).sum(axis=1)
        mf1 = np.divide(
            f1_sum,
            active_count,
            out=np.full(n_boot, np.nan, dtype=np.float64),
            where=active_count > 0,
        )
    else:
        mf1 = np.full(n_boot, np.nan, dtype=np.float64)

    res = np.empty((n_boot, 4), dtype=np.float64)
    res[:, 0] = 100.0 * acc
    res[:, 1] = 100.0 * kappa
    res[:, 2] = 100.0 * wf1
    res[:, 3] = 100.0 * mf1
    return res


def bootstrap_from_weights(
    y_true: np.ndarray,
    preds_by_model: dict[str, np.ndarray],
    n_classes: int,
    present_labels: np.ndarray | Sequence[int],
    boot_weights: np.ndarray,
    train_maj_cls: int = 0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Return (model -> (B, 4) [acc, kappa, wf1, mf1], (B,) test_maj_acc, (B,) train_maj_acc)."""
    bw = np.asarray(boot_weights, dtype=np.float64)
    if bw.ndim != 2:
        raise ValueError(f"boot_weights must be 2D (n_boot, n_samples), got shape {bw.shape}")
    n_boot, n_samples = bw.shape

    yt = np.asarray(y_true, dtype=np.int64)
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} does not match boot_weights n_samples={n_samples}")

    n_cls = int(n_classes)
    cc = n_cls * n_cls
    pres = np.asarray(present_labels, dtype=np.intp)

    # Hoist true-label bootstrap counts and majority baselines once across all models.
    indptr = np.arange(n_samples + 1, dtype=np.int64)
    ones = np.ones(n_samples, dtype=np.float64)
    y_ind = sp.csr_matrix((ones, yt, indptr), shape=(n_samples, n_cls))
    y_ind.indptr = y_ind.indptr.astype(np.int64, copy=False)
    y_ind.indices = y_ind.indices.astype(np.int64, copy=False)

    true_counts = np.asarray(bw @ y_ind, dtype=np.float64)
    w_sum = true_counts.sum(axis=1)
    valid_w = w_sum > 0.0
    test_maj_arr = 100.0 * np.divide(
        true_counts.max(axis=1),
        w_sum,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid_w,
    )
    maj_idx = int(train_maj_cls)
    if not (0 <= maj_idx < n_cls):
        raise ValueError(f"train_maj_cls ({maj_idx}) out of range [0, {n_cls - 1}]")
    train_maj_arr = 100.0 * np.divide(
        true_counts[:, maj_idx],
        w_sum,
        out=np.full(n_boot, np.nan, dtype=np.float64),
        where=valid_w,
    )

    out: dict[str, np.ndarray] = {}
    for model_name, y_pred in preds_by_model.items():
        yp = np.asarray(y_pred, dtype=np.int64)
        if yp.shape != (n_samples,):
            raise ValueError(f"pred shape {yp.shape} for {model_name!r} does not match n_samples={n_samples}")
        pair_idx = yt * np.int64(n_cls) + yp
        p_mat = sp.csr_matrix((ones, pair_idx, indptr), shape=(n_samples, cc))
        p_mat.indptr = p_mat.indptr.astype(np.int64, copy=False)
        p_mat.indices = p_mat.indices.astype(np.int64, copy=False)
        cm = np.asarray(bw @ p_mat, dtype=np.float64).reshape(n_boot, n_cls, n_cls)
        out[model_name] = _cm_metrics_batch(cm, pres)

    return out, test_maj_arr, train_maj_arr


def seen_unseen_decomposition(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Decompose test accuracy into unseen-vector accuracy and seen-vector accuracy lift."""
    yt = np.asarray(y_te)
    yp = np.asarray(y_pred)
    n_te = len(yt)
    if n_te == 0:
        nan = float("nan")
        return {
            "n_test": 0.0,
            "s_pct": nan,
            "a_s_pct": nan,
            "a_u_pct": nan,
            "acc_pct": nan,
            "term_au_pct": nan,
            "term_seen_lift_pct": nan,
        }

    tr_keys = set(row_bytes_keys(X_tr))
    te_keys = row_bytes_keys(X_te)
    is_seen = np.array([k in tr_keys for k in te_keys], dtype=bool)
    n_seen = int(is_seen.sum())
    s = n_seen / n_te
    a_s = 100.0 * float((yt[is_seen] == yp[is_seen]).mean()) if n_seen > 0 else float("nan")
    a_u = 100.0 * float((yt[~is_seen] == yp[~is_seen]).mean()) if n_seen < n_te else float("nan")
    acc = 100.0 * float((yt == yp).mean())
    seen_lift = s * (a_s - a_u) if (not np.isnan(a_s) and not np.isnan(a_u)) else 0.0
    return {
        "n_test": float(n_te),
        "s_pct": 100.0 * s,
        "a_s_pct": a_s,
        "a_u_pct": a_u,
        "acc_pct": acc,
        "term_au_pct": a_u,
        "term_seen_lift_pct": seen_lift,
    }


def get_expanding_temporal_splits(years: np.ndarray | Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 3 expanding time-ordered CV index splits: (<=2012->2013, <=2013->2014, <=2014->2015|2016)."""
    yrs = np.asarray(years, dtype=np.int64)
    return [
        (np.flatnonzero(yrs <= 2012), np.flatnonzero(yrs == 2013)),
        (np.flatnonzero(yrs <= 2013), np.flatnonzero(yrs == 2014)),
        (np.flatnonzero(yrs <= 2014), np.flatnonzero((yrs == 2015) | (yrs == 2016))),
    ]


def aggregate_seed_and_boot_metrics(
    pts: Sequence[Sequence[float]] | np.ndarray,
    boot_draws_list: Sequence[np.ndarray] | np.ndarray,
    round_digits: int | None = 4,
) -> dict[str, float]:
    """Aggregate per-seed point metrics and date-cluster bootstrap draws into mean, ddof=1 std, and 95% CI bounds."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] < 4:
        raise ValueError(f"pts must have shape (n_seeds, >=4), got {pts_arr.shape}")
    pts_4 = pts_arr[:, :4]

    boot_arr = np.asarray(boot_draws_list, dtype=np.float64)
    if boot_arr.ndim == 3:
        if boot_arr.shape[2] < 4:
            raise ValueError(f"boot_draws_list must have >=4 metric columns, got {boot_arr.shape}")
        db_avg = np.mean(boot_arr[:, :, :4], axis=0)
    elif boot_arr.ndim == 2:
        if boot_arr.shape[1] < 4:
            raise ValueError(f"boot_draws_list must have >=4 metric columns, got {boot_arr.shape}")
        db_avg = boot_arr[:, :4]
    else:
        raise ValueError(f"boot_draws_list must be 2D or 3D, got shape {boot_arr.shape}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_lo = np.nanpercentile(db_avg, 2.5, axis=0)
        d_hi = np.nanpercentile(db_avg, 97.5, axis=0)

    def _fmt(val: float) -> float:
        if np.isnan(val):
            return float("nan")
        return round(float(val), round_digits) if round_digits is not None else float(val)

    metric_names = ("acc", "kappa", "wf1", "mf1_present")
    out: dict[str, float] = {}
    n_seeds = pts_4.shape[0]
    for idx, name in enumerate(metric_names):
        col = pts_4[:, idx]
        mean_val = float(np.mean(col))
        std_val = float(np.std(col, ddof=1)) if n_seeds > 1 else float("nan")
        out[f"{name}_mean"] = _fmt(mean_val)
        out[f"{name}_std"] = _fmt(std_val)
        out[f"{name}_date_ci_lo"] = _fmt(float(d_lo[idx]))
        out[f"{name}_date_ci_hi"] = _fmt(float(d_hi[idx]))
    return out


def remap_fold_labels(
    y_tr_fold: np.ndarray | Sequence[int],
    y_val_fold: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map fold training labels to contiguous [0..K-1] and validation labels to [0..K-1] or -1 if unseen."""
    y_tr_arr = np.asarray(y_tr_fold, dtype=np.int64)
    if y_tr_arr.ndim != 1:
        raise ValueError(f"y_tr_fold must be 1D, got shape {y_tr_arr.shape}")
    trained_classes = np.unique(y_tr_arr).astype(np.int64)
    y_tr_mapped = np.searchsorted(trained_classes, y_tr_arr).astype(np.int64)

    if y_val_fold is None:
        return y_tr_mapped, np.empty(0, dtype=np.int64), trained_classes

    y_val_arr = np.asarray(y_val_fold, dtype=np.int64)
    if y_val_arr.ndim != 1:
        raise ValueError(f"y_val_fold must be 1D, got shape {y_val_arr.shape}")
    if y_val_arr.size == 0 or trained_classes.size == 0:
        return y_tr_mapped, np.full(y_val_arr.shape, -1, dtype=np.int64), trained_classes

    idx = np.searchsorted(trained_classes, y_val_arr)
    clipped = np.minimum(idx, trained_classes.size - 1)
    in_trained = (idx < trained_classes.size) & (trained_classes[clipped] == y_val_arr)
    y_val_mapped = np.where(in_trained, idx, -1).astype(np.int64)
    return y_tr_mapped, y_val_mapped, trained_classes


def pad_and_normalize_proba(
    probs: np.ndarray,
    trained_classes: np.ndarray | Sequence[int],
    n_classes: int,
    fallback_prior: np.ndarray | Sequence[float] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Scatter (n_samples, K) probabilities into (n_samples, n_classes) with invalid-row fallback."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2:
        raise ValueError(f"probs must be 2D (n_samples, K), got shape {probs_arr.shape}")
    n_cls = int(n_classes)
    if n_cls <= 0:
        raise ValueError(f"n_classes must be > 0, got {n_classes}")
    tc = np.asarray(trained_classes, dtype=np.intp)
    if tc.ndim != 1 or tc.size != probs_arr.shape[1]:
        raise ValueError(
            f"trained_classes length ({tc.size}) must match probs columns ({probs_arr.shape[1]})"
        )
    if tc.size > 0 and (tc.min() < 0 or tc.max() >= n_cls):
        raise ValueError(f"trained_classes indices out of range [0, {n_cls - 1}]")

    if fallback_prior is not None:
        fp = np.asarray(fallback_prior, dtype=np.float64)
        if fp.ndim != 1 or fp.shape[0] != n_cls:
            raise ValueError(f"fallback_prior must have shape ({n_cls},), got {fp.shape}")
        if np.all(np.isfinite(fp)) and np.all(fp >= 0.0) and float(fp.sum()) > 0.0:
            fallback_row = fp / float(fp.sum())
        elif tc.size > 0:
            fallback_row = np.zeros(n_cls, dtype=np.float64)
            fallback_row[tc] = 1.0 / float(tc.size)
        else:
            fallback_row = np.full(n_cls, 1.0 / float(n_cls), dtype=np.float64)
    elif tc.size > 0:
        fallback_row = np.zeros(n_cls, dtype=np.float64)
        fallback_row[tc] = 1.0 / float(tc.size)
    else:
        fallback_row = np.full(n_cls, 1.0 / float(n_cls), dtype=np.float64)

    n_samples = probs_arr.shape[0]
    if n_samples == 0:
        return np.empty((0, n_cls), dtype=np.float64)

    out = np.zeros((n_samples, n_cls), dtype=np.float64)
    if tc.size > 0:
        out[:, tc] = probs_arr

    finite_rows = np.all(np.isfinite(out), axis=1)
    if np.any(finite_rows):
        out[finite_rows] = np.maximum(out[finite_rows], 0.0)
    row_sums = out.sum(axis=1)
    good = finite_rows & (row_sums > 0.0)

    if normalize and np.any(good):
        out[good] /= row_sums[good, None]
    if not np.all(good):
        out[~good] = fallback_row
    return out


def smooth_probs(
    probs: np.ndarray,
    eps: float = 1e-3,
    prior: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Mix normalized probability rows with a prior (or uniform) floor: (1 - eps) * p + eps * u."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] < 1:
        raise ValueError(f"probs must be 2D (n_samples, >=1), got shape {probs_arr.shape}")
    eps_f = float(eps)
    if not np.isfinite(eps_f) or eps_f < 0.0 or eps_f >= 1.0:
        raise ValueError(f"eps must satisfy 0.0 <= eps < 1.0, got {eps}")

    n_samples, n_classes = probs_arr.shape
    if prior is not None:
        u_arr = np.asarray(prior, dtype=np.float64)
        if u_arr.ndim != 1 or u_arr.shape[0] != n_classes:
            raise ValueError(f"prior must have shape ({n_classes},), got {u_arr.shape}")
        if not np.all(np.isfinite(u_arr)) or np.any(u_arr < 0.0) or float(u_arr.sum()) <= 0.0:
            raise ValueError("prior must be finite, non-negative, and have positive sum.")
        u = u_arr / float(u_arr.sum())
    else:
        u = np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)

    if n_samples == 0:
        return np.empty((0, n_classes), dtype=np.float64)

    probs_norm = pad_and_normalize_proba(
        probs_arr,
        np.arange(n_classes, dtype=np.intp),
        n_classes,
        fallback_prior=u,
        normalize=True,
    )
    return (1.0 - eps_f) * probs_norm + eps_f * u[None, :]


def fit_ls_temperature_scaling(
    probs_val: np.ndarray,
    y_val: np.ndarray | Sequence[int],
    eps: float = 1e-3,
    prior: np.ndarray | Sequence[float] | None = None,
    bounds: tuple[float, float] = (0.5, 5.0),
) -> float:
    """Fit bounded label-smoothed temperature scaling T minimizing held-out multi-class NLL."""
    p_sm = smooth_probs(probs_val, eps=eps, prior=prior)
    n_samples, n_classes = p_sm.shape
    yt = np.asarray(y_val, dtype=np.int64)
    if yt.ndim != 1 or yt.shape[0] != n_samples:
        raise ValueError(f"y_val shape {yt.shape} does not match probs_val rows ({n_samples},)")
    if len(bounds) != 2:
        raise ValueError(f"bounds must be a (low, high) pair, got {bounds}")
    lo, hi = float(bounds[0]), float(bounds[1])
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(f"bounds must satisfy 0 < low <= high, got {bounds}")
    if n_samples == 0:
        return 1.0
    if yt.min() < 0 or yt.max() >= n_classes:
        raise ValueError(f"y_val indices out of range [0, {n_classes - 1}]")
    if lo == hi:
        return lo

    log_p = np.log(np.clip(p_sm, 1e-12, 1.0))
    rows = np.arange(n_samples, dtype=np.intp)

    def _nll(temp: float) -> float:
        scaled = log_p / float(temp)
        lse = logsumexp(scaled, axis=1)
        return float(-np.mean(scaled[rows, yt] - lse))

    res = minimize_scalar(_nll, bounds=(lo, hi), method="bounded")
    return float(np.clip(res.x, lo, hi))


def apply_ls_temperature_scaling(
    probs: np.ndarray,
    temp: float,
    eps: float = 1e-3,
    prior: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Apply label-smoothed temperature scaling p_T = softmax(log(smooth_probs(p)) / temp)."""
    t = float(temp)
    if not np.isfinite(t) or t <= 0.0:
        raise ValueError(f"temp must be finite and > 0, got {temp}")
    p_sm = smooth_probs(probs, eps=eps, prior=prior)
    if p_sm.shape[0] == 0:
        return p_sm
    log_p = np.log(np.clip(p_sm, 1e-12, 1.0))
    scaled = log_p / t
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def predictive_entropy(
    probs: np.ndarray,
    normalize: bool = False,
) -> np.ndarray:
    """Compute Shannon predictive entropy (in nats, or normalized to [0, 1]) per row."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] == 0:
        raise ValueError(f"probs must be 2D (n_samples, >=1), got shape {probs_arr.shape}")
    n_samples, n_classes = probs_arr.shape
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)

    probs_norm = pad_and_normalize_proba(
        probs_arr,
        np.arange(n_classes, dtype=np.intp),
        n_classes,
        normalize=True,
    )
    p = np.clip(probs_norm, 0.0, 1.0)
    terms = np.where(p > 0.0, p * np.log(np.where(p > 0.0, p, 1.0)), 0.0)
    ent = np.maximum(0.0, -terms.sum(axis=1))
    if normalize:
        if n_classes > 1:
            ent = ent / np.log(float(n_classes))
        else:
            ent = np.zeros(n_samples, dtype=np.float64)
        return np.clip(ent, 0.0, 1.0).astype(np.float64, copy=False)
    return np.clip(ent, 0.0, np.log(float(n_classes))).astype(np.float64, copy=False)


def atomic_save_npz(path: Path | str, **arrays: Any) -> Path:
    """Atomically write compressed NumPy arrays to path via sibling temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            np.savez_compressed(tmp, **arrays)
            tmp.flush()
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_save_json(
    path: Path | str,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
) -> Path:
    """Atomically write JSON payload to path via sibling temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, indent=indent, sort_keys=sort_keys)
            tmp.flush()
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return target
