"""Dual-track v2 malware family drift-classification suite.

Strictly separates:
- Track 1 (`track="inductive"`, `adaptation_mode="none"`): zero test access; all IDF/rich
  transforms, hyperparameter grids, base-member temperature scales, simplex stacking weights,
  and recency half-life are fit strictly on `<=2016` expanding CV (or 3-fold `StratifiedKFold`
  inside `tr_idx` for random regimes).
- Track 2 (`track="transductive_label_shift"`): uses ONLY unlabeled `X_batch` (zero `y_test`)
  with count-aware `reg_sld_em` and `rlls_bbse` (joint `C_val` from expanding-CV OOF predictions),
  tuned strictly on `<=2016` expanding CV and evaluated in `pooled_batch` and `per_window_batch`
  modes across all 5 benchmark regimes.

Writes the five v2 tables under `results/tables/`:
    v2_metrics_summary.csv
    v2_calibration_rejection_aut.csv
    v2_label_shift_priors.csv
    v2_vs_baseline_comparison.csv
    v2_timing_log.csv

Usage:
    python src/drift_models_v2.py --seeds 42 43 44 45 46 47 48 49 50 51
    python src/drift_models_v2.py --dataset synthetic --seeds 42 --skip-write
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import nnls
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

try:
    from data_prep import (
        CANONICAL_PERM_COLS_166,
        GENERIC_FAMILIES,
        NUMERIC_MAPPED_COLS,
        apply_cutoff_filter,
        collapse_exact_xy,
        collapse_exact_xy_summed,
        compute_temporal_recency_weights,
        dedup_rows_with_inverse,
        fit_transform_rich_172,
        fit_transform_tfidf_permissions,
        load_clean_base,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        aggregate_seed_and_boot_metrics,
        apply_ls_temperature_scaling,
        atomic_save_json,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        fit_ls_temperature_scaling,
        get_expanding_temporal_splits,
        pad_and_normalize_proba,
        point_metrics,
        predictive_entropy,
        remap_fold_labels,
        smooth_probs,
    )
except ImportError:  # pragma: no cover
    from src.data_prep import (
        CANONICAL_PERM_COLS_166,
        GENERIC_FAMILIES,
        NUMERIC_MAPPED_COLS,
        apply_cutoff_filter,
        collapse_exact_xy,
        collapse_exact_xy_summed,
        compute_temporal_recency_weights,
        dedup_rows_with_inverse,
        fit_transform_rich_172,
        fit_transform_tfidf_permissions,
        load_clean_base,
        make_dedup_dataset,
        row_bytes_keys,
    )
    from src.eval_utils import (
        BOOT_SEED,
        CANONICAL_BOOT_OFFSETS,
        aggregate_seed_and_boot_metrics,
        apply_ls_temperature_scaling,
        atomic_save_json,
        bootstrap_from_weights,
        build_date_cluster_boot_weights,
        build_shared_date_cluster_mult,
        fit_ls_temperature_scaling,
        get_expanding_temporal_splits,
        pad_and_normalize_proba,
        point_metrics,
        predictive_entropy,
        remap_fold_labels,
        smooth_probs,
    )

BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"
CUTOFF_YEAR = 2016
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(42, 52))
N_NUMERIC = len(NUMERIC_MAPPED_COLS)

DEFAULT_TAUS: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 0.85)
DEFAULT_COVERAGES: tuple[float, ...] = (1.0, 0.8, 0.6, 0.4)
DEFAULT_KS: tuple[int, ...] = (1, 3, 5)
AUT_WINDOWS: tuple[str, ...] = ("2017", "2018", "2019-2020")

TRACK_INDUCTIVE = "inductive"
TRACK_SHIFT = "transductive_label_shift"
ADAPT_NONE = "none"
ADAPT_POOLED = "pooled_batch"
ADAPT_PERWIN = "per_window_batch"

ENSEMBLE_MEMBERS: tuple[str, ...] = (
    "ET500_raw_172",
    "ET500_rich182",
    "RF500_tfidf_u",
    "LGB_rich182_u",
    "XGB_rich182_b64_p05",
    "MLP_rich182_u",
    "KNN7_cos_tfidf_u",
)

TRACK1_MODELS: tuple[str, ...] = (
    "ET500_raw_172",
    "ET500_tfidf_172",
    "ET500_rich182",
    "ET500_rich182_p05",
    "ET500_rich_groups",
    "RF500_tfidf_u",
    "RF500_rich182_p05",
    "LGB_rich182_u",
    "XGB_rich182_b64_p05",
    "MLP_rich182_u",
    "KNN7_cos_tfidf_u",
    "DriftBlend_v2_equal",
    "DriftStack_v2_expcv",
    "DriftStack_v2_recency_expcv",
)

TRACK2_POOLED_MODELS: tuple[str, ...] = (
    "DriftStack_v2_RegSLD_pooled",
    "DriftStack_v2_RLLS_pooled",
    "ET500_rich182_RegSLD_pooled",
)

TRACK2_PERWIN_MODELS: tuple[str, ...] = (
    "DriftStack_v2_RegSLD_perwin",
    "DriftStack_v2_RLLS_perwin",
)

TRACK2_ALL_MODELS: tuple[str, ...] = (
    "DriftStack_v2_RegSLD_pooled",
    "DriftStack_v2_RegSLD_perwin",
    "DriftStack_v2_RLLS_pooled",
    "DriftStack_v2_RLLS_perwin",
    "ET500_rich182_RegSLD_pooled",
)

CAL_MODELS: tuple[str, ...] = (
    "ET500_raw_172",
    "ET500_rich182",
    "LGB_rich182_u",
    "XGB_rich182_b64_p05",
    "MLP_rich182_u",
    "DriftStack_v2_expcv",
)

REJ_SPECS: tuple[tuple[str, str], ...] = (
    ("ET500_raw_172", "Uncalibrated"),
    ("ET500_raw_172", "Unbounded_TS_2016"),
    ("ET500_raw_172", "LS_TempScale_2016"),
    ("ET500_rich182", "Uncalibrated"),
    ("ET500_rich182", "Unbounded_TS_2016"),
    ("ET500_rich182", "LS_TempScale_2016"),
    ("LGB_rich182_u", "LS_TempScale_2016"),
    ("XGB_rich182_b64_p05", "LS_TempScale_2016"),
    ("MLP_rich182_u", "LS_TempScale_2016"),
    ("DriftStack_v2_expcv", "Uncalibrated"),
    ("DriftStack_v2_expcv", "TempScale_ExpCV"),
    ("DriftStack_v2_expcv", "DedupOOF_Sigmoid_CV3"),
)

METRICS_SUMMARY_COLS: tuple[str, ...] = (
    "track",
    "adaptation_mode",
    "regime",
    "window",
    "model",
    "n_rows",
    "n_present_fams",
    "n_unique_dates",
    "n_features",
    "acc_mean",
    "acc_std",
    "acc_date_ci_lo",
    "acc_date_ci_hi",
    "kappa_mean",
    "kappa_std",
    "kappa_date_ci_lo",
    "kappa_date_ci_hi",
    "wf1_mean",
    "wf1_std",
    "wf1_date_ci_lo",
    "wf1_date_ci_hi",
    "mf1_present_mean",
    "mf1_present_std",
    "mf1_present_date_ci_lo",
    "mf1_present_date_ci_hi",
    "test_maj_acc",
    "test_maj_date_ci_lo",
    "test_maj_date_ci_hi",
    "train_maj_acc",
    "train_maj_date_ci_lo",
    "train_maj_date_ci_hi",
)

CAL_REJ_AUT_COLS: tuple[str, ...] = (
    "record_type",
    "track",
    "model",
    "calibration",
    "score_kind",
    "window",
    "n_rows",
    "nll",
    "brier",
    "ece",
    "temperature",
    "threshold_kind",
    "tau",
    "target_coverage",
    "coverage",
    "n_retained",
    "retained_acc",
    "retained_mf1_present",
    "colliding_acc",
    "unseen_acc",
    "n_colliding_retained",
    "n_unseen_retained",
    "aurc",
    "e_aurc",
    "top1_acc",
    "top3_acc",
    "top5_acc",
    "prior_top1_acc",
    "prior_top3_acc",
    "prior_top5_acc",
    "scope",
    "weighting",
    "aut_acc",
    "aut_acc_std",
    "aut_acc_date_ci_lo",
    "aut_acc_date_ci_hi",
    "aut_kappa",
    "aut_kappa_std",
    "aut_kappa_date_ci_lo",
    "aut_kappa_date_ci_hi",
    "aut_mf1_present",
    "aut_mf1_present_std",
    "aut_mf1_present_date_ci_lo",
    "aut_mf1_present_date_ci_hi",
)

LABEL_SHIFT_PRIORS_COLS: tuple[str, ...] = (
    "track",
    "model",
    "adaptation_mode",
    "window",
    "family",
    "n_train",
    "p_train",
    "q_hat_mean",
    "q_hat_std",
    "q_actual",
    "abs_err_mean",
    "rank_actual",
)

COMPARISON_COLS: tuple[str, ...] = (
    "track",
    "regime",
    "window",
    "model",
    "baseline_model",
    "acc_pct",
    "base_acc_pct",
    "acc_delta",
    "kappa_pct",
    "base_kappa_pct",
    "kappa_delta",
    "mf1_pct",
    "base_mf1_pct",
    "mf1_delta",
    "excl_smsreg_pct",
    "base_excl_smsreg_pct",
    "excl_smsreg_delta",
    "v2_sec_per_seed",
)

TIMING_COLS: tuple[str, ...] = (
    "track",
    "regime",
    "seed",
    "model",
    "n_train_raw",
    "n_train_collapsed",
    "n_test_raw",
    "n_test_unique",
    "n_features",
    "transform_sec",
    "fit_sec",
    "predict_sec",
    "adapt_sec",
    "total_sec",
)


def _log_stage(stage: str, t0: float, msg: str = "") -> None:
    elapsed = time.perf_counter() - t0
    suffix = f": {msg}" if msg else ""
    print(f"[v2 {elapsed:6.1f}s] {stage}{suffix}", flush=True)


def _round_or_nan(val: float, digits: int = 4) -> float:
    fval = float(val)
    return float("nan") if not np.isfinite(fval) else round(fval, digits)


def _safe_nanmean(vals: Sequence[float]) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    return float(valid.mean()) if valid.size > 0 else float("nan")


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is not None:
        return float(trap_fn(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def _class_prior_and_counts(y: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y, dtype=np.int64)
    n_cls = int(n_classes)
    counts = np.bincount(y_arr, minlength=n_cls).astype(np.float64) if y_arr.size else np.zeros(n_cls, dtype=np.float64)
    total = float(counts.sum())
    if total <= 0.0:
        prior = np.full(n_cls, 1.0 / max(1, n_cls), dtype=np.float64)
    else:
        prior = counts / total
    return prior, counts


def _safe_prior_for_division(p_train: np.ndarray) -> np.ndarray:
    p = np.asarray(p_train, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 1e-12)
    return p / float(p.sum())


# ---------------------------------------------------------------------------
# Track 2: Unsupervised Label-Shift Estimators (X_batch only, ZERO y_test)
# ---------------------------------------------------------------------------

def reg_sld_em(
    probs: np.ndarray,
    p_train: np.ndarray,
    n_train_counts: np.ndarray,
    eps_mix: float = 1e-2,
    prior_strength: float = 50.0,
    damp: float = 0.7,
    max_iter: int = 150,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Count-aware regularized Saerens-Latinne-Decaestecker (SLD) EM label-shift adaptation."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] < 1:
        raise ValueError(f"probs must be 2D (N, >=1), got shape {probs_arr.shape}")
    n_samples, n_classes = probs_arr.shape

    p_tr_arr = np.asarray(p_train, dtype=np.float64)
    n_tr_arr = np.asarray(n_train_counts, dtype=np.float64)
    if p_tr_arr.shape != (n_classes,) or n_tr_arr.shape != (n_classes,):
        raise ValueError(
            f"p_train {p_tr_arr.shape} and n_train_counts {n_tr_arr.shape} must have shape ({n_classes},)"
        )
    if not (0.0 <= float(eps_mix) < 1.0):
        raise ValueError(f"eps_mix must be in [0, 1), got {eps_mix}")
    if float(prior_strength) < 0.0:
        raise ValueError(f"prior_strength must be >= 0, got {prior_strength}")
    if not (0.0 < float(damp) <= 1.0):
        raise ValueError(f"damp must be in (0, 1], got {damp}")

    p_train_safe = _safe_prior_for_division(p_tr_arr)
    if n_samples == 0:
        return np.empty((0, n_classes), dtype=np.float64), p_train_safe.copy()

    p_s = smooth_probs(probs_arr, eps=float(eps_mix), prior=p_train_safe)
    eff_strength = float(prior_strength) * (
        1.0 + (float(n_samples) / 100.0) * (50.0 / np.maximum(n_tr_arr, 1.0)) ** 2
    )
    pseudo_counts = eff_strength * p_train_safe

    q_cur = p_train_safe.copy()
    d = float(damp)
    for _ in range(int(max_iter)):
        ratio = q_cur / p_train_safe
        post = p_s * ratio[None, :]
        post_sum = post.sum(axis=1, keepdims=True)
        bad = (~np.isfinite(post_sum[:, 0])) | (post_sum[:, 0] <= 0.0)
        if np.any(bad):
            post[bad] = p_train_safe
            post_sum = post.sum(axis=1, keepdims=True)
        post /= post_sum

        q_em = (post.sum(axis=0) + pseudo_counts) / (float(n_samples) + eff_strength)
        q_em_sum = float(q_em.sum())
        q_em = q_em / q_em_sum if q_em_sum > 0.0 else p_train_safe.copy()
        q_next = (1.0 - d) * q_cur + d * q_em
        q_sum = float(q_next.sum())
        q_next = q_next / q_sum if q_sum > 0.0 else p_train_safe.copy()
        if float(np.max(np.abs(q_next - q_cur))) < float(tol):
            q_cur = q_next
            break
        q_cur = q_next

    adapted = p_s * (q_cur / p_train_safe)[None, :]
    adapted = pad_and_normalize_proba(
        adapted,
        np.arange(n_classes, dtype=np.intp),
        n_classes,
        fallback_prior=q_cur,
        normalize=True,
    )
    return adapted, q_cur


def rlls_bbse(
    probs: np.ndarray,
    C_val: np.ndarray,
    p_train: np.ndarray,
    n_train_counts: np.ndarray,
    reg_lambda: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray]:
    """Regularized Learning under Label Shift (RLLS / BBSE) via non-negative ridge NNLS."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[1] < 1:
        raise ValueError(f"probs must be 2D (N, >=1), got shape {probs_arr.shape}")
    n_samples, n_classes = probs_arr.shape

    c_mat = np.asarray(C_val, dtype=np.float64)
    p_tr_arr = np.asarray(p_train, dtype=np.float64)
    n_tr_arr = np.asarray(n_train_counts, dtype=np.float64)
    if c_mat.shape != (n_classes, n_classes):
        raise ValueError(f"C_val shape {c_mat.shape} != ({n_classes}, {n_classes})")
    if p_tr_arr.shape != (n_classes,) or n_tr_arr.shape != (n_classes,):
        raise ValueError(
            f"p_train {p_tr_arr.shape} and n_train_counts {n_tr_arr.shape} must have shape ({n_classes},)"
        )

    p_train_safe = _safe_prior_for_division(p_tr_arr)
    if n_samples == 0:
        return np.empty((0, n_classes), dtype=np.float64), p_train_safe.copy()

    y_hat = probs_arr.argmax(axis=1)
    mu_test = np.bincount(y_hat, minlength=n_classes).astype(np.float64) / float(n_samples)

    scale = np.sqrt(1.0 + 100.0 / np.maximum(n_tr_arr, 1.0))
    lam = max(float(reg_lambda), 1e-12)
    sqrt_lam = np.sqrt(lam)
    A = np.vstack([c_mat, sqrt_lam * np.diag(scale)])
    b = np.concatenate([mu_test, sqrt_lam * scale])
    w, _ = nnls(A, b)

    q_hat = w * p_train_safe
    q_sum = float(q_hat.sum())
    if not np.isfinite(q_sum) or q_sum <= 0.0:
        q_hat = p_train_safe.copy()
    else:
        q_hat = q_hat / q_sum

    p_sm = smooth_probs(probs_arr, eps=1e-6, prior=p_train_safe)
    adapted = p_sm * (q_hat / p_train_safe)[None, :]
    adapted = pad_and_normalize_proba(
        adapted,
        np.arange(n_classes, dtype=np.intp),
        n_classes,
        fallback_prior=q_hat,
        normalize=True,
    )
    return adapted, q_hat


def _build_joint_confusion_matrix(
    y_oof_true: np.ndarray,
    oof_probs: np.ndarray,
    p_train: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    """Build joint matrix C_val[:, j] = P_oof(y_hat | y=j) * p_train[j] with diagonal fallback."""
    n_cls = int(n_classes)
    p_tr_safe = _safe_prior_for_division(p_train)
    c_val = np.zeros((n_cls, n_cls), dtype=np.float64)

    if y_oof_true.size > 0 and oof_probs.shape[0] == y_oof_true.size:
        y_hat = oof_probs.argmax(axis=1).astype(np.int64)
        yt = np.asarray(y_oof_true, dtype=np.int64)
        pair_idx = y_hat * np.int64(n_cls) + yt
        cm_oof = np.bincount(pair_idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls).astype(np.float64)
    else:
        cm_oof = np.zeros((n_cls, n_cls), dtype=np.float64)

    for j in range(n_cls):
        col_sum = float(cm_oof[:, j].sum())
        if col_sum > 0.0:
            c_val[:, j] = (cm_oof[:, j] / col_sum) * p_tr_safe[j]
        else:
            c_val[j, j] = p_tr_safe[j]
    return c_val


# ---------------------------------------------------------------------------
# Calibration, Selective Prediction (max_prob & neg_entropy), Top-k, AUT
# ---------------------------------------------------------------------------

def calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute multi-class NLL (nats), Brier score, and ECE (in [0, 1]) over n_bins."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if n_samples == 0:
        nan = float("nan")
        return {"nll": nan, "brier": nan, "ece": nan}

    probs_norm = pad_and_normalize_proba(
        probs_arr, np.arange(n_classes, dtype=np.intp), n_classes, normalize=True,
    )
    rows = np.arange(n_samples, dtype=np.intp)
    p_true = np.clip(probs_norm[rows, yt], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    brier = float(np.mean(np.sum(probs_norm * probs_norm, axis=1) - 2.0 * probs_norm[rows, yt] + 1.0))

    conf = probs_norm.max(axis=1)
    pred = probs_norm.argmax(axis=1)
    correct = (pred == yt).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n_samples) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
    return {"nll": nll, "brier": brier, "ece": float(ece)}


def compute_selective_metrics(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    *,
    score_kind: str = "max_prob",
    is_colliding_mask: np.ndarray | Sequence[bool] | None = None,
    taus: Sequence[float] = DEFAULT_TAUS,
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """Compute AURC, E-AURC, and threshold/coverage slices for max_prob or neg_entropy."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if yt.shape != (n_samples,):
        raise ValueError(f"y_true shape {yt.shape} != ({n_samples},)")
    if score_kind not in ("max_prob", "neg_entropy"):
        raise ValueError(f"Unsupported score_kind {score_kind!r}")

    if is_colliding_mask is not None:
        coll_arr = np.asarray(is_colliding_mask, dtype=bool)
    else:
        coll_arr = None

    if n_samples == 0:
        nan = float("nan")
        return {
            "aurc": nan,
            "e_aurc": nan,
            "tau_rows": [
                {
                    "tau": float(t),
                    "coverage": 0.0,
                    "n_retained": 0,
                    "retained_acc": nan,
                    "retained_mf1_present": nan,
                    "colliding_acc": nan,
                    "unseen_acc": nan,
                    "n_colliding_retained": 0,
                    "n_unseen_retained": 0,
                }
                for t in taus
            ],
            "coverage_rows": [
                {
                    "target_coverage": float(c),
                    "tau": nan,
                    "coverage": 0.0,
                    "n_retained": 0,
                    "retained_acc": nan,
                    "retained_mf1_present": nan,
                    "colliding_acc": nan,
                    "unseen_acc": nan,
                    "n_colliding_retained": 0,
                    "n_unseen_retained": 0,
                }
                for c in coverages
            ],
        }

    probs_norm = pad_and_normalize_proba(
        probs_arr, np.arange(n_classes, dtype=np.intp), n_classes, normalize=True,
    )
    if score_kind == "max_prob":
        score = probs_norm.max(axis=1)
    else:
        score = 1.0 - predictive_entropy(probs_norm, normalize=True)

    y_pred = probs_norm.argmax(axis=1).astype(np.int64)
    correct = (y_pred == yt).astype(np.float64)

    order = np.argsort(-score, kind="mergesort")
    score_sorted = score[order]
    corr_sorted = correct[order]
    _, inv, counts = np.unique(score_sorted, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=corr_sorted)
    corr_tie_avg = (sums / counts)[inv]

    cum_correct = np.cumsum(corr_tie_avg)
    ranks = np.arange(1, n_samples + 1, dtype=np.float64)
    cov_curve = ranks / float(n_samples)
    risk_curve = 1.0 - (cum_correct / ranks)
    cov_ext = np.concatenate(([0.0], cov_curve))
    risk_ext = np.concatenate(([risk_curve[0]], risk_curve))
    aurc = _trapezoid(risk_ext, cov_ext)

    err_rate = 1.0 - float(correct.mean())
    if err_rate <= 0.0:
        opt_aurc = 0.0
    elif err_rate >= 1.0:
        opt_aurc = 1.0
    else:
        opt_aurc = err_rate + (1.0 - err_rate) * float(np.log(1.0 - err_rate))
    e_aurc = float(aurc - opt_aurc)

    def _subset(mask: np.ndarray) -> dict[str, Any]:
        n_ret = int(mask.sum())
        cov = float(n_ret / n_samples)
        if n_ret == 0:
            nan = float("nan")
            return {
                "coverage": 0.0,
                "n_retained": 0,
                "retained_acc": nan,
                "retained_mf1_present": nan,
                "colliding_acc": nan,
                "unseen_acc": nan,
                "n_colliding_retained": 0,
                "n_unseen_retained": 0,
            }
        yt_sub = yt[mask]
        yp_sub = y_pred[mask]
        pres_sub = np.unique(yt_sub)
        acc_sub, _, _, mf1_sub, _ = point_metrics(yt_sub, yp_sub, n_classes, pres_sub)

        if coll_arr is not None:
            c_mask = mask & coll_arr
            u_mask = mask & (~coll_arr)
            n_c = int(c_mask.sum())
            n_u = int(u_mask.sum())
            c_acc = 100.0 * float((y_pred[c_mask] == yt[c_mask]).mean()) if n_c > 0 else float("nan")
            u_acc = 100.0 * float((y_pred[u_mask] == yt[u_mask]).mean()) if n_u > 0 else float("nan")
        else:
            n_c = 0
            n_u = 0
            c_acc = float("nan")
            u_acc = float("nan")

        return {
            "coverage": cov,
            "n_retained": n_ret,
            "retained_acc": float(acc_sub),
            "retained_mf1_present": float(mf1_sub),
            "colliding_acc": c_acc,
            "unseen_acc": u_acc,
            "n_colliding_retained": n_c,
            "n_unseen_retained": n_u,
        }

    tau_rows = [{"tau": float(tau), **_subset(score >= float(tau))} for tau in taus]
    coverage_rows: list[dict[str, Any]] = []
    for target_cov in coverages:
        tc = float(target_cov)
        if tc >= 1.0:
            eff_tau = float(score.min())
            mask = np.ones(n_samples, dtype=bool)
        elif tc <= 0.0:
            eff_tau = float("inf")
            mask = np.zeros(n_samples, dtype=bool)
        else:
            k = max(1, min(n_samples, int(np.ceil(tc * n_samples))))
            eff_tau = float(np.partition(score, n_samples - k)[n_samples - k])
            mask = score >= eff_tau
        coverage_rows.append({"target_coverage": tc, "tau": eff_tau, **_subset(mask)})

    return {
        "aurc": float(aurc),
        "e_aurc": e_aurc,
        "tau_rows": tau_rows,
        "coverage_rows": coverage_rows,
    }


def compute_topk_accuracy(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence[int],
    y_train: np.ndarray | Sequence[int],
    ks: Sequence[int] = DEFAULT_KS,
) -> dict[str, float]:
    """Compute Top-k accuracy (%) and frequency-ordered training-prior Top-k baseline."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    y_tr = np.asarray(y_train, dtype=np.int64)
    n_samples, n_classes = probs_arr.shape
    if n_samples == 0:
        out = {f"top{int(k)}": float("nan") for k in ks}
        out.update({f"prior_top{int(k)}": float("nan") for k in ks})
        return out

    order = np.argsort(-probs_arr, axis=1, kind="mergesort")
    out: dict[str, float] = {}
    for k in ks:
        kk = int(k)
        hits = (order[:, : min(kk, n_classes)] == yt[:, None]).any(axis=1)
        out[f"top{kk}"] = 100.0 * float(hits.mean())

    counts = np.bincount(y_tr, minlength=n_classes) if y_tr.size else np.zeros(n_classes, dtype=np.int64)
    ranked = np.argsort(-counts, kind="mergesort")
    for k in ks:
        kk = int(k)
        out[f"prior_top{kk}"] = 100.0 * float(np.isin(yt, ranked[: min(kk, n_classes)]).mean())
    return out


def compute_aut(
    window_metrics: Sequence[float] | np.ndarray,
    window_counts: Sequence[int | float] | np.ndarray | None = None,
    weighting: str = "equal_span",
) -> float:
    """Compute Area Under Time (AUT) across ordered temporal windows."""
    vals = np.asarray(window_metrics, dtype=np.float64)
    if vals.ndim != 1 or vals.size == 0:
        raise ValueError(f"window_metrics must be non-empty 1D, got shape {vals.shape}")
    if vals.size == 1:
        return float(vals[0])
    if weighting == "equal_span":
        x = np.arange(vals.size, dtype=np.float64)
        return float(_trapezoid(vals, x) / float(vals.size - 1))
    if weighting == "sample_weighted":
        if window_counts is None:
            raise ValueError("window_counts required when weighting='sample_weighted'")
        cnts = np.asarray(window_counts, dtype=np.float64)
        weights = cnts / float(cnts.sum())
        return float(np.dot(weights, vals))
    raise ValueError(f"Unsupported weighting {weighting!r}")


# ---------------------------------------------------------------------------
# Leak-Free Feature Views & Base Estimators
# ---------------------------------------------------------------------------

def _transform_views_for_split(
    X_tr_raw: np.ndarray,
    X_eval_list: Sequence[np.ndarray],
    perm_cols: Sequence[str],
    *,
    need_tfidf: bool = True,
    need_rich: bool = True,
    need_groups: bool = False,
) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray]], dict[str, float]]:
    """Fit feature transforms strictly on X_tr_raw and apply to X_tr_raw and X_eval_list."""
    n_num = min(N_NUMERIC, X_tr_raw.shape[1])
    tr_views: dict[str, np.ndarray] = {"raw_172": np.ascontiguousarray(X_tr_raw, dtype=np.float32)}
    eval_views: list[dict[str, np.ndarray]] = [
        {"raw_172": np.ascontiguousarray(xe, dtype=np.float32)} for xe in X_eval_list
    ]
    t_map: dict[str, float] = {"raw_172": 0.0}

    if need_tfidf:
        t0 = time.perf_counter()
        X_tr_tf, X_ev_tf_list = fit_transform_tfidf_permissions(X_tr_raw, X_eval_list, n_numeric=n_num)
        t_map["tfidf_172"] = time.perf_counter() - t0
        tr_views["tfidf_172"] = X_tr_tf
        for idx, xev in enumerate(X_ev_tf_list):
            eval_views[idx]["tfidf_172"] = xev

    if need_rich:
        t0 = time.perf_counter()
        X_tr_r, X_ev_r_list, _ = fit_transform_rich_172(
            X_tr_raw, X_eval_list, perm_cols=perm_cols, n_numeric=n_num, include_perm_groups=False,
        )
        t_map["rich_182"] = time.perf_counter() - t0
        tr_views["rich_182"] = X_tr_r
        for idx, xev in enumerate(X_ev_r_list):
            eval_views[idx]["rich_182"] = xev

    if need_groups:
        t0 = time.perf_counter()
        X_tr_g, X_ev_g_list, _ = fit_transform_rich_172(
            X_tr_raw, X_eval_list, perm_cols=perm_cols, n_numeric=n_num, include_perm_groups=True,
        )
        t_map["rich_groups"] = time.perf_counter() - t0
        tr_views["rich_groups"] = X_tr_g
        for idx, xev in enumerate(X_ev_g_list):
            eval_views[idx]["rich_groups"] = xev

    return tr_views, eval_views, t_map


def _collapse_view_weights(
    X_view: np.ndarray,
    y: np.ndarray,
    *,
    years: np.ndarray | None = None,
    half_life: float | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]]:
    """Collapse exact (X_view, y) once and derive p1, p05, unweighted, and optional recency weights."""
    X_u, y_u, counts = collapse_exact_xy(X_view, y, weight_power=1.0, normalize_weights=False)
    w_p1 = counts
    w_p05_raw = np.power(counts, 0.5)
    w_p05 = w_p05_raw / float(w_p05_raw.mean()) if w_p05_raw.size > 0 else w_p05_raw

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {
        "p1": (X_u, y_u, w_p1),
        "p05": (X_u, y_u, w_p05),
        "u": (X_u, y_u, None),
    }

    if years is not None and half_life is not None:
        w_rec = compute_temporal_recency_weights(
            years, cutoff_year=int(np.max(years)), half_life=float(half_life), min_weight=0.10,
        )
        X_rec_u, y_rec_u, w_rec_sum_u = collapse_exact_xy_summed(X_view, y, w_rec)
        # Align counts safely in case of any ordering differences (identical set of unique pairs)
        if X_rec_u.shape == X_u.shape and np.array_equal(X_rec_u, X_u) and np.array_equal(y_rec_u, y_u):
            mean_rec = w_rec_sum_u / np.maximum(counts, 1.0)
            w_rec_mean_u = mean_rec / float(mean_rec.mean()) if mean_rec.size > 0 else mean_rec
            w_rec_p05_raw = mean_rec * np.power(counts, 0.5)
            w_rec_p05 = w_rec_p05_raw / float(w_rec_p05_raw.mean()) if w_rec_p05_raw.size > 0 else w_rec_p05_raw
        else:
            _, _, cnts_rec = collapse_exact_xy(X_view, y, weight_power=1.0, normalize_weights=False)
            mean_rec = w_rec_sum_u / np.maximum(cnts_rec, 1.0)
            w_rec_mean_u = mean_rec / float(mean_rec.mean()) if mean_rec.size > 0 else mean_rec
            w_rec_p05_raw = mean_rec * np.power(cnts_rec, 0.5)
            w_rec_p05 = w_rec_p05_raw / float(w_rec_p05_raw.mean()) if w_rec_p05_raw.size > 0 else w_rec_p05_raw
        out["rec_sum"] = (X_rec_u, y_rec_u, w_rec_sum_u)
        out["rec_mean_u"] = (X_rec_u, y_rec_u, w_rec_mean_u)
        out["rec_p05"] = (X_rec_u, y_rec_u, w_rec_p05)

    return out


def _fit_predict_estimator_u(
    clf: Any,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval_u_list: Sequence[np.ndarray],
    eval_inv_list: Sequence[np.ndarray],
    n_classes: int,
    fallback_prior: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[list[np.ndarray], float, float]:
    """Fit estimator on remapped collapsed training data and predict on deduped eval batches."""
    y_m, _, trained_classes = remap_fold_labels(y_fit, None)
    t0 = time.perf_counter()
    if trained_classes.size == 1:
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = []
        for inv in eval_inv_list:
            arr = np.zeros((inv.shape[0], int(n_classes)), dtype=np.float64)
            if inv.shape[0] > 0:
                arr[:, int(trained_classes[0])] = 1.0
            out.append(arr)
        return out, fit_sec, time.perf_counter() - t1

    est = clone(clf)
    if sample_weight is not None:
        est.fit(X_fit, y_m, sample_weight=sample_weight)
    else:
        est.fit(X_fit, y_m)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    out_probs: list[np.ndarray] = []
    for X_u, inv in zip(X_eval_u_list, eval_inv_list):
        if X_u.shape[0] == 0 or inv.shape[0] == 0:
            out_probs.append(np.empty((0, int(n_classes)), dtype=np.float64))
        else:
            p_u = est.predict_proba(X_u)
            p_u_full = pad_and_normalize_proba(
                p_u, trained_classes, n_classes, fallback_prior=fallback_prior, normalize=True,
            )
            out_probs.append(p_u_full[inv])
    pred_sec = time.perf_counter() - t1
    return out_probs, fit_sec, pred_sec


def _fit_predict_mlp_u(
    X_fit_u: np.ndarray,
    y_fit_u: np.ndarray,
    X_eval_u_list: Sequence[np.ndarray],
    eval_inv_list: Sequence[np.ndarray],
    n_classes: int,
    seed: int,
    fallback_prior: np.ndarray,
) -> tuple[list[np.ndarray], float, float]:
    """Fit StandardScaler + MLPClassifier(128, 64) with exact early_stopping guard."""
    y_m, _, trained_classes = remap_fold_labels(y_fit_u, None)
    n_unique = int(X_fit_u.shape[0])
    n_trained = int(trained_classes.size)

    if n_trained <= 1:
        out = []
        for inv in eval_inv_list:
            arr = np.zeros((inv.shape[0], int(n_classes)), dtype=np.float64)
            if inv.shape[0] > 0 and n_trained == 1:
                arr[:, int(trained_classes[0])] = 1.0
            out.append(arr)
        return out, 0.0, 0.0

    cls_counts = np.bincount(y_m, minlength=n_trained)
    min_class_count = int(cls_counts.min()) if cls_counts.size > 0 else 0
    use_es = (
        (n_unique >= 20)
        and (min_class_count >= 2)
        and (int(np.floor(n_unique * 0.1)) >= n_trained)
    )
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(128, 64),
            batch_size=min(128, max(16, n_unique)),
            learning_rate_init=2e-3,
            early_stopping=use_es,
            validation_fraction=0.1,
            n_iter_no_change=8,
            max_iter=80,
            random_state=int(seed),
        ),
    )
    return _fit_predict_estimator_u(
        mlp, X_fit_u, y_fit_u, X_eval_u_list, eval_inv_list, n_classes, fallback_prior, sample_weight=None,
    )


def _fit_predict_knn_cos_u(
    P_tr_u: np.ndarray,
    y_tr_u: np.ndarray,
    P_eval_u_list: Sequence[np.ndarray],
    eval_inv_list: Sequence[np.ndarray],
    n_classes: int,
    n_jobs: int,
    fallback_prior: np.ndarray,
) -> tuple[list[np.ndarray], float, float]:
    """Fit Cosine kNN (k=min(7, n_nz)) on non-zero TF-IDF permission columns."""
    t0 = time.perf_counter()
    if P_tr_u.shape[1] == 0:
        fit_sec = time.perf_counter() - t0
        out = [
            np.broadcast_to(fallback_prior[None, :], (inv.shape[0], int(n_classes))).copy()
            for inv in eval_inv_list
        ]
        return out, fit_sec, 0.0

    tr_norms = np.linalg.norm(P_tr_u, axis=1)
    nz_tr = tr_norms > 0.0
    P_nz = P_tr_u[nz_tr]
    y_nz = y_tr_u[nz_tr]
    n_nz = int(P_nz.shape[0])

    if n_nz == 0:
        fit_sec = time.perf_counter() - t0
        out = [
            np.broadcast_to(fallback_prior[None, :], (inv.shape[0], int(n_classes))).copy()
            for inv in eval_inv_list
        ]
        return out, fit_sec, 0.0

    y_m, _, trained_classes = remap_fold_labels(y_nz, None)
    if trained_classes.size == 1:
        fit_sec = time.perf_counter() - t0
        out = []
        for inv in eval_inv_list:
            arr = np.zeros((inv.shape[0], int(n_classes)), dtype=np.float64)
            if inv.shape[0] > 0:
                arr[:, int(trained_classes[0])] = 1.0
            out.append(arr)
        return out, fit_sec, 0.0

    knn = KNeighborsClassifier(n_neighbors=min(7, n_nz), metric="cosine", weights="distance", n_jobs=n_jobs)
    knn.fit(P_nz, y_m)
    fit_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    out_probs: list[np.ndarray] = []
    for P_ev_u, inv in zip(P_eval_u_list, eval_inv_list):
        if P_ev_u.shape[0] == 0 or inv.shape[0] == 0:
            out_probs.append(np.empty((0, int(n_classes)), dtype=np.float64))
            continue
        p_u_full = np.broadcast_to(fallback_prior[None, :], (P_ev_u.shape[0], int(n_classes))).copy()
        ev_norms = np.linalg.norm(P_ev_u, axis=1)
        nz_ev = ev_norms > 0.0
        if np.any(nz_ev):
            p_nz = knn.predict_proba(P_ev_u[nz_ev])
            p_u_full[nz_ev] = pad_and_normalize_proba(
                p_nz, trained_classes, n_classes, fallback_prior=fallback_prior, normalize=True,
            )
        out_probs.append(p_u_full[inv])
    pred_sec = time.perf_counter() - t1
    return out_probs, fit_sec, pred_sec


def _gbdt_n_jobs(n_jobs: int) -> int:
    """Avoid hyperthread spinlock contention in LightGBM/XGBoost when n_jobs=-1."""
    if int(n_jobs) == -1:
        return max(1, (os.cpu_count() or 2) // 2)
    return int(n_jobs)


def _make_lgb_clf(cfg: dict[str, Any], seed: int, n_jobs: int) -> lgb.LGBMClassifier:
    use_cfg = dict(cfg)
    use_cfg.setdefault("max_bin", 63)
    return lgb.LGBMClassifier(**use_cfg, random_state=int(seed), n_jobs=_gbdt_n_jobs(n_jobs), verbose=-1)


def _make_xgb_clf(cfg: dict[str, Any], seed: int, n_jobs: int) -> xgb.XGBClassifier:
    use_cfg = dict(cfg)
    use_cfg.setdefault("tree_method", "hist")
    use_cfg.setdefault("max_bin", 64)
    use_cfg.setdefault("eval_metric", "mlogloss")
    return xgb.XGBClassifier(**use_cfg, random_state=int(seed), n_jobs=_gbdt_n_jobs(n_jobs))


# ---------------------------------------------------------------------------
# Simplex Stacking & Expanding-CV Tuning (Strictly on <=2016 or tr_idx)
# ---------------------------------------------------------------------------

def _apply_member_temps_and_weights(
    member_probs: Sequence[np.ndarray],
    temps: Sequence[float],
    weights: Sequence[float],
) -> np.ndarray:
    """Combine member probability matrices with per-member LS temperature scaling and simplex weights."""
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr = np.maximum(w_arr, 0.0)
    w_sum = float(w_arr.sum())
    w_arr = w_arr / w_sum if w_sum > 0.0 else np.full(len(member_probs), 1.0 / len(member_probs))

    if member_probs[0].shape[0] == 0:
        return np.empty_like(member_probs[0], dtype=np.float64)

    out = np.zeros_like(member_probs[0], dtype=np.float64)
    for m_idx, (p_m, t_m) in enumerate(zip(member_probs, temps)):
        if w_arr[m_idx] <= 0.0:
            continue
        p_cal = apply_ls_temperature_scaling(p_m, float(t_m), eps=1e-3)
        out += w_arr[m_idx] * p_cal

    n_cls = out.shape[1]
    return pad_and_normalize_proba(out, np.arange(n_cls, dtype=np.intp), n_cls, normalize=True)


def _fit_simplex_stacking(
    oof_member_probs: Sequence[np.ndarray],
    y_oof: np.ndarray,
    n_classes: int,
    seed: int,
) -> tuple[list[float], list[float]]:
    """Fit per-member T_m and simplex stacking weights w on OOF predictions."""
    n_members = len(oof_member_probs)
    if y_oof.size == 0:
        return [1.0] * n_members, [1.0 / n_members] * n_members

    temps = [
        fit_ls_temperature_scaling(p_m, y_oof, eps=1e-3, bounds=(0.5, 5.0))
        for p_m in oof_member_probs
    ]
    cal_probs = [apply_ls_temperature_scaling(p_m, t_m, eps=1e-3) for p_m, t_m in zip(oof_member_probs, temps)]
    pres = np.unique(y_oof).astype(np.int64)
    rows = np.arange(y_oof.size, dtype=np.intp)
    uniform_w = np.full(n_members, 1.0 / n_members, dtype=np.float64)

    def _objective(w: np.ndarray) -> float:
        blend = np.zeros((y_oof.size, n_classes), dtype=np.float64)
        for j in range(n_members):
            blend += w[j] * cal_probs[j]
        y_pred = blend.argmax(axis=1)
        _, _, _, mf1_present, _ = point_metrics(y_oof, y_pred, n_classes, pres)
        nll = float(-np.mean(np.log(np.clip(blend[rows, y_oof], 1e-12, 1.0))))
        reg = 0.02 * float(np.sum((w - uniform_w) ** 2))
        return 0.5 * (mf1_present / 100.0) - 0.5 * nll - reg

    rng = np.random.default_rng(int(seed))
    candidates: list[np.ndarray] = [uniform_w.copy()]
    for j in range(n_members):
        oh = np.zeros(n_members, dtype=np.float64)
        oh[j] = 1.0
        candidates.append(oh)
        candidates.append(0.5 * uniform_w + 0.5 * oh)
    for alpha in (0.5, 1.0, 2.5):
        draws = rng.dirichlet(np.full(n_members, alpha), size=80)
        candidates.extend(draws)

    best_w = uniform_w.copy()
    best_obj = _objective(best_w)
    for cand in candidates:
        obj = _objective(cand)
        if obj > best_obj:
            best_obj = obj
            best_w = cand.copy()

    # Coordinate simplex refinement
    for step in (0.20, 0.08, 0.03):
        improved = True
        while improved:
            improved = False
            for i in range(n_members):
                for j in range(n_members):
                    if i == j or best_w[j] <= 1e-9:
                        continue
                    delta = min(step, float(best_w[j]))
                    trial = best_w.copy()
                    trial[i] += delta
                    trial[j] -= delta
                    trial /= float(trial.sum())
                    obj = _objective(trial)
                    if obj > best_obj + 1e-7:
                        best_obj = obj
                        best_w = trial
                        improved = True

    return [float(t) for t in temps], [float(x) for x in best_w]


def _get_safe_temporal_cv_splits(
    years_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return non-empty <=2016 expanding CV splits, with small-fixture fallback and real-data guard."""
    raw_splits = get_expanding_temporal_splits(years_tr)
    valid_splits = [(tr, va) for tr, va in raw_splits if len(tr) > 0 and len(va) > 0]
    if valid_splits:
        return valid_splits

    if len(years_tr) >= 1000:
        raise ValueError("All <=2016 expanding CV folds are empty on full-scale dataset.")

    warnings.warn(
        "All expanding temporal CV folds are empty on small fixture; falling back to 2-fold StratifiedKFold.",
        RuntimeWarning,
    )
    _, counts = np.unique(y_tr, return_counts=True)
    if counts.size > 0 and int(counts.min()) >= 2:
        skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=int(seed))
        return [(tr, va) for tr, va in skf.split(np.zeros((len(y_tr), 1)), y_tr)]
    mid = max(1, len(y_tr) // 2)
    return [(np.arange(mid), np.arange(mid, len(y_tr)))]


def _prepare_cv_fold_views(
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    perm_cols: Sequence[str],
    *,
    need_tfidf: bool = True,
    need_rich: bool = True,
) -> list[dict[str, Any]]:
    """Precompute leak-free per-fold feature transforms strictly on tr_idx only."""
    folds: list[dict[str, Any]] = []
    for tr_idx, val_idx in splits:
        X_f_raw = X_tr_base[tr_idx]
        y_f = y_tr[tr_idx]
        yr_f = years_tr[tr_idx]
        X_val_raw = X_tr_base[val_idx]
        y_val = y_tr[val_idx]

        X_val_u_raw, val_inv = dedup_rows_with_inverse(X_val_raw)
        tr_views, [val_u_views], _ = _transform_views_for_split(
            X_f_raw, [X_val_u_raw], perm_cols, need_tfidf=need_tfidf, need_rich=need_rich, need_groups=False,
        )
        folds.append({
            "tr_idx": tr_idx,
            "val_idx": val_idx,
            "y_f": y_f,
            "yr_f": yr_f,
            "y_val": y_val,
            "val_inv": val_inv,
            "tr_views": tr_views,
            "val_u_views": val_u_views,
        })
    return folds


def _tune_gbdt_on_folds(
    model_kind: str,
    grid: list[dict[str, Any]],
    folds: list[dict[str, Any]],
    n_classes: int,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Tune LightGBM (unweighted unique) or XGBoost (p05) on pre-transformed leak-free CV folds."""
    best_cfg = dict(grid[0])
    best_score = (-float("inf"), -float("inf"))

    fold_prepped: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for fd in folds:
        X_rich_f = fd["tr_views"]["rich_182"]
        y_f = fd["y_f"]
        prior_f, _ = _class_prior_and_counts(y_f, n_classes)
        weight_power = 0.0 if model_kind == "lgb" else 0.5
        normalize_w = False if model_kind == "lgb" else True
        X_u, y_u, w_u = collapse_exact_xy(X_rich_f, y_f, weight_power=weight_power, normalize_weights=normalize_w)
        sw = None if model_kind == "lgb" else w_u
        fold_prepped.append((X_u, y_u, sw, fd["val_u_views"]["rich_182"], fd["val_inv"], fd["y_val"], prior_f))

    for cfg_i, cfg in enumerate(grid, start=1):
        t_cfg = time.perf_counter()
        mf1_list: list[float] = []
        nll_list: list[float] = []
        for X_u, y_u, sw, X_val_u, val_inv, y_val, prior_f in fold_prepped:
            clf = _make_lgb_clf(cfg, seed, n_jobs) if model_kind == "lgb" else _make_xgb_clf(cfg, seed, n_jobs)
            [p_val], _, _ = _fit_predict_estimator_u(
                clf, X_u, y_u, [X_val_u], [val_inv], n_classes, prior_f, sample_weight=sw,
            )
            pres = np.unique(y_val)
            _, _, _, mf1, _ = point_metrics(y_val, p_val.argmax(axis=1), n_classes, pres)
            nll = calibration_metrics(p_val, y_val)["nll"]
            mf1_list.append(mf1)
            nll_list.append(nll)
        score = (float(np.mean(mf1_list)), -float(np.mean(nll_list)))
        print(
            f"  [tune {model_kind} {cfg_i}/{len(grid)}] mf1={score[0]:.2f}% nll={-score[1]:.4f} ({time.perf_counter()-t_cfg:.1f}s)",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_cfg = dict(cfg)

    return best_cfg


def _collect_oof_ensemble_predictions(
    folds: list[dict[str, Any]],
    lgb_cfg: dict[str, Any],
    xgb_cfg: dict[str, Any],
    n_classes: int,
    seed: int,
    n_jobs: int,
    half_life: float | None = None,
    reusable_unweighted_oof: dict[str, np.ndarray] | None = None,
    fast_rank_trees: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Run all 7 ensemble members across leak-free CV folds and return stacked OOF probs + labels + indices."""
    n_trees_forest = 200 if fast_rank_trees else 500
    lgb_use = {**lgb_cfg, "n_estimators": min(int(lgb_cfg.get("n_estimators", 200)), 100)} if fast_rank_trees else lgb_cfg
    xgb_use = {**xgb_cfg, "n_estimators": min(int(xgb_cfg.get("n_estimators", 150)), 80)} if fast_rank_trees else xgb_cfg
    oof_chunks: dict[str, list[np.ndarray]] = {m: [] for m in ENSEMBLE_MEMBERS}
    y_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []

    reuse_raw = reusable_unweighted_oof is not None and "ET500_raw_172" in reusable_unweighted_oof
    reuse_mlp = reusable_unweighted_oof is not None and "MLP_rich182_u" in reusable_unweighted_oof
    reuse_knn = reusable_unweighted_oof is not None and "KNN7_cos_tfidf_u" in reusable_unweighted_oof

    for fd in folds:
        y_f = fd["y_f"]
        yr_f = fd["yr_f"]
        val_inv = fd["val_inv"]
        prior_f, _ = _class_prior_and_counts(y_f, n_classes)

        raw_col = None if reuse_raw else _collapse_view_weights(fd["tr_views"]["raw_172"], y_f)
        tf_col = _collapse_view_weights(fd["tr_views"]["tfidf_172"], y_f, years=yr_f, half_life=half_life)
        rich_col = _collapse_view_weights(fd["tr_views"]["rich_182"], y_f, years=yr_f, half_life=half_life)

        n_num = min(N_NUMERIC, fd["tr_views"]["tfidf_172"].shape[1])

        # 1. ET500_raw_172
        if not reuse_raw and raw_col is not None:
            X_u, y_u, w_u = raw_col["p1"]
            [p], _, _ = _fit_predict_estimator_u(
                ExtraTreesClassifier(n_estimators=n_trees_forest, random_state=seed, n_jobs=n_jobs),
                X_u, y_u, [fd["val_u_views"]["raw_172"]], [val_inv], n_classes, prior_f, sample_weight=w_u,
            )
            oof_chunks["ET500_raw_172"].append(p)

        # 2. ET500_rich182
        key_et_rich = "rec_sum" if half_life is not None else "p1"
        X_u, y_u, w_u = rich_col[key_et_rich]
        [p], _, _ = _fit_predict_estimator_u(
            ExtraTreesClassifier(n_estimators=n_trees_forest, random_state=seed, n_jobs=n_jobs),
            X_u, y_u, [fd["val_u_views"]["rich_182"]], [val_inv], n_classes, prior_f, sample_weight=w_u,
        )
        oof_chunks["ET500_rich182"].append(p)

        # 3. RF500_tfidf_u
        key_rf_tf = "rec_mean_u" if half_life is not None else "u"
        X_u, y_u, w_u = tf_col[key_rf_tf]
        [p], _, _ = _fit_predict_estimator_u(
            RandomForestClassifier(n_estimators=n_trees_forest, random_state=seed, n_jobs=n_jobs),
            X_u, y_u, [fd["val_u_views"]["tfidf_172"]], [val_inv], n_classes, prior_f, sample_weight=w_u,
        )
        oof_chunks["RF500_tfidf_u"].append(p)

        # 4. LGB_rich182_u
        key_lgb = "rec_mean_u" if half_life is not None else "u"
        X_u, y_u, w_u = rich_col[key_lgb]
        [p], _, _ = _fit_predict_estimator_u(
            _make_lgb_clf(lgb_use, seed, n_jobs),
            X_u, y_u, [fd["val_u_views"]["rich_182"]], [val_inv], n_classes, prior_f, sample_weight=w_u,
        )
        oof_chunks["LGB_rich182_u"].append(p)

        # 5. XGB_rich182_b64_p05
        key_xgb = "rec_p05" if half_life is not None else "p05"
        X_u, y_u, w_u = rich_col[key_xgb]
        [p], _, _ = _fit_predict_estimator_u(
            _make_xgb_clf(xgb_use, seed, n_jobs),
            X_u, y_u, [fd["val_u_views"]["rich_182"]], [val_inv], n_classes, prior_f, sample_weight=w_u,
        )
        oof_chunks["XGB_rich182_b64_p05"].append(p)

        # 6. MLP_rich182_u
        if not reuse_mlp:
            X_u, y_u, _ = rich_col["u"]
            [p], _, _ = _fit_predict_mlp_u(
                X_u, y_u, [fd["val_u_views"]["rich_182"]], [val_inv], n_classes, seed, prior_f,
            )
            oof_chunks["MLP_rich182_u"].append(p)

        # 7. KNN7_cos_tfidf_u
        if not reuse_knn:
            X_u, y_u, _ = tf_col["u"]
            [p], _, _ = _fit_predict_knn_cos_u(
                X_u[:, n_num:], y_u, [fd["val_u_views"]["tfidf_172"][:, n_num:]], [val_inv], n_classes, n_jobs, prior_f,
            )
            oof_chunks["KNN7_cos_tfidf_u"].append(p)

        y_chunks.append(fd["y_val"])
        idx_chunks.append(fd["val_idx"])

    oof_by_member: dict[str, np.ndarray] = {}
    for m in ENSEMBLE_MEMBERS:
        if oof_chunks[m]:
            oof_by_member[m] = np.vstack(oof_chunks[m])
        elif reusable_unweighted_oof is not None and m in reusable_unweighted_oof:
            oof_by_member[m] = reusable_unweighted_oof[m]
    return oof_by_member, np.concatenate(y_chunks), np.concatenate(idx_chunks)


def _tune_shift_hyperparams_on_oof_folds(
    oof_fold_probs: list[np.ndarray],
    oof_fold_y: list[np.ndarray],
    fold_p_train: list[np.ndarray],
    fold_n_train: list[np.ndarray],
    fold_c_val: list[np.ndarray],
    n_classes: int,
) -> tuple[dict[str, float], dict[str, float]]:
    """Tune reg_sld_em and rlls_bbse hyperparameters strictly on <=2016 expanding CV OOF folds."""
    sld_grid = [
        {"eps_mix": eps, "prior_strength": ps, "damp": dp}
        for eps in (1e-3, 1e-2)
        for ps in (20.0, 50.0, 100.0)
        for dp in (0.5, 0.7)
    ]
    best_sld = dict(sld_grid[0])
    best_sld_score = -float("inf")
    for cfg in sld_grid:
        scores: list[float] = []
        for p_val, y_val, p_tr, n_tr in zip(oof_fold_probs, oof_fold_y, fold_p_train, fold_n_train):
            p_ad, _ = reg_sld_em(p_val, p_tr, n_tr, **cfg)
            pres = np.unique(y_val)
            acc, kap, _, mf1, _ = point_metrics(y_val, p_ad.argmax(axis=1), n_classes, pres)
            scores.append(0.5 * acc + 0.3 * mf1 + 0.2 * kap)
        sc = float(np.mean(scores))
        if sc > best_sld_score:
            best_sld_score = sc
            best_sld = dict(cfg)

    rlls_grid = [{"reg_lambda": lam} for lam in (1e-4, 1e-3, 1e-2, 5e-2, 2e-1)]
    best_rlls = dict(rlls_grid[0])
    best_rlls_score = -float("inf")
    for cfg in rlls_grid:
        scores = []
        for p_val, y_val, p_tr, n_tr, c_val in zip(oof_fold_probs, oof_fold_y, fold_p_train, fold_n_train, fold_c_val):
            p_ad, _ = rlls_bbse(p_val, c_val, p_tr, n_tr, **cfg)
            pres = np.unique(y_val)
            acc, kap, _, mf1, _ = point_metrics(y_val, p_ad.argmax(axis=1), n_classes, pres)
            scores.append(0.5 * acc + 0.3 * mf1 + 0.2 * kap)
        sc = float(np.mean(scores))
        if sc > best_rlls_score:
            best_rlls_score = sc
            best_rlls = dict(cfg)

    return best_sld, best_rlls


def _build_temporal_tune_cache_key(
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    perm_cols: Sequence[str],
    tune_seed: int,
    regime_tag: str,
) -> str:
    payload = {
        "schema": "v2_tune_v1",
        "regime_tag": regime_tag,
        "x_sha256": hashlib.sha256(np.ascontiguousarray(X_tr_base, dtype=np.float32)).hexdigest(),
        "x_shape": list(X_tr_base.shape),
        "y_sha256": hashlib.sha256(np.ascontiguousarray(y_tr, dtype=np.int64)).hexdigest(),
        "years_sha256": hashlib.sha256(np.ascontiguousarray(years_tr, dtype=np.int64)).hexdigest(),
        "perm_cols_sha256": hashlib.sha256("|".join(perm_cols).encode("utf-8")).hexdigest(),
        "tune_seed": int(tune_seed),
        "versions": {
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "lightgbm": lgb.__version__,
            "xgboost": xgb.__version__,
        },
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _load_or_fit_temporal_artifacts(
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    perm_cols: Sequence[str],
    n_classes: int,
    tune_seed: int,
    n_jobs: int,
    use_cache: bool,
    cache_dir: Path,
    regime_tag: str,
    *,
    preset_lgb_cfg: dict[str, Any] | None = None,
    preset_xgb_cfg: dict[str, Any] | None = None,
    preset_half_life: float | None = None,
    need_cal_2016: bool = True,
) -> dict[str, Any]:
    """Tune hyperparameters, OOF stacking, calibration temps, recency half-life, and C_val once on tune_seed."""
    key = _build_temporal_tune_cache_key(X_tr_base, y_tr, years_tr, perm_cols, tune_seed, regime_tag)
    cache_path = Path(cache_dir) / f"v2_tuned_{key}.json"
    if use_cache and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        data["c_val"] = np.asarray(data["c_val"], dtype=np.float64)
        return data

    splits = _get_safe_temporal_cv_splits(years_tr, y_tr, seed=tune_seed)
    folds = _prepare_cv_fold_views(X_tr_base, y_tr, years_tr, splits, perm_cols, need_tfidf=True, need_rich=True)

    # 1. Tune LGB and XGB on <=2016 expanding CV (compact grids, promoted to full n_estimators)
    if preset_lgb_cfg is not None:
        lgb_cfg = dict(preset_lgb_cfg)
    else:
        lgb_grid = [
            {"n_estimators": 120, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20, "colsample_bytree": 0.7, "max_bin": 63},
            {"n_estimators": 120, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20, "colsample_bytree": 0.7, "max_bin": 63},
            {"n_estimators": 120, "learning_rate": 0.04, "num_leaves": 15, "min_child_samples": 10, "colsample_bytree": 0.8, "max_bin": 63},
            {"n_estimators": 120, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 10, "colsample_bytree": 0.8, "max_bin": 63},
        ]
        lgb_cfg = _tune_gbdt_on_folds("lgb", lgb_grid, folds, n_classes, tune_seed, n_jobs)
        lgb_cfg["n_estimators"] = 200
        print(f"  [art:{regime_tag}] selected lgb_cfg={lgb_cfg}", flush=True)

    if preset_xgb_cfg is not None:
        xgb_cfg = dict(preset_xgb_cfg)
    else:
        xgb_grid = [
            {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 4, "min_child_weight": 3, "colsample_bytree": 0.7, "subsample": 0.8},
            {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 6, "min_child_weight": 1, "colsample_bytree": 0.8, "subsample": 0.8},
            {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 4, "min_child_weight": 5, "colsample_bytree": 0.7, "subsample": 0.8},
            {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 6, "min_child_weight": 3, "colsample_bytree": 0.8, "subsample": 0.8},
        ]
        xgb_cfg = _tune_gbdt_on_folds("xgb", xgb_grid, folds, n_classes, tune_seed, n_jobs)
        xgb_cfg["n_estimators"] = 120
        print(f"  [art:{regime_tag}] selected xgb_cfg={xgb_cfg}", flush=True)

    # 2. Expanding-CV OOF for all 7 ensemble members (standard)
    print(f"  [art:{regime_tag}] collecting OOF for {len(ENSEMBLE_MEMBERS)} members x {len(folds)} folds...", flush=True)
    t_oof = time.perf_counter()
    oof_members, y_oof, _ = _collect_oof_ensemble_predictions(
        folds, lgb_cfg, xgb_cfg, n_classes, tune_seed, n_jobs, half_life=None,
    )
    print(f"  [art:{regime_tag}] OOF done ({time.perf_counter()-t_oof:.1f}s)", flush=True)
    oof_list = [oof_members[m] for m in ENSEMBLE_MEMBERS]
    member_temps, stack_weights = _fit_simplex_stacking(oof_list, y_oof, n_classes, tune_seed)

    # Calibrated OOF probs of DriftStack_v2_expcv (prior-anchored to avoid rare-class uniform inflation)
    p_train_full, _ = _class_prior_and_counts(y_tr, n_classes)
    oof_stack_raw = _apply_member_temps_and_weights(oof_list, member_temps, stack_weights)
    stack_expcv_temp = fit_ls_temperature_scaling(
        oof_stack_raw, y_oof, eps=1e-3, prior=p_train_full, bounds=(0.5, 5.0),
    )
    oof_stack_cal = apply_ls_temperature_scaling(oof_stack_raw, stack_expcv_temp, eps=1e-3, prior=p_train_full)
    print(f"  [art:{regime_tag}] stack_weights={dict(zip(ENSEMBLE_MEMBERS, [round(x, 3) for x in stack_weights]))}", flush=True)

    # Per-fold OOF slices for Track 2 tuning & joint C_val
    c_val = _build_joint_confusion_matrix(y_oof, oof_stack_cal, p_train_full, n_classes)

    fold_p_val: list[np.ndarray] = []
    fold_y_val: list[np.ndarray] = []
    fold_p_tr: list[np.ndarray] = []
    fold_n_tr: list[np.ndarray] = []
    fold_c_val: list[np.ndarray] = []
    cursor = 0
    for fd in folds:
        n_v = int(fd["y_val"].size)
        p_v = oof_stack_cal[cursor : cursor + n_v]
        y_v = fd["y_val"]
        cursor += n_v
        p_f, n_f = _class_prior_and_counts(fd["y_f"], n_classes)
        if len(folds) >= 2:
            other_mask = np.ones(y_oof.size, dtype=bool)
            other_mask[cursor - n_v : cursor] = False
            c_f = _build_joint_confusion_matrix(y_oof[other_mask], oof_stack_cal[other_mask], p_f, n_classes)
        else:
            c_f = _build_joint_confusion_matrix(y_v, p_v, p_f, n_classes)
        fold_p_val.append(p_v)
        fold_y_val.append(y_v)
        fold_p_tr.append(p_f)
        fold_n_tr.append(n_f)
        fold_c_val.append(c_f)

    sld_cfg, rlls_cfg = _tune_shift_hyperparams_on_oof_folds(
        fold_p_val, fold_y_val, fold_p_tr, fold_n_tr, fold_c_val, n_classes,
    )

    # 3. Recency half-life selection on <=2016 expanding CV (reuse unweighted member OOFs)
    hl_candidates = (float(preset_half_life),) if preset_half_life is not None else (1.0, 2.0, 4.0)
    best_hl = float(hl_candidates[0])
    best_hl_score = (-float("inf"), -float("inf"))
    best_rec_temps = list(member_temps)
    best_rec_weights = list(stack_weights)
    pres_oof = np.unique(y_oof)
    for hl in hl_candidates:
        t_hl = time.perf_counter()
        rec_oof, y_rec_oof, _ = _collect_oof_ensemble_predictions(
            folds, lgb_cfg, xgb_cfg, n_classes, tune_seed, n_jobs,
            half_life=hl, reusable_unweighted_oof=oof_members, fast_rank_trees=True,
        )
        rec_list = [rec_oof[m] for m in ENSEMBLE_MEMBERS]
        t_rec, w_rec = _fit_simplex_stacking(rec_list, y_rec_oof, n_classes, tune_seed)
        p_rec_stack = _apply_member_temps_and_weights(rec_list, t_rec, w_rec)
        _, _, _, mf1_r, _ = point_metrics(y_rec_oof, p_rec_stack.argmax(axis=1), n_classes, pres_oof)
        nll_r = calibration_metrics(p_rec_stack, y_rec_oof)["nll"]
        sc = (mf1_r, -nll_r)
        print(f"  [art:{regime_tag}] half_life={hl} mf1={mf1_r:.2f}% nll={nll_r:.4f} ({time.perf_counter()-t_hl:.1f}s)", flush=True)
        if sc > best_hl_score:
            best_hl_score = sc
            best_hl = float(hl)
            best_rec_temps = t_rec
            best_rec_weights = w_rec

    expcv_temps = {
        m: float(member_temps[ENSEMBLE_MEMBERS.index(m)])
        for m in CAL_MODELS
        if m in ENSEMBLE_MEMBERS
    }
    expcv_temps["DriftStack_v2_expcv"] = float(stack_expcv_temp)

    # 4. 2016 holdout temperatures (LS_TempScale_2016 + Unbounded_TS_2016)
    if need_cal_2016:
        le2015_mask = years_tr <= (CUTOFF_YEAR - 1)
        y2016_mask = years_tr == CUTOFF_YEAR
        if not le2015_mask.any() or not y2016_mask.any():
            sss_cal = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=tune_seed)
            cal_tr_idx, cal_val_idx = next(sss_cal.split(X_tr_base, y_tr))
        else:
            cal_tr_idx = np.flatnonzero(le2015_mask)
            cal_val_idx = np.flatnonzero(y2016_mask)

        X_cal_val_u, cal_val_inv = dedup_rows_with_inverse(X_tr_base[cal_val_idx])
        cal_tr_views, [cal_val_u_views], _ = _transform_views_for_split(
            X_tr_base[cal_tr_idx], [X_cal_val_u], perm_cols, need_tfidf=True, need_rich=True, need_groups=False,
        )
        y_cal_tr = y_tr[cal_tr_idx]
        y_cal_val = y_tr[cal_val_idx]
        prior_cal, _ = _class_prior_and_counts(y_cal_tr, n_classes)

        cal_raw_col = _collapse_view_weights(cal_tr_views["raw_172"], y_cal_tr)
        cal_tf_col = _collapse_view_weights(cal_tr_views["tfidf_172"], y_cal_tr)
        cal_rich_col = _collapse_view_weights(cal_tr_views["rich_182"], y_cal_tr)

        p_2016_map: dict[str, np.ndarray] = {}
        X_u, y_u, w_u = cal_raw_col["p1"]
        [p_2016_map["ET500_raw_172"]], _, _ = _fit_predict_estimator_u(
            ExtraTreesClassifier(n_estimators=500, random_state=tune_seed, n_jobs=n_jobs),
            X_u, y_u, [cal_val_u_views["raw_172"]], [cal_val_inv], n_classes, prior_cal, sample_weight=w_u,
        )
        X_u, y_u, w_u = cal_rich_col["p1"]
        [p_2016_map["ET500_rich182"]], _, _ = _fit_predict_estimator_u(
            ExtraTreesClassifier(n_estimators=500, random_state=tune_seed, n_jobs=n_jobs),
            X_u, y_u, [cal_val_u_views["rich_182"]], [cal_val_inv], n_classes, prior_cal, sample_weight=w_u,
        )
        X_u, y_u, _ = cal_tf_col["u"]
        [p_2016_rf], _, _ = _fit_predict_estimator_u(
            RandomForestClassifier(n_estimators=500, random_state=tune_seed, n_jobs=n_jobs),
            X_u, y_u, [cal_val_u_views["tfidf_172"]], [cal_val_inv], n_classes, prior_cal, sample_weight=None,
        )
        X_u, y_u, _ = cal_rich_col["u"]
        [p_2016_map["LGB_rich182_u"]], _, _ = _fit_predict_estimator_u(
            _make_lgb_clf(lgb_cfg, tune_seed, n_jobs),
            X_u, y_u, [cal_val_u_views["rich_182"]], [cal_val_inv], n_classes, prior_cal, sample_weight=None,
        )
        X_u, y_u, w_u = cal_rich_col["p05"]
        [p_2016_map["XGB_rich182_b64_p05"]], _, _ = _fit_predict_estimator_u(
            _make_xgb_clf(xgb_cfg, tune_seed, n_jobs),
            X_u, y_u, [cal_val_u_views["rich_182"]], [cal_val_inv], n_classes, prior_cal, sample_weight=w_u,
        )
        X_u, y_u, _ = cal_rich_col["u"]
        [p_2016_map["MLP_rich182_u"]], _, _ = _fit_predict_mlp_u(
            X_u, y_u, [cal_val_u_views["rich_182"]], [cal_val_inv], n_classes, tune_seed, prior_cal,
        )
        n_num = min(N_NUMERIC, cal_tr_views["tfidf_172"].shape[1])
        X_u, y_u, _ = cal_tf_col["u"]
        [p_2016_knn], _, _ = _fit_predict_knn_cos_u(
            X_u[:, n_num:], y_u, [cal_val_u_views["tfidf_172"][:, n_num:]], [cal_val_inv], n_classes, n_jobs, prior_cal,
        )
        p_2016_map["DriftStack_v2_expcv"] = _apply_member_temps_and_weights(
            [
                p_2016_map["ET500_raw_172"],
                p_2016_map["ET500_rich182"],
                p_2016_rf,
                p_2016_map["LGB_rich182_u"],
                p_2016_map["XGB_rich182_b64_p05"],
                p_2016_map["MLP_rich182_u"],
                p_2016_knn,
            ],
            member_temps,
            stack_weights,
        )

        ls_temps_2016 = {
            m: fit_ls_temperature_scaling(p_2016_map[m], y_cal_val, eps=1e-3, bounds=(0.5, 5.0))
            for m in CAL_MODELS
        }
        unbounded_temps_2016 = {
            m: fit_ls_temperature_scaling(p_2016_map[m], y_cal_val, eps=0.0, bounds=(0.05, 20.0))
            for m in ("ET500_raw_172", "ET500_rich182")
        }
    else:
        ls_temps_2016 = {m: 1.0 for m in CAL_MODELS}
        unbounded_temps_2016 = {m: 1.0 for m in ("ET500_raw_172", "ET500_rich182")}

    payload: dict[str, Any] = {
        "lgb_cfg": lgb_cfg,
        "xgb_cfg": xgb_cfg,
        "member_temps": member_temps,
        "stack_weights": stack_weights,
        "stack_expcv_temp": float(stack_expcv_temp),
        "best_half_life": best_hl,
        "rec_member_temps": best_rec_temps,
        "rec_stack_weights": best_rec_weights,
        "sld_cfg": sld_cfg,
        "rlls_cfg": rlls_cfg,
        "ls_temps_2016": ls_temps_2016,
        "unbounded_temps_2016": unbounded_temps_2016,
        "expcv_temps": expcv_temps,
        "c_val": c_val.tolist(),
    }
    if use_cache:
        atomic_save_json(cache_path, payload)
    payload["c_val"] = c_val
    return payload


def _fit_oof_random_artifacts(
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    perm_cols: Sequence[str],
    n_classes: int,
    tune_seed: int,
    n_jobs: int,
    lgb_cfg: dict[str, Any],
    xgb_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Fit 3-fold StratifiedKFold OOF stacking weights and C_val strictly inside random tr_idx."""
    _, counts = np.unique(y_tr, return_counts=True)
    min_cnt = int(counts.min()) if counts.size > 0 else 0
    if min_cnt >= 2:
        n_splits = min(3, min_cnt)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(tune_seed))
        splits = [(tr, va) for tr, va in skf.split(np.zeros((len(y_tr), 1)), y_tr)]
    else:
        mid = max(1, len(y_tr) // 2)
        splits = [(np.arange(mid), np.arange(mid, len(y_tr)))]

    folds = _prepare_cv_fold_views(
        X_tr_base, y_tr, np.full(len(y_tr), CUTOFF_YEAR, dtype=np.int64), splits, perm_cols,
        need_tfidf=True, need_rich=True,
    )
    oof_members, y_oof, _ = _collect_oof_ensemble_predictions(
        folds, lgb_cfg, xgb_cfg, n_classes, tune_seed, n_jobs, half_life=None,
    )
    oof_list = [oof_members[m] for m in ENSEMBLE_MEMBERS]
    member_temps, stack_weights = _fit_simplex_stacking(oof_list, y_oof, n_classes, tune_seed)
    oof_stack_raw = _apply_member_temps_and_weights(oof_list, member_temps, stack_weights)
    stack_expcv_temp = fit_ls_temperature_scaling(oof_stack_raw, y_oof, eps=1e-3, bounds=(0.5, 5.0))
    oof_stack_cal = apply_ls_temperature_scaling(oof_stack_raw, stack_expcv_temp, eps=1e-3)
    p_train, _ = _class_prior_and_counts(y_tr, n_classes)
    c_val = _build_joint_confusion_matrix(y_oof, oof_stack_cal, p_train, n_classes)
    return {
        "member_temps": member_temps,
        "stack_weights": stack_weights,
        "stack_expcv_temp": float(stack_expcv_temp),
        "c_val": c_val,
    }


def _calibrate_dedup_oof_sigmoid_cv3(
    estimator: Any,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval_u: np.ndarray,
    eval_inv: np.ndarray,
    n_classes: int,
    seed: int,
    fallback_prior: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Vector-grouped 3-fold OOF sigmoid calibration (`dedup_cv=True`) safe for duplicate/rare classes."""
    if X_eval_u.shape[0] == 0 or eval_inv.shape[0] == 0:
        return np.empty((0, int(n_classes)), dtype=np.float64)

    y_m, _, trained_classes = remap_fold_labels(y_fit, None)
    if trained_classes.size == 1:
        arr = np.zeros((eval_inv.shape[0], int(n_classes)), dtype=np.float64)
        arr[:, int(trained_classes[0])] = 1.0
        return arr

    _, vec_groups = dedup_rows_with_inverse(X_fit)
    # Count distinct vector groups per class to determine valid StratifiedGroupKFold splits
    n_splits_ok = 0
    for k_splits in (3, 2):
        sgkf = StratifiedGroupKFold(n_splits=k_splits, shuffle=True, random_state=int(seed))
        try:
            fold_list = list(sgkf.split(X_fit, y_m, vec_groups))
        except ValueError:
            continue
        valid = all(
            len(tr) > 0 and len(va) > 0 and np.unique(y_m[tr]).size == trained_classes.size
            for tr, va in fold_list
        )
        if valid:
            n_splits_ok = k_splits
            cv_use = fold_list
            break

    if n_splits_ok == 0:
        [probs], _, _ = _fit_predict_estimator_u(
            estimator, X_fit, y_fit, [X_eval_u], [eval_inv], n_classes, fallback_prior, sample_weight=sample_weight,
        )
        return probs

    cal = CalibratedClassifierCV(estimator=clone(estimator), cv=cv_use, method="sigmoid")
    if sample_weight is not None:
        cal.fit(X_fit, y_m, sample_weight=sample_weight)
    else:
        cal.fit(X_fit, y_m)
    cls_map = trained_classes[np.asarray(cal.classes_, dtype=np.intp)]
    p_u = cal.predict_proba(X_eval_u)
    p_u_full = pad_and_normalize_proba(
        p_u, cls_map, n_classes, fallback_prior=fallback_prior, normalize=True,
    )
    return p_u_full[eval_inv]


# ---------------------------------------------------------------------------
# Single-Seed Fit & Predict (Track 1 + Calibration + Track 2)
# ---------------------------------------------------------------------------

def _fit_predict_v2_suite_for_seed(
    X_tr_base: np.ndarray,
    y_tr: np.ndarray,
    years_tr: np.ndarray,
    X_te_base: np.ndarray,
    perm_cols: Sequence[str],
    n_classes: int,
    seed: int,
    n_jobs: int,
    artifacts: dict[str, Any],
    *,
    include_groups: bool = True,
    include_recency: bool = True,
    include_cal_extras: bool = False,
    include_oof_sigmoid: bool = False,
    include_transductive: bool = True,
    te_window_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit Track 1 models (and optionally calibration variants & Track 2 shift models) for one seed."""
    prior_tr, n_train_counts = _class_prior_and_counts(y_tr, n_classes)
    X_te_u_raw, te_inv = dedup_rows_with_inverse(X_te_base)

    tr_views, [te_u_views], tf_secs = _transform_views_for_split(
        X_tr_base, [X_te_u_raw], perm_cols, need_tfidf=True, need_rich=True, need_groups=include_groups,
    )

    hl = float(artifacts["best_half_life"]) if include_recency else None
    raw_col = _collapse_view_weights(tr_views["raw_172"], y_tr)
    tf_col = _collapse_view_weights(tr_views["tfidf_172"], y_tr, years=years_tr, half_life=hl)
    rich_col = _collapse_view_weights(tr_views["rich_182"], y_tr, years=years_tr, half_life=hl)
    grp_col = _collapse_view_weights(tr_views["rich_groups"], y_tr) if include_groups else None

    lgb_cfg = artifacts["lgb_cfg"]
    xgb_cfg = artifacts["xgb_cfg"]
    n_num = min(N_NUMERIC, tr_views["tfidf_172"].shape[1])

    probs: dict[str, np.ndarray] = {}
    timings: dict[str, dict[str, float]] = {}

    def _rec(
        track: str,
        model: str,
        n_collapsed: int,
        n_feat: int,
        tr_s: float,
        fit_s: float,
        pred_s: float,
        ad_s: float = 0.0,
    ) -> None:
        timings[model] = {
            "track": track,
            "n_train_raw": float(X_tr_base.shape[0]),
            "n_train_collapsed": float(n_collapsed),
            "n_test_raw": float(X_te_base.shape[0]),
            "n_test_unique": float(X_te_u_raw.shape[0]),
            "n_features": float(n_feat),
            "transform_sec": float(tr_s),
            "fit_sec": float(fit_s),
            "predict_sec": float(pred_s),
            "adapt_sec": float(ad_s),
            "total_sec": float(tr_s + fit_s + pred_s + ad_s),
        }

    # --- Track 1 Single Models ---
    # 1. ET500_raw_172
    X_u, y_u, w_u = raw_col["p1"]
    et_raw = ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs)
    [p], fs, ps = _fit_predict_estimator_u(et_raw, X_u, y_u, [te_u_views["raw_172"]], [te_inv], n_classes, prior_tr, w_u)
    probs["ET500_raw_172"] = p
    _rec(TRACK_INDUCTIVE, "ET500_raw_172", X_u.shape[0], X_u.shape[1], tf_secs["raw_172"], fs, ps)

    # 2. ET500_tfidf_172
    X_u, y_u, w_u = tf_col["p1"]
    [p], fs, ps = _fit_predict_estimator_u(
        ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
        X_u, y_u, [te_u_views["tfidf_172"]], [te_inv], n_classes, prior_tr, w_u,
    )
    probs["ET500_tfidf_172"] = p
    _rec(TRACK_INDUCTIVE, "ET500_tfidf_172", X_u.shape[0], X_u.shape[1], tf_secs["tfidf_172"], fs, ps)

    # 3. ET500_rich182
    X_u, y_u, w_u = rich_col["p1"]
    et_rich = ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs)
    [p], fs, ps = _fit_predict_estimator_u(et_rich, X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u)
    probs["ET500_rich182"] = p
    _rec(TRACK_INDUCTIVE, "ET500_rich182", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 4. ET500_rich182_p05
    X_u, y_u, w_u = rich_col["p05"]
    [p], fs, ps = _fit_predict_estimator_u(
        ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
        X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u,
    )
    probs["ET500_rich182_p05"] = p
    _rec(TRACK_INDUCTIVE, "ET500_rich182_p05", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 5. ET500_rich_groups (ablation)
    if include_groups and grp_col is not None:
        X_u, y_u, w_u = grp_col["p1"]
        [p], fs, ps = _fit_predict_estimator_u(
            ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
            X_u, y_u, [te_u_views["rich_groups"]], [te_inv], n_classes, prior_tr, w_u,
        )
        probs["ET500_rich_groups"] = p
        _rec(TRACK_INDUCTIVE, "ET500_rich_groups", X_u.shape[0], X_u.shape[1], tf_secs["rich_groups"], fs, ps)

    # 6. RF500_tfidf_u
    X_u, y_u, _ = tf_col["u"]
    [p], fs, ps = _fit_predict_estimator_u(
        RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
        X_u, y_u, [te_u_views["tfidf_172"]], [te_inv], n_classes, prior_tr, None,
    )
    probs["RF500_tfidf_u"] = p
    _rec(TRACK_INDUCTIVE, "RF500_tfidf_u", X_u.shape[0], X_u.shape[1], tf_secs["tfidf_172"], fs, ps)

    # 7. RF500_rich182_p05
    X_u, y_u, w_u = rich_col["p05"]
    [p], fs, ps = _fit_predict_estimator_u(
        RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
        X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u,
    )
    probs["RF500_rich182_p05"] = p
    _rec(TRACK_INDUCTIVE, "RF500_rich182_p05", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 8. LGB_rich182_u
    X_u, y_u, _ = rich_col["u"]
    lgb_clf = _make_lgb_clf(lgb_cfg, seed, n_jobs)
    [p], fs, ps = _fit_predict_estimator_u(lgb_clf, X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, None)
    probs["LGB_rich182_u"] = p
    _rec(TRACK_INDUCTIVE, "LGB_rich182_u", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 9. XGB_rich182_b64_p05
    X_u, y_u, w_u = rich_col["p05"]
    xgb_clf = _make_xgb_clf(xgb_cfg, seed, n_jobs)
    [p], fs, ps = _fit_predict_estimator_u(xgb_clf, X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u)
    probs["XGB_rich182_b64_p05"] = p
    _rec(TRACK_INDUCTIVE, "XGB_rich182_b64_p05", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 10. MLP_rich182_u
    X_u, y_u, _ = rich_col["u"]
    [p], fs, ps = _fit_predict_mlp_u(X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, seed, prior_tr)
    probs["MLP_rich182_u"] = p
    _rec(TRACK_INDUCTIVE, "MLP_rich182_u", X_u.shape[0], X_u.shape[1], tf_secs["rich_182"], fs, ps)

    # 11. KNN7_cos_tfidf_u
    X_u, y_u, _ = tf_col["u"]
    [p], fs, ps = _fit_predict_knn_cos_u(
        X_u[:, n_num:], y_u, [te_u_views["tfidf_172"][:, n_num:]], [te_inv], n_classes, n_jobs, prior_tr,
    )
    probs["KNN7_cos_tfidf_u"] = p
    _rec(TRACK_INDUCTIVE, "KNN7_cos_tfidf_u", X_u.shape[0], max(0, X_u.shape[1] - n_num), tf_secs["tfidf_172"], fs, ps)

    # --- Track 1 Inductive Ensembles ---
    member_probs = [probs[m] for m in ENSEMBLE_MEMBERS]
    sum_m_tr = sum(timings[m]["transform_sec"] for m in ENSEMBLE_MEMBERS)
    sum_m_fit = sum(timings[m]["fit_sec"] for m in ENSEMBLE_MEMBERS)
    sum_m_pred = sum(timings[m]["predict_sec"] for m in ENSEMBLE_MEMBERS)

    # 12. DriftBlend_v2_equal
    t0 = time.perf_counter()
    if X_te_base.shape[0] == 0:
        blend_p = np.empty((0, n_classes), dtype=np.float64)
    else:
        blend_p = pad_and_normalize_proba(
            np.mean(member_probs, axis=0), np.arange(n_classes, dtype=np.intp), n_classes, normalize=True,
        )
    probs["DriftBlend_v2_equal"] = blend_p
    b_pred_s = time.perf_counter() - t0
    _rec(TRACK_INDUCTIVE, "DriftBlend_v2_equal", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + b_pred_s)

    # 13. DriftStack_v2_expcv
    t0 = time.perf_counter()
    stack_p = _apply_member_temps_and_weights(
        member_probs, artifacts["member_temps"], artifacts["stack_weights"],
    )
    probs["DriftStack_v2_expcv"] = stack_p
    s_pred_s = time.perf_counter() - t0
    _rec(TRACK_INDUCTIVE, "DriftStack_v2_expcv", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + s_pred_s)

    # 14. DriftStack_v2_recency_expcv
    if include_recency:
        t0_r = time.perf_counter()
        X_u, y_u, w_u = rich_col["rec_sum"]
        [p_et_r], fs_et_r, ps_et_r = _fit_predict_estimator_u(
            ExtraTreesClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
            X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u,
        )
        X_u, y_u, w_u = tf_col["rec_mean_u"]
        [p_rf_r], fs_rf_r, ps_rf_r = _fit_predict_estimator_u(
            RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
            X_u, y_u, [te_u_views["tfidf_172"]], [te_inv], n_classes, prior_tr, w_u,
        )
        X_u, y_u, w_u = rich_col["rec_mean_u"]
        [p_lgb_r], fs_lgb_r, ps_lgb_r = _fit_predict_estimator_u(
            _make_lgb_clf(lgb_cfg, seed, n_jobs),
            X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u,
        )
        X_u, y_u, w_u = rich_col["rec_p05"]
        [p_xgb_r], fs_xgb_r, ps_xgb_r = _fit_predict_estimator_u(
            _make_xgb_clf(xgb_cfg, seed, n_jobs),
            X_u, y_u, [te_u_views["rich_182"]], [te_inv], n_classes, prior_tr, w_u,
        )
        rec_members = [
            probs["ET500_raw_172"],
            p_et_r,
            p_rf_r,
            p_lgb_r,
            p_xgb_r,
            probs["MLP_rich182_u"],
            probs["KNN7_cos_tfidf_u"],
        ]
        probs["DriftStack_v2_recency_expcv"] = _apply_member_temps_and_weights(
            rec_members, artifacts["rec_member_temps"], artifacts["rec_stack_weights"],
        )
        rec_fit_s = fs_et_r + fs_rf_r + fs_lgb_r + fs_xgb_r + timings["ET500_raw_172"]["fit_sec"] + timings["MLP_rich182_u"]["fit_sec"] + timings["KNN7_cos_tfidf_u"]["fit_sec"]
        rec_pred_s = (time.perf_counter() - t0_r) - (fs_et_r + fs_rf_r + fs_lgb_r + fs_xgb_r) + timings["ET500_raw_172"]["predict_sec"] + timings["MLP_rich182_u"]["predict_sec"] + timings["KNN7_cos_tfidf_u"]["predict_sec"]
        _rec(TRACK_INDUCTIVE, "DriftStack_v2_recency_expcv", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, rec_fit_s, max(0.0, rec_pred_s))

    # --- Optional Calibration Variants (for temporal_le2016) ---
    cal_probs: dict[tuple[str, str], np.ndarray] = {}
    if include_cal_extras:
        ls_temps = artifacts["ls_temps_2016"]
        unb_temps = artifacts["unbounded_temps_2016"]
        expcv_temps = artifacts["expcv_temps"]
        for m in CAL_MODELS:
            cal_probs[(m, "Uncalibrated")] = probs[m]
            cal_probs[(m, "LS_TempScale_2016")] = apply_ls_temperature_scaling(probs[m], ls_temps[m], eps=1e-3)
            cal_probs[(m, "TempScale_ExpCV")] = apply_ls_temperature_scaling(probs[m], expcv_temps[m], eps=1e-3)
            if m in unb_temps:
                cal_probs[(m, "Unbounded_TS_2016")] = apply_ls_temperature_scaling(probs[m], unb_temps[m], eps=0.0)

        # DedupOOF_Sigmoid_CV3 (vector-grouped 3-fold OOF sigmoid)
        if include_oof_sigmoid:
            X_u_raw, y_u_raw, w_u_raw = raw_col["p1"]
            cal_probs[("ET500_raw_172", "DedupOOF_Sigmoid_CV3")] = _calibrate_dedup_oof_sigmoid_cv3(
                et_raw, X_u_raw, y_u_raw, te_u_views["raw_172"], te_inv, n_classes, seed, prior_tr, sample_weight=w_u_raw,
            )
            X_u_r1, y_u_r1, w_u_r1 = rich_col["p1"]
            cal_probs[("ET500_rich182", "DedupOOF_Sigmoid_CV3")] = _calibrate_dedup_oof_sigmoid_cv3(
                et_rich, X_u_r1, y_u_r1, te_u_views["rich_182"], te_inv, n_classes, seed, prior_tr, sample_weight=w_u_r1,
            )
            X_u_ru, y_u_ru, _ = rich_col["u"]
            cal_probs[("LGB_rich182_u", "DedupOOF_Sigmoid_CV3")] = _calibrate_dedup_oof_sigmoid_cv3(
                lgb_clf, X_u_ru, y_u_ru, te_u_views["rich_182"], te_inv, n_classes, seed, prior_tr, sample_weight=None,
            )
            X_u_rp05, y_u_rp05, w_u_rp05 = rich_col["p05"]
            cal_probs[("XGB_rich182_b64_p05", "DedupOOF_Sigmoid_CV3")] = _calibrate_dedup_oof_sigmoid_cv3(
                xgb_clf, X_u_rp05, y_u_rp05, te_u_views["rich_182"], te_inv, n_classes, seed, prior_tr, sample_weight=w_u_rp05,
            )
            cal_probs[("MLP_rich182_u", "DedupOOF_Sigmoid_CV3")] = _calibrate_dedup_oof_sigmoid_cv3(
                make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), batch_size=128, learning_rate_init=2e-3, early_stopping=False, max_iter=60, random_state=seed)),
                X_u_ru, y_u_ru, te_u_views["rich_182"], te_inv, n_classes, seed, prior_tr, sample_weight=None,
            )
            # Calibrated stack via member DedupOOF_Sigmoid_CV3 + learned simplex weights
            X_u_tfu, y_u_tfu, _ = tf_col["u"]
            p_rf_sig = _calibrate_dedup_oof_sigmoid_cv3(
                RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=n_jobs),
                X_u_tfu, y_u_tfu, te_u_views["tfidf_172"], te_inv, n_classes, seed, prior_tr, sample_weight=None,
            )
            stack_sig_members = [
                cal_probs[("ET500_raw_172", "DedupOOF_Sigmoid_CV3")],
                cal_probs[("ET500_rich182", "DedupOOF_Sigmoid_CV3")],
                p_rf_sig,
                cal_probs[("LGB_rich182_u", "DedupOOF_Sigmoid_CV3")],
                cal_probs[("XGB_rich182_b64_p05", "DedupOOF_Sigmoid_CV3")],
                cal_probs[("MLP_rich182_u", "DedupOOF_Sigmoid_CV3")],
                probs["KNN7_cos_tfidf_u"],
            ]
            w_stk = np.asarray(artifacts["stack_weights"], dtype=np.float64)
            w_stk = w_stk / float(w_stk.sum())
            cal_probs[("DriftStack_v2_expcv", "DedupOOF_Sigmoid_CV3")] = pad_and_normalize_proba(
                sum(w_stk[i] * stack_sig_members[i] for i in range(len(ENSEMBLE_MEMBERS))),
                np.arange(n_classes, dtype=np.intp),
                n_classes,
                normalize=True,
            )

    # --- Track 2: Unsupervised Transductive Label-Shift Adaptation (unlabeled X_batch only) ---
    q_hats: dict[str, dict[str, np.ndarray]] = {}
    if include_transductive:
        sld_cfg = artifacts["sld_cfg"]
        rlls_cfg = artifacts["rlls_cfg"]
        c_val = np.asarray(artifacts["c_val"], dtype=np.float64)
        stack_cal_temp = float(artifacts["stack_expcv_temp"])
        stack_base_p = apply_ls_temperature_scaling(
            probs["DriftStack_v2_expcv"], stack_cal_temp, eps=1e-3, prior=prior_tr,
        )
        # Pass raw unflattened ET500_rich182 probabilities: sld_cfg was tuned on
        # DriftStack_v2_expcv OOF probabilities (T≈0.865), so applying ET500_rich182's
        # NLL temperature (T≈1.63–1.93) inflates tiny rare-class p/p_train ratios
        # (e.g., Fjcon) and triggers EM runaway. Matches random regimes (T=1.0).
        et_rich_p = probs["ET500_rich182"]

        # 1. Pooled batch adaptation
        t0 = time.perf_counter()
        p_sld_pool, q_sld_pool = reg_sld_em(stack_base_p, prior_tr, n_train_counts, **sld_cfg)
        ad_s = time.perf_counter() - t0
        probs["DriftStack_v2_RegSLD_pooled"] = p_sld_pool
        q_hats["DriftStack_v2_RegSLD_pooled"] = {"POOLED_2017_2020": q_sld_pool}
        _rec(TRACK_SHIFT, "DriftStack_v2_RegSLD_pooled", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + s_pred_s, ad_s)

        t0 = time.perf_counter()
        p_rlls_pool, q_rlls_pool = rlls_bbse(stack_base_p, c_val, prior_tr, n_train_counts, **rlls_cfg)
        ad_s = time.perf_counter() - t0
        probs["DriftStack_v2_RLLS_pooled"] = p_rlls_pool
        q_hats["DriftStack_v2_RLLS_pooled"] = {"POOLED_2017_2020": q_rlls_pool}
        _rec(TRACK_SHIFT, "DriftStack_v2_RLLS_pooled", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + s_pred_s, ad_s)

        t0 = time.perf_counter()
        p_et_sld, q_et_sld = reg_sld_em(et_rich_p, prior_tr, n_train_counts, **sld_cfg)
        ad_s = time.perf_counter() - t0
        probs["ET500_rich182_RegSLD_pooled"] = p_et_sld
        q_hats["ET500_rich182_RegSLD_pooled"] = {"POOLED_2017_2020": q_et_sld}
        _rec(TRACK_SHIFT, "ET500_rich182_RegSLD_pooled", rich_col["p1"][0].shape[0], tr_views["rich_182"].shape[1], timings["ET500_rich182"]["transform_sec"], timings["ET500_rich182"]["fit_sec"], timings["ET500_rich182"]["predict_sec"], ad_s)

        # 2. Per-window batch adaptation (2017, 2018, 2019-2020 independently)
        if te_window_labels is not None:
            p_sld_pw = stack_base_p.copy()
            p_rlls_pw = stack_base_p.copy()
            q_sld_pw_map: dict[str, np.ndarray] = {}
            q_rlls_pw_map: dict[str, np.ndarray] = {}

            t0_sld = time.perf_counter()
            for wn in AUT_WINDOWS:
                wmask = te_window_labels == wn
                if not np.any(wmask):
                    continue
                p_w, q_w = reg_sld_em(stack_base_p[wmask], prior_tr, n_train_counts, **sld_cfg)
                p_sld_pw[wmask] = p_w
                q_sld_pw_map[wn] = q_w
            ad_sld_pw = time.perf_counter() - t0_sld

            t0_rlls = time.perf_counter()
            for wn in AUT_WINDOWS:
                wmask = te_window_labels == wn
                if not np.any(wmask):
                    continue
                p_w, q_w = rlls_bbse(stack_base_p[wmask], c_val, prior_tr, n_train_counts, **rlls_cfg)
                p_rlls_pw[wmask] = p_w
                q_rlls_pw_map[wn] = q_w
            ad_rlls_pw = time.perf_counter() - t0_rlls

            probs["DriftStack_v2_RegSLD_perwin"] = p_sld_pw
            probs["DriftStack_v2_RLLS_perwin"] = p_rlls_pw
            q_hats["DriftStack_v2_RegSLD_perwin"] = q_sld_pw_map
            q_hats["DriftStack_v2_RLLS_perwin"] = q_rlls_pw_map
            _rec(TRACK_SHIFT, "DriftStack_v2_RegSLD_perwin", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + s_pred_s, ad_sld_pw)
            _rec(TRACK_SHIFT, "DriftStack_v2_RLLS_perwin", rich_col["u"][0].shape[0], tr_views["rich_182"].shape[1], sum_m_tr, sum_m_fit, sum_m_pred + s_pred_s, ad_rlls_pw)

    return {
        "probs": probs,
        "cal_probs": cal_probs,
        "q_hats": q_hats,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Regime Evaluators & Output Builders
# ---------------------------------------------------------------------------

def _make_metrics_record(
    *,
    track: str,
    adaptation_mode: str,
    regime: str,
    window: str,
    model: str,
    n_rows: int,
    n_present_fams: int,
    n_unique_dates: int,
    n_features: int,
    agg: dict[str, float],
    test_maj_acc: float,
    test_maj_ci: np.ndarray,
    train_maj_acc: float,
    train_maj_ci: np.ndarray,
) -> dict[str, Any]:
    return {
        "track": track,
        "adaptation_mode": adaptation_mode,
        "regime": regime,
        "window": window,
        "model": model,
        "n_rows": int(n_rows),
        "n_present_fams": int(n_present_fams),
        "n_unique_dates": int(n_unique_dates),
        "n_features": int(n_features),
        **agg,
        "test_maj_acc": _round_or_nan(test_maj_acc),
        "test_maj_date_ci_lo": _round_or_nan(test_maj_ci[0]),
        "test_maj_date_ci_hi": _round_or_nan(test_maj_ci[1]),
        "train_maj_acc": _round_or_nan(train_maj_acc),
        "train_maj_date_ci_lo": _round_or_nan(train_maj_ci[0]),
        "train_maj_date_ci_hi": _round_or_nan(train_maj_ci[1]),
    }


def _model_track_and_mode(model: str) -> tuple[str, str]:
    if model in TRACK2_POOLED_MODELS:
        return TRACK_SHIFT, ADAPT_POOLED
    if model in TRACK2_PERWIN_MODELS:
        return TRACK_SHIFT, ADAPT_PERWIN
    return TRACK_INDUCTIVE, ADAPT_NONE


def _evaluate_temporal_windows(
    regime_name: str,
    te_df: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    windows_spec: list[str],
    preds_by_model_seed: dict[str, list[np.ndarray]],
    n_features_by_model: dict[str, int],
    boot_offset_base: int,
    per_window_offsets: bool,
) -> list[dict[str, Any]]:
    v2_offsets = CANONICAL_BOOT_OFFSETS["v2"]
    dates_te = te_df["_h_str"].to_numpy()
    train_maj_cls = int(np.bincount(y_tr, minlength=n_classes).argmax())

    mask_map: dict[str, np.ndarray] = {
        "2017": (te_df["_h_window"] == "2017").to_numpy(),
        "2018": (te_df["_h_window"] == "2018").to_numpy(),
        "2019-2020": (te_df["_h_window"] == "2019-2020").to_numpy(),
        "2018_excl_6_15_2018": ((te_df["_h_window"] == "2018") & (te_df["_h_str"] != "6/15/2018")).to_numpy(),
        "POOLED_2017_2020": np.ones(len(te_df), dtype=bool),
        "POOLED_2017_2020_excl_6_15_2018": (te_df["_h_str"] != "6/15/2018").to_numpy(),
        "POOLED_2017_2020_excl_SMSreg": (te_df["MalFamily"] != "SMSreg").to_numpy(),
    }

    rows: list[dict[str, Any]] = []
    model_list = list(preds_by_model_seed.keys())
    n_seeds = len(next(iter(preds_by_model_seed.values())))

    for wn in windows_spec:
        wmask = mask_map[wn]
        if not np.any(wmask):
            continue
        yw = y_te[wmask]
        pres = np.unique(yw).astype(np.int64)
        n_w = int(yw.size)
        boot_offset = v2_offsets.get(wn, boot_offset_base) if per_window_offsets else boot_offset_base
        bw, n_dates_w = build_date_cluster_boot_weights(dates_te[wmask], BOOT_SEED + boot_offset)

        maj_pt = 100.0 * float(np.bincount(yw, minlength=n_classes).max() / n_w)
        tr_maj_pt = 100.0 * float((yw == train_maj_cls).mean())
        preds_win = {
            f"{m}__s{s_i}": preds_by_model_seed[m][s_i][wmask]
            for m in model_list
            for s_i in range(n_seeds)
        }
        dbo, maj_db, tr_maj_db = bootstrap_from_weights(
            yw, preds_win, n_classes, pres, bw, train_maj_cls=train_maj_cls,
        )
        maj_ci = np.percentile(maj_db, [2.5, 97.5])
        tr_maj_ci = np.percentile(tr_maj_db, [2.5, 97.5])

        for m in model_list:
            pts = [point_metrics(yw, preds_by_model_seed[m][s_i][wmask], n_classes, pres) for s_i in range(n_seeds)]
            boot_list = [dbo[f"{m}__s{s_i}"] for s_i in range(n_seeds)]
            track, ad_mode = _model_track_and_mode(m)
            rows.append(
                _make_metrics_record(
                    track=track,
                    adaptation_mode=ad_mode,
                    regime=regime_name,
                    window=wn,
                    model=m,
                    n_rows=n_w,
                    n_present_fams=int(pres.size),
                    n_unique_dates=n_dates_w,
                    n_features=int(n_features_by_model[m]),
                    agg=aggregate_seed_and_boot_metrics(pts, boot_list, round_digits=4),
                    test_maj_acc=maj_pt,
                    test_maj_ci=maj_ci,
                    train_maj_acc=tr_maj_pt,
                    train_maj_ci=tr_maj_ci,
                )
            )
    return rows


def _append_timing_rows(
    timing_records: list[dict[str, Any]],
    regime: str,
    seed: int,
    timings_map: dict[str, dict[str, Any]],
    include_timing: bool,
) -> None:
    for m, tm in timings_map.items():
        timing_records.append({
            "track": tm["track"],
            "regime": regime,
            "seed": int(seed),
            "model": m,
            "n_train_raw": int(tm["n_train_raw"]),
            "n_train_collapsed": int(tm["n_train_collapsed"]),
            "n_test_raw": int(tm["n_test_raw"]),
            "n_test_unique": int(tm["n_test_unique"]),
            "n_features": int(tm["n_features"]),
            "transform_sec": round(tm["transform_sec"], 4) if include_timing else float("nan"),
            "fit_sec": round(tm["fit_sec"], 4) if include_timing else float("nan"),
            "predict_sec": round(tm["predict_sec"], 4) if include_timing else float("nan"),
            "adapt_sec": round(tm["adapt_sec"], 4) if include_timing else float("nan"),
            "total_sec": round(tm["total_sec"], 4) if include_timing else float("nan"),
        })


def _evaluate_random_regime(
    regime_name: str,
    window_name: str,
    df_reg: pd.DataFrame,
    feature_cols: list[str],
    perm_cols: Sequence[str],
    kept_fams: list[str],
    seeds: list[int],
    n_jobs: int,
    boot_offset: int,
    lgb_cfg: dict[str, Any],
    xgb_cfg: dict[str, Any],
    sld_cfg: dict[str, float],
    rlls_cfg: dict[str, float],
    best_half_life: float,
    include_transductive: bool,
    timing_records: list[dict[str, Any]],
    include_timing: bool,
) -> list[dict[str, Any]]:
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    n_classes = len(kept_fams)
    X_all = df_reg[feature_cols].to_numpy(dtype=np.float32)
    y_all = np.array([fam_to_idx[f] for f in df_reg["MalFamily"]], dtype=np.int64)
    years_all = df_reg["_h_year"].to_numpy(dtype=np.int64)
    all_labels = np.arange(n_classes, dtype=np.int64)
    date_mult, date_inv, _ = build_shared_date_cluster_mult(df_reg["_h_str"].to_numpy(), BOOT_SEED + boot_offset)

    model_names = [m for m in TRACK1_MODELS if m != "DriftStack_v2_recency_expcv"]
    if include_transductive:
        model_names.extend(TRACK2_POOLED_MODELS)

    pts_map: dict[str, list[tuple[float, float, float, float, float]]] = {m: [] for m in model_names}
    boot_map: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    feat_map: dict[str, int] = {}
    maj_pts: list[float] = []
    tr_maj_pts: list[float] = []
    maj_boots: list[np.ndarray] = []
    tr_maj_boots: list[np.ndarray] = []
    n_dates_list: list[int] = []
    n_rows_last = 0

    rand_artifacts: dict[str, Any] | None = None

    for _s_i, seed in enumerate(seeds):
        t_s = time.perf_counter()
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=int(seed))
        tr_idx, te_idx = next(sss.split(X_all, y_all))
        X_tr, X_te = X_all[tr_idx], X_all[te_idx]
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]
        yr_tr = years_all[tr_idx]
        n_rows_last = int(y_te.size)
        n_dates_list.append(int(df_reg["_h_str"].iloc[te_idx].nunique()))
        train_maj_cls = int(np.bincount(y_tr, minlength=n_classes).argmax())

        if rand_artifacts is None:
            oof_art = _fit_oof_random_artifacts(
                X_tr, y_tr, perm_cols, n_classes, int(seed), n_jobs, lgb_cfg, xgb_cfg,
            )
            rand_artifacts = {
                "lgb_cfg": lgb_cfg,
                "xgb_cfg": xgb_cfg,
                "member_temps": oof_art["member_temps"],
                "stack_weights": oof_art["stack_weights"],
                "stack_expcv_temp": oof_art["stack_expcv_temp"],
                "best_half_life": best_half_life,
                "rec_member_temps": oof_art["member_temps"],
                "rec_stack_weights": oof_art["stack_weights"],
                "sld_cfg": sld_cfg,
                "rlls_cfg": rlls_cfg,
                "expcv_temps": {"ET500_rich182": 1.0},
                "c_val": oof_art["c_val"],
            }

        res = _fit_predict_v2_suite_for_seed(
            X_tr,
            y_tr,
            yr_tr,
            X_te,
            perm_cols,
            n_classes,
            int(seed),
            n_jobs,
            rand_artifacts,
            include_groups=True,
            include_recency=False,
            include_cal_extras=False,
            include_transductive=include_transductive,
            te_window_labels=None,
        )
        _append_timing_rows(timing_records, regime_name, int(seed), res["timings"], include_timing)

        preds_dict: dict[str, np.ndarray] = {}
        for m in model_names:
            yp = res["probs"][m].argmax(axis=1).astype(np.int64)
            preds_dict[m] = yp
            pts_map[m].append(point_metrics(y_te, yp, n_classes, all_labels))
            feat_map[m] = int(res["timings"][m]["n_features"])

        maj_pts.append(pts_map[model_names[0]][-1][4])
        tr_maj_pts.append(100.0 * float((y_te == train_maj_cls).mean()))
        dbw = date_mult[:, date_inv[te_idx]]
        dbo, dmb, tr_dmb = bootstrap_from_weights(y_te, preds_dict, n_classes, all_labels, dbw, train_maj_cls)
        maj_boots.append(dmb)
        tr_maj_boots.append(tr_dmb)
        for m in model_names:
            boot_map[m].append(dbo[m])
        print(f"  [{regime_name}] seed={seed} done ({time.perf_counter()-t_s:.1f}s)", flush=True)

    maj_ci = np.percentile(np.mean(maj_boots, axis=0), [2.5, 97.5])
    tr_maj_ci = np.percentile(np.mean(tr_maj_boots, axis=0), [2.5, 97.5])
    n_dates_avg = int(round(float(np.mean(n_dates_list))))
    maj_mean = float(np.mean(maj_pts))
    tr_maj_mean = float(np.mean(tr_maj_pts))

    out_rows: list[dict[str, Any]] = []
    for m in model_names:
        track, ad_mode = _model_track_and_mode(m)
        out_rows.append(
            _make_metrics_record(
                track=track,
                adaptation_mode=ad_mode,
                regime=regime_name,
                window=window_name,
                model=m,
                n_rows=n_rows_last,
                n_present_fams=n_classes,
                n_unique_dates=n_dates_avg,
                n_features=feat_map[m],
                agg=aggregate_seed_and_boot_metrics(pts_map[m], boot_map[m], round_digits=4),
                test_maj_acc=maj_mean,
                test_maj_ci=maj_ci,
                train_maj_acc=tr_maj_mean,
                train_maj_ci=tr_maj_ci,
            )
        )
    return out_rows


def _build_cal_rej_aut_df(
    *,
    te_df: pd.DataFrame,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    is_colliding_te: np.ndarray,
    probs_by_model_seed: dict[str, list[np.ndarray]],
    cal_probs_by_key_seed: dict[tuple[str, str], list[np.ndarray]],
    artifacts: dict[str, Any],
    seed_list: list[int],
) -> pd.DataFrame:
    v2_offsets = CANONICAL_BOOT_OFFSETS["v2"]
    dates_te = te_df["_h_str"].to_numpy()
    rows: list[dict[str, Any]] = []

    def _base_row(**kwargs: Any) -> dict[str, Any]:
        rec = {c: np.nan for c in CAL_REJ_AUT_COLS}
        rec.update(kwargs)
        return rec

    # 1. Calibration rows
    cal_windows = [
        ("2017", (te_df["_h_window"] == "2017").to_numpy()),
        ("2018", (te_df["_h_window"] == "2018").to_numpy()),
        ("2019-2020", (te_df["_h_window"] == "2019-2020").to_numpy()),
        ("POOLED_2017_2020", np.ones(len(te_df), dtype=bool)),
    ]
    for mname in CAL_MODELS:
        cal_names = ["Uncalibrated", "LS_TempScale_2016", "TempScale_ExpCV", "DedupOOF_Sigmoid_CV3"]
        if mname in ("ET500_raw_172", "ET500_rich182"):
            cal_names.append("Unbounded_TS_2016")
        for cal_name in cal_names:
            p_list = cal_probs_by_key_seed[(mname, cal_name)]
            if cal_name == "LS_TempScale_2016":
                t_val = float(artifacts["ls_temps_2016"][mname])
            elif cal_name == "TempScale_ExpCV":
                t_val = float(artifacts["expcv_temps"][mname])
            elif cal_name == "Unbounded_TS_2016":
                t_val = float(artifacts["unbounded_temps_2016"][mname])
            else:
                t_val = float("nan")
            for wn, wmask in cal_windows:
                if not np.any(wmask):
                    continue
                yw = y_te[wmask]
                cm_list = [calibration_metrics(p[wmask], yw) for p in p_list]
                rows.append(
                    _base_row(
                        record_type="calibration",
                        track=TRACK_INDUCTIVE,
                        model=mname,
                        calibration=cal_name,
                        window=wn,
                        n_rows=int(wmask.sum()),
                        nll=round(float(np.mean([c["nll"] for c in cm_list])), 6),
                        brier=round(float(np.mean([c["brier"] for c in cm_list])), 6),
                        ece=round(float(np.mean([c["ece"] for c in cm_list])), 6),
                        temperature=round(t_val, 4) if np.isfinite(t_val) else np.nan,
                    )
                )

    # 2. Selective prediction / rejection rows (max_prob and neg_entropy)
    rej_windows = [
        ("POOLED_2017_2020", np.ones(len(te_df), dtype=bool)),
        ("POOLED_2017_2020_excl_SMSreg", (te_df["MalFamily"] != "SMSreg").to_numpy()),
    ]
    for mname, cal_name in REJ_SPECS:
        p_list = cal_probs_by_key_seed[(mname, cal_name)]
        for score_kind in ("max_prob", "neg_entropy"):
            for wn, wmask in rej_windows:
                if not np.any(wmask):
                    continue
                yw = y_te[wmask]
                coll_w = is_colliding_te[wmask]
                rc_runs = [
                    compute_selective_metrics(p[wmask], yw, score_kind=score_kind, is_colliding_mask=coll_w)
                    for p in p_list
                ]
                aurc_mean = float(np.mean([r["aurc"] for r in rc_runs]))
                eaurc_mean = float(np.mean([r["e_aurc"] for r in rc_runs]))

                for idx_t, _ in enumerate(DEFAULT_TAUS):
                    items = [r["tau_rows"][idx_t] for r in rc_runs]
                    rows.append(
                        _base_row(
                            record_type="rejection",
                            track=TRACK_INDUCTIVE,
                            model=mname,
                            calibration=cal_name,
                            score_kind=score_kind,
                            window=wn,
                            n_rows=int(wmask.sum()),
                            threshold_kind="tau",
                            tau=items[0]["tau"],
                            target_coverage=np.nan,
                            coverage=round(float(np.mean([x["coverage"] for x in items])), 6),
                            n_retained=int(round(float(np.mean([x["n_retained"] for x in items])))),
                            retained_acc=_round_or_nan(_safe_nanmean([x["retained_acc"] for x in items]), 4),
                            retained_mf1_present=_round_or_nan(_safe_nanmean([x["retained_mf1_present"] for x in items]), 4),
                            colliding_acc=_round_or_nan(_safe_nanmean([x["colliding_acc"] for x in items]), 4),
                            unseen_acc=_round_or_nan(_safe_nanmean([x["unseen_acc"] for x in items]), 4),
                            n_colliding_retained=int(round(float(np.mean([x["n_colliding_retained"] for x in items])))),
                            n_unseen_retained=int(round(float(np.mean([x["n_unseen_retained"] for x in items])))),
                            aurc=round(aurc_mean, 6),
                            e_aurc=round(eaurc_mean, 6),
                        )
                    )
                for idx_c, _ in enumerate(DEFAULT_COVERAGES):
                    items = [r["coverage_rows"][idx_c] for r in rc_runs]
                    rows.append(
                        _base_row(
                            record_type="rejection",
                            track=TRACK_INDUCTIVE,
                            model=mname,
                            calibration=cal_name,
                            score_kind=score_kind,
                            window=wn,
                            n_rows=int(wmask.sum()),
                            threshold_kind="coverage_target",
                            tau=round(float(np.mean([x["tau"] for x in items])), 6),
                            target_coverage=items[0]["target_coverage"],
                            coverage=round(float(np.mean([x["coverage"] for x in items])), 6),
                            n_retained=int(round(float(np.mean([x["n_retained"] for x in items])))),
                            retained_acc=_round_or_nan(_safe_nanmean([x["retained_acc"] for x in items]), 4),
                            retained_mf1_present=_round_or_nan(_safe_nanmean([x["retained_mf1_present"] for x in items]), 4),
                            colliding_acc=_round_or_nan(_safe_nanmean([x["colliding_acc"] for x in items]), 4),
                            unseen_acc=_round_or_nan(_safe_nanmean([x["unseen_acc"] for x in items]), 4),
                            n_colliding_retained=int(round(float(np.mean([x["n_colliding_retained"] for x in items])))),
                            n_unseen_retained=int(round(float(np.mean([x["n_unseen_retained"] for x in items])))),
                            aurc=round(aurc_mean, 6),
                            e_aurc=round(eaurc_mean, 6),
                        )
                    )

    # 3. Top-k rows (all Track 1 & Track 2 models)
    all_models = list(probs_by_model_seed.keys())
    for mname in all_models:
        track, _ = _model_track_and_mode(mname)
        for wn, wmask in rej_windows:
            if not np.any(wmask):
                continue
            yw = y_te[wmask]
            tk_list = [compute_topk_accuracy(p[wmask], yw, y_tr, ks=DEFAULT_KS) for p in probs_by_model_seed[mname]]
            rows.append(
                _base_row(
                    record_type="topk",
                    track=track,
                    model=mname,
                    window=wn,
                    n_rows=int(wmask.sum()),
                    top1_acc=round(float(np.mean([t["top1"] for t in tk_list])), 4),
                    top3_acc=round(float(np.mean([t["top3"] for t in tk_list])), 4),
                    top5_acc=round(float(np.mean([t["top5"] for t in tk_list])), 4),
                    prior_top1_acc=round(float(tk_list[0]["prior_top1"]), 4),
                    prior_top3_acc=round(float(tk_list[0]["prior_top3"]), 4),
                    prior_top5_acc=round(float(tk_list[0]["prior_top5"]), 4),
                )
            )

    # 4. AUT rows (all Track 1 & Track 2 models)
    preds_by_model_seed = {
        m: [p.argmax(axis=1).astype(np.int64) for p in p_list]
        for m, p_list in probs_by_model_seed.items()
    }
    aut_scopes = [
        ("all", np.ones(len(te_df), dtype=bool)),
        ("excl_SMSreg", (te_df["MalFamily"] != "SMSreg").to_numpy()),
        ("excl_6_15_2018", (te_df["_h_str"] != "6/15/2018").to_numpy()),
    ]
    for scope_idx, (scope_name, scope_mask) in enumerate(aut_scopes):
        sub_wins: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for w_idx, wn in enumerate(AUT_WINDOWS):
            w_mask = scope_mask & (te_df["_h_window"] == wn).to_numpy()
            if not np.any(w_mask):
                continue
            yw = y_te[w_mask]
            pres_w = np.unique(yw).astype(np.int64)
            bw_w, _ = build_date_cluster_boot_weights(
                dates_te[w_mask], BOOT_SEED + v2_offsets["aut"] + scope_idx * 10 + w_idx,
            )
            sub_wins.append((wn, w_mask, yw, pres_w, bw_w))

        if not sub_wins:
            continue

        win_counts = np.array([int(m.sum()) for _, m, _, _, _ in sub_wins], dtype=np.float64)
        pt_acc: dict[str, list[list[float]]] = {m: [] for m in all_models}
        pt_kap: dict[str, list[list[float]]] = {m: [] for m in all_models}
        pt_mf1: dict[str, list[list[float]]] = {m: [] for m in all_models}
        b_acc: dict[str, list[list[np.ndarray]]] = {m: [] for m in all_models}
        b_kap: dict[str, list[list[np.ndarray]]] = {m: [] for m in all_models}
        b_mf1: dict[str, list[list[np.ndarray]]] = {m: [] for m in all_models}

        for s_i in range(len(seed_list)):
            for _, w_mask, yw, pres_w, bw_w in sub_wins:
                preds_w = {m: preds_by_model_seed[m][s_i][w_mask] for m in all_models}
                b_res_w, _, _ = bootstrap_from_weights(yw, preds_w, n_classes, pres_w, bw_w)
                for m in all_models:
                    acc_v, kap_v, _, mf1_v, _ = point_metrics(yw, preds_w[m], n_classes, pres_w)
                    if len(pt_acc[m]) <= s_i:
                        pt_acc[m].append([])
                        pt_kap[m].append([])
                        pt_mf1[m].append([])
                        b_acc[m].append([])
                        b_kap[m].append([])
                        b_mf1[m].append([])
                    pt_acc[m][s_i].append(acc_v)
                    pt_kap[m][s_i].append(kap_v)
                    pt_mf1[m][s_i].append(mf1_v)
                    b_acc[m][s_i].append(b_res_w[m][:, 0])
                    b_kap[m][s_i].append(b_res_w[m][:, 1])
                    b_mf1[m][s_i].append(b_res_w[m][:, 3])

        for weighting in ("equal_span", "sample_weighted"):
            if len(sub_wins) == 1:
                aut_w = np.array([1.0], dtype=np.float64)
            elif weighting == "equal_span":
                aut_w = np.ones(len(sub_wins), dtype=np.float64)
                aut_w[0] = 0.5
                aut_w[-1] = 0.5
                aut_w /= float(len(sub_wins) - 1)
            else:
                aut_w = win_counts / float(win_counts.sum())

            for m in all_models:
                track, _ = _model_track_and_mode(m)
                acc_seeds = [compute_aut(pt_acc[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]
                kap_seeds = [compute_aut(pt_kap[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]
                mf1_seeds = [compute_aut(pt_mf1[m][s_i], win_counts, weighting=weighting) for s_i in range(len(seed_list))]

                acc_boot_avg = np.mean([np.column_stack(b_acc[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)
                kap_boot_avg = np.mean([np.column_stack(b_kap[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)
                mf1_boot_avg = np.mean([np.column_stack(b_mf1[m][s_i]) @ aut_w for s_i in range(len(seed_list))], axis=0)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    acc_lo, acc_hi = np.nanpercentile(acc_boot_avg, [2.5, 97.5])
                    kap_lo, kap_hi = np.nanpercentile(kap_boot_avg, [2.5, 97.5])
                    mf1_lo, mf1_hi = np.nanpercentile(mf1_boot_avg, [2.5, 97.5])

                rows.append(
                    _base_row(
                        record_type="aut",
                        track=track,
                        model=m,
                        scope=scope_name,
                        weighting=weighting,
                        n_rows=int(win_counts.sum()),
                        aut_acc=round(float(np.mean(acc_seeds)), 4),
                        aut_acc_std=round(float(np.std(acc_seeds, ddof=1)), 4) if len(acc_seeds) > 1 else np.nan,
                        aut_acc_date_ci_lo=round(float(acc_lo), 4),
                        aut_acc_date_ci_hi=round(float(acc_hi), 4),
                        aut_kappa=round(float(np.mean(kap_seeds)), 4),
                        aut_kappa_std=round(float(np.std(kap_seeds, ddof=1)), 4) if len(kap_seeds) > 1 else np.nan,
                        aut_kappa_date_ci_lo=round(float(kap_lo), 4),
                        aut_kappa_date_ci_hi=round(float(kap_hi), 4),
                        aut_mf1_present=round(float(np.mean(mf1_seeds)), 4),
                        aut_mf1_present_std=round(float(np.std(mf1_seeds, ddof=1)), 4) if len(mf1_seeds) > 1 else np.nan,
                        aut_mf1_present_date_ci_lo=round(float(mf1_lo), 4),
                        aut_mf1_present_date_ci_hi=round(float(mf1_hi), 4),
                    )
                )

    return pd.DataFrame(rows, columns=list(CAL_REJ_AUT_COLS))


def _build_label_shift_priors_df(
    *,
    kept_fams: list[str],
    y_tr: np.ndarray,
    te_df: pd.DataFrame,
    y_te: np.ndarray,
    q_hats_by_model_seed: dict[str, list[dict[str, np.ndarray]]],
) -> pd.DataFrame:
    n_classes = len(kept_fams)
    p_train, n_train_counts = _class_prior_and_counts(y_tr, n_classes)
    win_masks = {
        "POOLED_2017_2020": np.ones(len(te_df), dtype=bool),
        "2017": (te_df["_h_window"] == "2017").to_numpy(),
        "2018": (te_df["_h_window"] == "2018").to_numpy(),
        "2019-2020": (te_df["_h_window"] == "2019-2020").to_numpy(),
    }

    rows: list[dict[str, Any]] = []
    for mname, seed_dicts in q_hats_by_model_seed.items():
        if not seed_dicts:
            continue
        _, ad_mode = _model_track_and_mode(mname)
        windows_present = list(seed_dicts[0].keys())
        for wn in windows_present:
            wmask = win_masks.get(wn)
            if wmask is None or not np.any(wmask):
                continue
            yw = y_te[wmask]
            q_actual, _ = _class_prior_and_counts(yw, n_classes)
            order_desc = np.argsort(-q_actual, kind="mergesort")
            ranks = np.empty(n_classes, dtype=np.int64)
            ranks[order_desc] = np.arange(1, n_classes + 1, dtype=np.int64)

            q_stack = np.vstack([sd[wn] for sd in seed_dicts if wn in sd])
            n_s = q_stack.shape[0]
            for c_idx, fam in enumerate(kept_fams):
                q_col = q_stack[:, c_idx]
                q_mean = float(np.mean(q_col))
                q_std = float(np.std(q_col, ddof=1)) if n_s > 1 else float("nan")
                err_mean = float(np.mean(np.abs(q_col - q_actual[c_idx])))
                rows.append({
                    "track": TRACK_SHIFT,
                    "model": mname,
                    "adaptation_mode": ad_mode,
                    "window": wn,
                    "family": fam,
                    "n_train": int(n_train_counts[c_idx]),
                    "p_train": round(float(p_train[c_idx]), 6),
                    "q_hat_mean": round(q_mean, 6),
                    "q_hat_std": round(q_std, 6) if np.isfinite(q_std) else np.nan,
                    "q_actual": round(float(q_actual[c_idx]), 6),
                    "abs_err_mean": round(err_mean, 6),
                    "rank_actual": int(ranks[c_idx]),
                })
    return pd.DataFrame(rows, columns=list(LABEL_SHIFT_PRIORS_COLS))


def _build_comparison_df(
    metrics_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    *,
    dataset: str,
    tables_dir: Path,
    include_timing: bool,
) -> pd.DataFrame:
    if dataset != "kronodroid":
        return pd.DataFrame(columns=list(COMPARISON_COLS))

    def _load_opt(name: str) -> pd.DataFrame | None:
        p = Path(tables_dir) / name
        if not p.exists():
            p = TABLES_DIR / name
        return pd.read_csv(p) if p.exists() else None

    base_df = _load_opt("metrics_summary.csv")
    et500_df = _load_opt("et18_vs_et500.csv")
    fast_df = _load_opt("fast_metrics_summary.csv")
    ext_df = _load_opt("extended_metrics_summary.csv")

    def _lookup_std(df: pd.DataFrame | None, regime: str, window: str, model: str, col: str) -> float:
        if df is None or df.empty:
            return float("nan")
        sub = df[(df["regime"] == regime) & (df["window"] == window) & (df["model"] == model)]
        return float(sub.iloc[0][col]) if not sub.empty and col in sub.columns else float("nan")

    def _lookup_baseline(baseline_model: str, regime: str, window: str) -> tuple[float, float, float, float]:
        if baseline_model in ("ET18", "RF100"):
            acc = _lookup_std(base_df, regime, window, baseline_model, "acc_mean")
            kap = _lookup_std(base_df, regime, window, baseline_model, "kappa_mean")
            mf1 = _lookup_std(base_df, regime, window, baseline_model, "mf1_present_mean")
            excl = (
                _lookup_std(base_df, regime, "POOLED_2017_2020_excl_SMSreg", baseline_model, "acc_mean")
                if window == "POOLED_2017_2020" and regime in ("temporal_le2016", "non_generic_63")
                else float("nan")
            )
            return acc, kap, mf1, excl
        if baseline_model == "ET500_all172":
            if regime == "temporal_le2016" and window == "POOLED_2017_2020" and et500_df is not None:
                sub = et500_df[et500_df["model"] == "ET500_all172"]
                if not sub.empty:
                    r0 = sub.iloc[0]
                    return (
                        float(r0["acc_mean"]),
                        float(r0["kappa_mean"]),
                        float(r0["mf1_mean"]),
                        float(r0["acc_excl_smsreg_mean"]),
                    )
            acc = _lookup_std(ext_df, regime, window, "ET500_all172", "acc_mean")
            kap = _lookup_std(ext_df, regime, window, "ET500_all172", "kappa_mean")
            mf1 = _lookup_std(ext_df, regime, window, "ET500_all172", "mf1_present_mean")
            excl = (
                _lookup_std(ext_df, regime, "POOLED_2017_2020_excl_SMSreg", "ET500_all172", "acc_mean")
                if window == "POOLED_2017_2020" and regime in ("temporal_le2016", "non_generic_63")
                else float("nan")
            )
            return acc, kap, mf1, excl
        if baseline_model == "FastDriftBlend":
            acc = _lookup_std(fast_df, regime, window, "FastDriftBlend", "acc_mean")
            kap = _lookup_std(fast_df, regime, window, "FastDriftBlend", "kappa_mean")
            mf1 = _lookup_std(fast_df, regime, window, "FastDriftBlend", "mf1_present_mean")
            excl = (
                _lookup_std(fast_df, regime, "POOLED_2017_2020_excl_SMSreg", "FastDriftBlend", "acc_mean")
                if window == "POOLED_2017_2020" and regime in ("temporal_le2016", "non_generic_63")
                else float("nan")
            )
            return acc, kap, mf1, excl
        if baseline_model == "ET500_invdup_veclbl_p05":
            acc = _lookup_std(ext_df, regime, window, baseline_model, "acc_mean")
            kap = _lookup_std(ext_df, regime, window, baseline_model, "kappa_mean")
            mf1 = _lookup_std(ext_df, regime, window, baseline_model, "mf1_present_mean")
            excl = (
                _lookup_std(ext_df, regime, "POOLED_2017_2020_excl_SMSreg", baseline_model, "acc_mean")
                if window == "POOLED_2017_2020" and regime in ("temporal_le2016", "non_generic_63")
                else float("nan")
            )
            return acc, kap, mf1, excl
        return float("nan"), float("nan"), float("nan"), float("nan")

    pairs = [
        ("temporal_le2016", "POOLED_2017_2020"),
        ("random_70_30", "all_67_families"),
        ("dedup_random_70_30", "all_66_families"),
        ("dedup_temporal_le2016", "POOLED_2017_2020"),
        ("non_generic_63", "POOLED_2017_2020"),
    ]
    ref_baselines = ("ET18", "RF100", "ET500_all172", "FastDriftBlend", "ET500_invdup_veclbl_p05")

    rows: list[dict[str, Any]] = []
    for regime, window in pairs:
        sub_v2 = metrics_df[(metrics_df["regime"] == regime) & (metrics_df["window"] == window)]
        if sub_v2.empty:
            continue
        for _, vrow in sub_v2.iterrows():
            mname = str(vrow["model"])
            track = str(vrow["track"])
            acc_v = float(vrow["acc_mean"])
            kap_v = float(vrow["kappa_mean"])
            mf1_v = float(vrow["mf1_present_mean"])
            excl_v = (
                _lookup_std(metrics_df, regime, "POOLED_2017_2020_excl_SMSreg", mname, "acc_mean")
                if regime in ("temporal_le2016", "non_generic_63")
                else float("nan")
            )

            v2_sec = float("nan")
            if include_timing and not timing_df.empty:
                tsub = timing_df[(timing_df["regime"] == regime) & (timing_df["model"] == mname)]
                if not tsub.empty and np.isfinite(tsub["total_sec"]).any():
                    v2_sec = float(tsub["total_sec"].mean())

            for bname in ref_baselines:
                b_acc, b_kap, b_mf1, b_excl = _lookup_baseline(bname, regime, window)
                if np.isnan(b_acc) and np.isnan(b_mf1):
                    continue
                rows.append({
                    "track": track,
                    "regime": regime,
                    "window": window,
                    "model": mname,
                    "baseline_model": bname,
                    "acc_pct": _round_or_nan(acc_v),
                    "base_acc_pct": _round_or_nan(b_acc),
                    "acc_delta": _round_or_nan(acc_v - b_acc),
                    "kappa_pct": _round_or_nan(kap_v),
                    "base_kappa_pct": _round_or_nan(b_kap),
                    "kappa_delta": _round_or_nan(kap_v - b_kap),
                    "mf1_pct": _round_or_nan(mf1_v),
                    "base_mf1_pct": _round_or_nan(b_mf1),
                    "mf1_delta": _round_or_nan(mf1_v - b_mf1),
                    "excl_smsreg_pct": _round_or_nan(excl_v),
                    "base_excl_smsreg_pct": _round_or_nan(b_excl),
                    "excl_smsreg_delta": _round_or_nan(excl_v - b_excl),
                    "v2_sec_per_seed": _round_or_nan(v2_sec, digits=3),
                })

    return pd.DataFrame(rows, columns=list(COMPARISON_COLS))


# ---------------------------------------------------------------------------
# Public Entrypoints & CLI
# ---------------------------------------------------------------------------

def run_v2_benchmark_on_frame(
    df_shared: pd.DataFrame,
    base_feature_cols: list[str],
    kept_fams: list[str],
    *,
    seeds: Sequence[int] | None = None,
    include_transductive: bool = True,
    use_cache: bool = True,
    n_jobs: int = -1,
    write_outputs: bool = True,
    tables_dir: Path = TABLES_DIR,
    cache_dir: Path = CACHE_DIR,
    include_timing: bool = True,
    dataset_label: str = "kronodroid",
) -> dict[str, pd.DataFrame]:
    """Run the full Dual-Track v2 benchmark on a pre-filtered KronoDroid-shaped DataFrame."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*sklearn\.utils\.parallel\.delayed.*",
            category=UserWarning,
        )
        return _run_v2_benchmark_on_frame_impl(
            df_shared,
            base_feature_cols,
            kept_fams,
            seeds=seeds,
            include_transductive=include_transductive,
            use_cache=use_cache,
            n_jobs=n_jobs,
            write_outputs=write_outputs,
            tables_dir=tables_dir,
            cache_dir=cache_dir,
            include_timing=include_timing,
            dataset_label=dataset_label,
        )


def _run_v2_benchmark_on_frame_impl(
    df_shared: pd.DataFrame,
    base_feature_cols: list[str],
    kept_fams: list[str],
    *,
    seeds: Sequence[int] | None = None,
    include_transductive: bool = True,
    use_cache: bool = True,
    n_jobs: int = -1,
    write_outputs: bool = True,
    tables_dir: Path = TABLES_DIR,
    cache_dir: Path = CACHE_DIR,
    include_timing: bool = True,
    dataset_label: str = "kronodroid",
) -> dict[str, pd.DataFrame]:
    t_all = time.perf_counter()
    seed_list = [int(s) for s in (DEFAULT_SEEDS if seeds is None else seeds)]
    if not seed_list:
        raise ValueError("seeds must contain at least one seed.")
    tune_seed = 42 if 42 in seed_list else seed_list[0]

    n_num = min(N_NUMERIC, len(base_feature_cols))
    perm_cols = list(base_feature_cols[n_num:])
    if len(perm_cols) == 166:
        perm_cols = list(CANONICAL_PERM_COLS_166)

    n_classes = len(kept_fams)
    fam_to_idx = {f: i for i, f in enumerate(kept_fams)}
    df_work = df_shared.copy()
    df_work["_y"] = [fam_to_idx[f] for f in df_work["MalFamily"]]

    tr_df = df_work[df_work["_h_year"] <= CUTOFF_YEAR].copy()
    te_df = df_work[df_work["_h_year"] > CUTOFF_YEAR].copy()
    if tr_df.empty or te_df.empty:
        raise ValueError("Both <=2016 train and >2016 test rows must be non-empty.")

    X_tr_base = tr_df[base_feature_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["_y"].to_numpy(dtype=np.int64)
    years_tr = tr_df["_h_year"].to_numpy(dtype=np.int64)
    X_te_base = te_df[base_feature_cols].to_numpy(dtype=np.float32)
    y_te = te_df["_y"].to_numpy(dtype=np.int64)
    te_win_labels = te_df["_h_window"].to_numpy()

    _log_stage("tune_temporal_le2016", t_all, f"tune_seed={tune_seed}, use_cache={use_cache}")
    artifacts = _load_or_fit_temporal_artifacts(
        X_tr_base,
        y_tr,
        years_tr,
        perm_cols,
        n_classes,
        tune_seed,
        n_jobs,
        use_cache,
        Path(cache_dir),
        regime_tag="temporal_le2016",
    )

    metrics_records: list[dict[str, Any]] = []
    timing_records: list[dict[str, Any]] = []

    # 1. Regime: temporal_le2016 (all 7 windows + calibration/rejection/topk/AUT + priors)
    _log_stage("temporal_le2016", t_all, f"seeds={seed_list}, include_transductive={include_transductive}")
    temporal_models = list(TRACK1_MODELS) + (list(TRACK2_ALL_MODELS) if include_transductive else [])
    probs_temp: dict[str, list[np.ndarray]] = {m: [] for m in temporal_models}
    preds_temp: dict[str, list[np.ndarray]] = {m: [] for m in temporal_models}
    cal_probs_temp: dict[tuple[str, str], list[np.ndarray]] = {}
    q_hats_temp: dict[str, list[dict[str, np.ndarray]]] = {m: [] for m in TRACK2_ALL_MODELS}
    feat_map_temp: dict[str, int] = {}

    for seed in seed_list:
        t_s = time.perf_counter()
        res = _fit_predict_v2_suite_for_seed(
            X_tr_base,
            y_tr,
            years_tr,
            X_te_base,
            perm_cols,
            n_classes,
            seed,
            n_jobs,
            artifacts,
            include_groups=True,
            include_recency=True,
            include_cal_extras=True,
            include_oof_sigmoid=(seed == tune_seed),
            include_transductive=include_transductive,
            te_window_labels=te_win_labels,
        )
        print(f"  [temporal_le2016] seed={seed} done ({time.perf_counter()-t_s:.1f}s)", flush=True)
        _append_timing_rows(timing_records, "temporal_le2016", seed, res["timings"], include_timing)
        for m in temporal_models:
            probs_temp[m].append(res["probs"][m])
            preds_temp[m].append(res["probs"][m].argmax(axis=1).astype(np.int64))
            feat_map_temp[m] = int(res["timings"][m]["n_features"])
        for ck, p_cal in res["cal_probs"].items():
            cal_probs_temp.setdefault(ck, []).append(p_cal)
        if include_transductive:
            for m in TRACK2_ALL_MODELS:
                if m in res["q_hats"]:
                    q_hats_temp[m].append(res["q_hats"][m])

    temp_windows = [
        "2017",
        "2018",
        "2019-2020",
        "2018_excl_6_15_2018",
        "POOLED_2017_2020",
        "POOLED_2017_2020_excl_6_15_2018",
        "POOLED_2017_2020_excl_SMSreg",
    ]
    v2_offsets = CANONICAL_BOOT_OFFSETS["v2"]
    metrics_records.extend(
        _evaluate_temporal_windows(
            "temporal_le2016",
            te_df,
            y_tr,
            y_te,
            n_classes,
            temp_windows,
            preds_temp,
            feat_map_temp,
            v2_offsets["temporal_le2016"],
            per_window_offsets=True,
        )
    )

    tr_keys_set = set(row_bytes_keys(X_tr_base))
    te_keys = row_bytes_keys(X_te_base)
    is_colliding_te = np.array([k in tr_keys_set for k in te_keys], dtype=bool)

    cal_rej_aut_df = _build_cal_rej_aut_df(
        te_df=te_df,
        y_tr=y_tr,
        y_te=y_te,
        n_classes=n_classes,
        is_colliding_te=is_colliding_te,
        probs_by_model_seed=probs_temp,
        cal_probs_by_key_seed=cal_probs_temp,
        artifacts=artifacts,
        seed_list=seed_list,
    )
    priors_df = (
        _build_label_shift_priors_df(
            kept_fams=kept_fams,
            y_tr=y_tr,
            te_df=te_df,
            y_te=y_te,
            q_hats_by_model_seed=q_hats_temp,
        )
        if include_transductive
        else pd.DataFrame(columns=list(LABEL_SHIFT_PRIORS_COLS))
    )

    # 2. Regime: random_70_30
    _log_stage("random_70_30", t_all)
    rand_win = "all_67_families" if n_classes == 67 else f"all_{n_classes}_families"
    metrics_records.extend(
        _evaluate_random_regime(
            "random_70_30",
            rand_win,
            df_work,
            base_feature_cols,
            perm_cols,
            kept_fams,
            seed_list,
            n_jobs,
            v2_offsets["random_70_30"],
            artifacts["lgb_cfg"],
            artifacts["xgb_cfg"],
            artifacts["sld_cfg"],
            artifacts["rlls_cfg"],
            float(artifacts["best_half_life"]),
            include_transductive,
            timing_records,
            include_timing,
        )
    )

    # 3. Regime: dedup_random_70_30
    _log_stage("dedup_random_70_30", t_all)
    df_dedup, kept_dedup, _ = make_dedup_dataset(df_work, base_feature_cols, CUTOFF_YEAR)
    n_classes_d = len(kept_dedup)
    dedup_rand_win = "all_66_families" if n_classes_d == 66 else f"all_{n_classes_d}_families"
    metrics_records.extend(
        _evaluate_random_regime(
            "dedup_random_70_30",
            dedup_rand_win,
            df_dedup,
            base_feature_cols,
            perm_cols,
            kept_dedup,
            seed_list,
            n_jobs,
            v2_offsets["dedup_random_70_30"],
            artifacts["lgb_cfg"],
            artifacts["xgb_cfg"],
            artifacts["sld_cfg"],
            artifacts["rlls_cfg"],
            float(artifacts["best_half_life"]),
            include_transductive,
            timing_records,
            include_timing,
        )
    )

    # 4. Regime: dedup_temporal_le2016
    _log_stage("dedup_temporal_le2016", t_all)
    f2i_d = {f: i for i, f in enumerate(kept_dedup)}
    df_dedup = df_dedup.copy()
    df_dedup["_y"] = [f2i_d[f] for f in df_dedup["MalFamily"]]
    tr_dd = df_dedup[df_dedup["_h_year"] <= CUTOFF_YEAR]
    te_dd = df_dedup[df_dedup["_h_year"] > CUTOFF_YEAR]
    if not tr_dd.empty and not te_dd.empty:
        X_tr_dd = tr_dd[base_feature_cols].to_numpy(dtype=np.float32)
        y_tr_dd = tr_dd["_y"].to_numpy(dtype=np.int64)
        yr_tr_dd = tr_dd["_h_year"].to_numpy(dtype=np.int64)
        X_te_dd = te_dd[base_feature_cols].to_numpy(dtype=np.float32)
        y_te_dd = te_dd["_y"].to_numpy(dtype=np.int64)
        te_dd_win = te_dd["_h_window"].to_numpy()

        art_dd = _load_or_fit_temporal_artifacts(
            X_tr_dd,
            y_tr_dd,
            yr_tr_dd,
            perm_cols,
            n_classes_d,
            tune_seed,
            n_jobs,
            use_cache,
            Path(cache_dir),
            regime_tag="dedup_temporal_le2016",
            preset_lgb_cfg=artifacts["lgb_cfg"],
            preset_xgb_cfg=artifacts["xgb_cfg"],
            preset_half_life=float(artifacts["best_half_life"]),
            need_cal_2016=False,
        )
        preds_dd: dict[str, list[np.ndarray]] = {m: [] for m in temporal_models}
        feat_dd: dict[str, int] = {}
        for seed in seed_list:
            t_s = time.perf_counter()
            res_dd = _fit_predict_v2_suite_for_seed(
                X_tr_dd,
                y_tr_dd,
                yr_tr_dd,
                X_te_dd,
                perm_cols,
                n_classes_d,
                seed,
                n_jobs,
                art_dd,
                include_groups=True,
                include_recency=True,
                include_cal_extras=False,
                include_transductive=include_transductive,
                te_window_labels=te_dd_win,
            )
            print(f"  [dedup_temporal_le2016] seed={seed} done ({time.perf_counter()-t_s:.1f}s)", flush=True)
            _append_timing_rows(timing_records, "dedup_temporal_le2016", seed, res_dd["timings"], include_timing)
            for m in temporal_models:
                preds_dd[m].append(res_dd["probs"][m].argmax(axis=1).astype(np.int64))
                feat_dd[m] = int(res_dd["timings"][m]["n_features"])

        metrics_records.extend(
            _evaluate_temporal_windows(
                "dedup_temporal_le2016",
                te_dd,
                y_tr_dd,
                y_te_dd,
                n_classes_d,
                ["POOLED_2017_2020"],
                preds_dd,
                feat_dd,
                v2_offsets["dedup_temporal_le2016"],
                per_window_offsets=False,
            )
        )

    # 5. Regime: non_generic_63
    _log_stage("non_generic_63", t_all)
    df_ng = df_work[~df_work["MalFamily"].isin(GENERIC_FAMILIES)].copy().reset_index(drop=True)
    kept_ng = sorted(f for f in kept_fams if f not in GENERIC_FAMILIES)
    if kept_ng and not df_ng.empty:
        n_classes_ng = len(kept_ng)
        f2i_ng = {f: i for i, f in enumerate(kept_ng)}
        df_ng["_y"] = [f2i_ng[f] for f in df_ng["MalFamily"]]
        tr_ng = df_ng[df_ng["_h_year"] <= CUTOFF_YEAR]
        te_ng = df_ng[df_ng["_h_year"] > CUTOFF_YEAR]
        if not tr_ng.empty and not te_ng.empty:
            X_tr_ng = tr_ng[base_feature_cols].to_numpy(dtype=np.float32)
            y_tr_ng = tr_ng["_y"].to_numpy(dtype=np.int64)
            yr_tr_ng = tr_ng["_h_year"].to_numpy(dtype=np.int64)
            X_te_ng = te_ng[base_feature_cols].to_numpy(dtype=np.float32)
            y_te_ng = te_ng["_y"].to_numpy(dtype=np.int64)
            te_ng_win = te_ng["_h_window"].to_numpy()

            art_ng = _load_or_fit_temporal_artifacts(
                X_tr_ng,
                y_tr_ng,
                yr_tr_ng,
                perm_cols,
                n_classes_ng,
                tune_seed,
                n_jobs,
                use_cache,
                Path(cache_dir),
                regime_tag="non_generic_63",
                preset_lgb_cfg=artifacts["lgb_cfg"],
                preset_xgb_cfg=artifacts["xgb_cfg"],
                preset_half_life=float(artifacts["best_half_life"]),
                need_cal_2016=False,
            )
            preds_ng: dict[str, list[np.ndarray]] = {m: [] for m in temporal_models}
            feat_ng: dict[str, int] = {}
            for seed in seed_list:
                t_s = time.perf_counter()
                res_ng = _fit_predict_v2_suite_for_seed(
                    X_tr_ng,
                    y_tr_ng,
                    yr_tr_ng,
                    X_te_ng,
                    perm_cols,
                    n_classes_ng,
                    seed,
                    n_jobs,
                    art_ng,
                    include_groups=True,
                    include_recency=True,
                    include_cal_extras=False,
                    include_transductive=include_transductive,
                    te_window_labels=te_ng_win,
                )
                print(f"  [non_generic_63] seed={seed} done ({time.perf_counter()-t_s:.1f}s)", flush=True)
                _append_timing_rows(timing_records, "non_generic_63", seed, res_ng["timings"], include_timing)
                for m in temporal_models:
                    preds_ng[m].append(res_ng["probs"][m].argmax(axis=1).astype(np.int64))
                    feat_ng[m] = int(res_ng["timings"][m]["n_features"])

            ng_windows = [
                "2017",
                "2018",
                "2019-2020",
                "POOLED_2017_2020",
                "POOLED_2017_2020_excl_6_15_2018",
                "POOLED_2017_2020_excl_SMSreg",
            ]
            metrics_records.extend(
                _evaluate_temporal_windows(
                    "non_generic_63",
                    te_ng,
                    y_tr_ng,
                    y_te_ng,
                    n_classes_ng,
                    ng_windows,
                    preds_ng,
                    feat_ng,
                    v2_offsets["non_generic_63"],
                    per_window_offsets=False,
                )
            )

    metrics_df = pd.DataFrame(metrics_records, columns=list(METRICS_SUMMARY_COLS))
    timing_df = pd.DataFrame(timing_records, columns=list(TIMING_COLS))
    comparison_df = _build_comparison_df(
        metrics_df,
        timing_df,
        dataset=dataset_label,
        tables_dir=Path(tables_dir),
        include_timing=include_timing,
    )

    if write_outputs:
        out_dir = Path(tables_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(out_dir / "v2_metrics_summary.csv", index=False)
        cal_rej_aut_df.to_csv(out_dir / "v2_calibration_rejection_aut.csv", index=False)
        priors_df.to_csv(out_dir / "v2_label_shift_priors.csv", index=False)
        comparison_df.to_csv(out_dir / "v2_vs_baseline_comparison.csv", index=False)
        timing_df.to_csv(out_dir / "v2_timing_log.csv", index=False)
        _log_stage("write_outputs", t_all, f"wrote 5 v2_*.csv files to {out_dir}")

    _log_stage(
        "done",
        t_all,
        f"metrics={len(metrics_df)}, cal_rej_aut={len(cal_rej_aut_df)}, priors={len(priors_df)}, timing={len(timing_df)}",
    )
    return {
        "metrics": metrics_df,
        "calibration_rejection_aut": cal_rej_aut_df,
        "label_shift_priors": priors_df,
        "comparison": comparison_df,
        "timing": timing_df,
    }


def _load_dataset(dataset: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    ds = str(dataset).strip().lower()
    if ds == "kronodroid":
        df_base, feature_cols = load_clean_base()
        df_shared, kept_fams = apply_cutoff_filter(df_base, CUTOFF_YEAR)
        return df_shared, feature_cols, kept_fams
    if ds == "synthetic":
        base_str = str(BASE_DIR)
        if base_str not in sys.path:
            sys.path.insert(0, base_str)
        from tests.synthetic_fixtures import make_synthetic_kronodroid_frame

        return make_synthetic_kronodroid_frame(seed=42)
    raise ValueError(f"Unsupported dataset {dataset!r}; expected 'kronodroid' or 'synthetic'.")


def run_v2_benchmark(
    dataset: str = "kronodroid",
    seeds: Sequence[int] | None = None,
    include_transductive: bool = True,
    use_cache: bool = True,
    n_jobs: int = -1,
    write_outputs: bool = True,
    tables_dir: Path = TABLES_DIR,
    cache_dir: Path = CACHE_DIR,
    include_timing: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load dataset and execute the Dual-Track v2 benchmark suite."""
    df_shared, feature_cols, kept_fams = _load_dataset(dataset)
    return run_v2_benchmark_on_frame(
        df_shared,
        feature_cols,
        kept_fams,
        seeds=seeds,
        include_transductive=include_transductive,
        use_cache=use_cache,
        n_jobs=n_jobs,
        write_outputs=write_outputs,
        tables_dir=tables_dir,
        cache_dir=cache_dir,
        include_timing=include_timing,
        dataset_label=str(dataset).strip().lower(),
    )


def _parse_seed_tokens(tokens: Sequence[str] | None) -> list[int] | None:
    if not tokens:
        return None
    out: list[int] = []
    for tok in tokens:
        for part in str(tok).split(","):
            part = part.strip()
            if part:
                out.append(int(part))
    return out or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FAMDrift Dual-Track v2 benchmark suite.")
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=None,
        help="Random seeds (space- or comma-separated, e.g. --seeds 42 43; default: 42..51).",
    )
    parser.add_argument(
        "--dataset",
        choices=["kronodroid", "synthetic"],
        default="kronodroid",
        help="Dataset source (default: kronodroid).",
    )
    parser.add_argument(
        "--no-transductive",
        action="store_true",
        default=False,
        help="Run Track 1 (inductive) only without Track 2 label-shift adaptation.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Disable disk caching of tuned configs/artifacts in results/cache/.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallelism passed to estimators (default: -1).",
    )
    parser.add_argument(
        "--skip-write",
        action="store_true",
        default=False,
        help="Run without writing v2_*.csv outputs.",
    )
    parser.add_argument(
        "--no-timing-diff",
        action="store_true",
        default=False,
        help="Omit volatile wall-clock seconds in timing and comparison tables.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    seeds = _parse_seed_tokens(args.seeds)
    res = run_v2_benchmark(
        dataset=args.dataset,
        seeds=seeds,
        include_transductive=not args.no_transductive,
        use_cache=not args.no_cache,
        n_jobs=args.n_jobs,
        write_outputs=not args.skip_write,
        tables_dir=TABLES_DIR,
        cache_dir=CACHE_DIR,
        include_timing=not args.no_timing_diff,
    )
    mdf = res["metrics"]
    summary = mdf[
        (mdf["regime"] == "temporal_le2016")
        & (mdf["window"].isin(["POOLED_2017_2020", "POOLED_2017_2020_excl_SMSreg"]))
    ][["track", "adaptation_mode", "window", "model", "acc_mean", "kappa_mean", "mf1_present_mean"]]
    if not summary.empty:
        print("\n=== Dual-Track v2 Temporal <=2016 Summary ===")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
