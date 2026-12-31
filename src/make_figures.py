"""Generate concise, colorblind-safe summary figures for README.md and extended results.

Usage:
    python src/make_figures.py [--mode {baseline,extended,fast,v2,all}]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
TABLES_DIR = BASE_DIR / "results" / "tables"
RESULTS_FIGURES_DIR = BASE_DIR / "results" / "figures"
OUT_DIR = RESULTS_FIGURES_DIR

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#64748B"
C_DARK = "#111827"
C_GRID = "#E2E8F0"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.labelcolor": C_DARK,
            "xtick.color": C_DARK,
            "ytick.color": C_DARK,
            "text.color": C_DARK,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.color": C_GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
        }
    )


def save_fig(fig: plt.Figure, filename: str, out_dir: Path | None = None) -> Path:
    target_dir = OUT_DIR if out_dir is None else Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    size_bytes = out_path.stat().st_size
    size_kb = size_bytes / 1024.0
    try:
        disp = out_path.relative_to(BASE_DIR)
    except ValueError:
        disp = out_path
    print(f"Wrote {disp} ({size_bytes} bytes, {size_kb:.1f} KB)")
    if size_bytes >= 300 * 1024:
        raise ValueError(f"{filename} exceeds 300 KB ({size_kb:.1f} KB)")
    return out_path


def fig1_et18_regimes(ms: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    specs = [
        ("random_70_30", "all_67_families", "Random 70/30\n(67 fams)", C_BLUE),
        ("dedup_random_70_30", "matched_dedup_35_fams", "Dedup Random\n(Matched-35)", C_SKY),
        ("dedup_random_70_30", "all_66_families", "Dedup Random\n(All 66 fams)", C_GREEN),
        ("temporal_le2016", "POOLED_2017_2020_excl_SMSreg", "Time-Ordered\n(Excl. SMSreg, 37)", C_ORANGE),
        ("temporal_le2016", "POOLED_2017_2020", "Time-Ordered\n(Pooled, 38 fams)", C_VERMILION),
        ("dedup_temporal_le2016", "POOLED_2017_2020", "Dedup Time-Ordered\n(35 fams)", C_PURPLE),
    ]
    rows = []
    for reg, win, label, col in specs:
        r = ms[(ms["regime"] == reg) & (ms["window"] == win) & (ms["model"] == "ET18")].iloc[0]
        rows.append((label, float(r["acc_mean"]), float(r["acc_date_ci_lo"]), float(r["acc_date_ci_hi"]), col))

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    y = np.arange(len(rows))[::-1]
    for yi, (_, m, lo, hi, col) in zip(y, rows):
        ax.barh(yi, m, height=0.58, color=col, edgecolor=C_DARK, linewidth=0.7, alpha=0.92)
        ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=C_DARK, elinewidth=1.6, capsize=4)
        ax.text(hi + 1.4, yi, f"{m:.1f}%\n[{lo:.1f}, {hi:.1f}]", va="center", ha="left", fontsize=7.9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
    ax.set_xlim(0, 112)
    ax.set_xlabel("ET(18) Test Accuracy (%) [95% Date CI]", fontsize=9.5)
    ax.set_title("ET(18) Accuracy Across Splits", fontsize=11.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "accuracy_across_splits.png", out_dir=out_dir)


def fig2_dedup_ladder(ms: pd.DataFrame, fc: pd.DataFrame, dg: pd.DataFrame, lad: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    r1 = ms[(ms["regime"] == "dedup_random_70_30") & (ms["window"] == "matched_dedup_35_fams") & (ms["model"] == "ET18")].iloc[0]
    r2 = fc[(fc["arm"] == "dedup_shuffled") & (fc["scope"] == "all")].iloc[0]
    r3 = dg[(dg["arm"] == "dedup_date_grouped_shuffled") & (dg["scope"] == "all")].iloc[0]
    r4 = ms[(ms["regime"] == "dedup_temporal_le2016") & (ms["window"] == "POOLED_2017_2020") & (ms["model"] == "ET18")].iloc[0]

    steps = [
        ("1. Dedup Random\nMatched-35", float(r1["acc_mean"]), float(r1["acc_date_ci_lo"]), float(r1["acc_date_ci_hi"]), C_BLUE, None),
        ("2. Row-Shuffled\n(Same Family Counts)", float(r2["acc_mean"]), float(r2["acc_date_ci_lo"]), float(r2["acc_date_ci_hi"]), C_SKY, float(lad.iloc[1]["acc_drop_from_prev_pt"])),
        ("3. Date-Grouped\nShuffled", float(r3["acc_mean"]), float(r3["acc_date_ci_lo"]), float(r3["acc_date_ci_hi"]), C_ORANGE, float(lad.iloc[2]["acc_drop_from_prev_pt"])),
        ("4. Dedup\nTime-Ordered", float(r4["acc_mean"]), float(r4["acc_date_ci_lo"]), float(r4["acc_date_ci_hi"]), C_VERMILION, float(lad.iloc[3]["acc_drop_from_prev_pt"])),
    ]

    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    x = np.arange(len(steps))
    vals = [s[1] for s in steps]
    lo_err = [s[1] - s[2] for s in steps]
    hi_err = [s[3] - s[1] for s in steps]
    cols = [s[4] for s in steps]

    ax.bar(x, vals, width=0.56, color=cols, edgecolor=C_DARK, linewidth=0.8, alpha=0.92)
    ax.errorbar(x, vals, yerr=[lo_err, hi_err], fmt="none", ecolor=C_DARK, elinewidth=1.6, capsize=4.5)

    for xi, (_, v, lo, hi, _, _) in zip(x, steps):
        ax.text(xi, hi + 1.6, f"{v:.2f}%\n[{lo:.1f}, {hi:.1f}]", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    delta_labels = [
        (0, 1, 67.5, "-12.95 pts\n(proportions)"),
        (1, 2, 58.0, "+2.29 pts\n(dates)"),
        (2, 3, 58.0, "-17.69 pts\n(time split)"),
    ]
    for i0, i1, ybox, txt in delta_labels:
        ax.text(
            (i0 + i1) / 2.0,
            ybox,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in steps], fontsize=8.4)
    ax.set_ylim(0, 81)
    ax.set_ylabel("ET(18) Accuracy (%) [95% Date CI]", fontsize=9.5)
    ax.set_title("Matched-35 Dedup Gap Ladder (28.35 pts)", fontsize=11.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.text(
        0.5,
        -0.03,
        "Note: Macro-F1 moves opposite in step 3 (24.13 -> 20.50); CIs overlap.",
        ha="center",
        va="top",
        fontsize=7.8,
        color="#475569",
    )
    save_fig(fig, "dedup_gap_decomposition.png", out_dir=out_dir)


def fig3_et18_vs_et500(r3e: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    et18 = r3e[r3e["model"] == "ET18_all172"].iloc[0]
    et500 = r3e[r3e["model"] == "ET500_all172"].iloc[0]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 6.2), sharex=True, sharey=True)
    panels = [
        ("Pooled 2017-2020 (n=8,921)", "acc_mean", "acc_std", "acc_date_ci_lo", "acc_date_ci_hi"),
        ("Excluding SMSreg (n=4,335)", "acc_excl_smsreg_mean", "acc_excl_smsreg_std", "acc_excl_smsreg_date_ci_lo", "acc_excl_smsreg_date_ci_hi"),
    ]
    for ax, (title, mcol, scol, lcol, hcol) in zip(axes, panels):
        m18, s18, lo18, hi18 = float(et18[mcol]), float(et18[scol]), float(et18[lcol]), float(et18[hcol])
        m5, s5, lo5, hi5 = float(et500[mcol]), float(et500[scol]), float(et500[lcol]), float(et500[hcol])

        xs = np.array([0, 1])
        means = [m18, m5]
        sds = [s18, s5]
        cols = [C_VERMILION, C_BLUE]
        ax.bar(xs, means, width=0.44, color=cols, edgecolor=C_DARK, linewidth=0.8, alpha=0.88)
        ax.errorbar(xs, means, yerr=sds, fmt="o", color=C_DARK, elinewidth=2.1, capsize=6, label="10-seed mean +/- 1 SD")
        ax.plot([0.30, 0.30], [lo18, hi18], color=C_PURPLE, linewidth=3.4, label="95% date CI")
        ax.plot([1.30, 1.30], [lo5, hi5], color=C_PURPLE, linewidth=3.4)

        y_t18 = max(m18 + s18, hi18) + 2.0
        y_t5 = max(m5 + s5, hi5) + 2.0
        ax.text(0, y_t18, f"{m18:.2f} ± {s18:.2f}%\nCI [{lo18:.1f}, {hi18:.1f}]", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.text(1, y_t5, f"{m5:.2f} ± {s5:.2f}%\nCI [{lo5:.1f}, {hi5:.1f}]", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(["ET18 (18 trees)\nDo not cite alone", "ET500 (500 trees)\nStable reference"], fontsize=9.0)
        ax.set_title(title, fontsize=10.3)
        ax.set_xlim(-0.55, 1.58)
        ax.set_ylim(0, 68)
        ax.set_ylabel("Accuracy (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    fig.suptitle("Tree-Sampling Noise: ET(18) vs. ET(500)\n(All 172 features, 10-seed mean +/- SD)", fontsize=11.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_fig(fig, "et18_vs_et500_variance.png", out_dir=out_dir)


def fig4_june15_scenarios(ms: pd.DataFrame, r3s: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    row_a = ms[(ms["regime"] == "temporal_le2016") & (ms["window"] == "POOLED_2017_2020") & (ms["model"] == "ET18")].iloc[0]
    row_b = r3s[(r3s["scenario"] == "B_32_non_excl_fams_incl_6_15_2018") & (r3s["model"] == "ET18")].iloc[0]
    row_c = ms[(ms["regime"] == "temporal_le2016") & (ms["window"] == "POOLED_2017_2020_excl_6_15_2018") & (ms["model"] == "ET18")].iloc[0]

    labels = [
        "A: All 38 fams\nincl. 6/15/18 (n=8,921)",
        "B: 32 shared fams\nincl. 6/15/18 (n=8,789)",
        "C: 32 shared fams\nexcl. 6/15/18 (n=8,340)",
    ]
    rows = [row_a, row_b, row_c]
    acc_m = [float(r["acc_mean"]) for r in rows]
    acc_lo = [float(r["acc_mean"]) - float(r["acc_date_ci_lo"]) for r in rows]
    acc_hi = [float(r["acc_date_ci_hi"]) - float(r["acc_mean"]) for r in rows]
    mf1_m = [float(r["mf1_present_mean"]) for r in rows]
    mf1_lo = [float(r["mf1_present_mean"]) - float(r["mf1_present_date_ci_lo"]) for r in rows]
    mf1_hi = [float(r["mf1_present_date_ci_hi"]) - float(r["mf1_present_mean"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.2, 4.9))
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, acc_m, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.75, label="Accuracy (%)")
    ax.bar(x + w / 2, mf1_m, width=w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.75, label="Macro-F1 (%)")
    ax.errorbar(x - w / 2, acc_m, yerr=[acc_lo, acc_hi], fmt="none", ecolor=C_DARK, elinewidth=1.5, capsize=4)
    ax.errorbar(x + w / 2, mf1_m, yerr=[mf1_lo, mf1_hi], fmt="none", ecolor=C_DARK, elinewidth=1.5, capsize=4)

    for xi in x:
        ax.text(xi - w / 2, acc_m[xi] + acc_hi[xi] + 1.0, f"{acc_m[xi]:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        suf = "†" if xi == 2 else ""
        ax.text(xi + w / 2, mf1_m[xi] + mf1_hi[xi] + 1.0, f"{mf1_m[xi]:.1f}%{suf}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax.text(0.55, 39.2, "-1.7 pts MF1\n(6 excl. fams)", ha="center", va="center", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax.text(1.75, 39.2, "-4.78 pts MF1\n(6/15/18 out)", ha="center", va="center", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    ax.set_xticks(x)
    ax.set_xticklabels(["A: All 38\nincl. 6/15/18\n(n=8,921)", "B: 32 shared\nincl. 6/15/18\n(n=8,789)", "C: 32 shared\nexcl. 6/15/18\n(n=8,340)"], fontsize=8.6)
    ax.set_ylim(0, 47)
    ax.set_ylabel("ET(18) Score (%) [95% Date CI]", fontsize=9.5)
    ax.set_title("6/15/2018 Batch Effect (ET18; † = upward CI bias)", fontsize=10.6)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "june15_2018_scenarios.png", out_dir=out_dir)


def fig5_top3_family_share(t3: pd.DataFrame, out_dir: Path = OUT_DIR) -> None:
    order = [
        ("train_le2016", "Train <=2016\n(n=29,513)"),
        ("random_30pct_seed42", "Random 30%\n(n=11,531)"),
        ("temporal_2017", "2017\n(n=4,668)"),
        ("temporal_2018", "2018\n(n=3,797)"),
        ("temporal_2019_2020", "2019-2020\n(n=456)"),
        ("temporal_POOLED_2017_2020", "Pooled 17-20\n(n=8,921)"),
    ]
    series_defs = [
        ("SMSreg", "SMSreg (Top-3)", C_VERMILION, "#FFFFFF"),
        ("Malap", "Malap (Top-3)", C_BLUE, "#FFFFFF"),
        ("Agent", "Agent (Top-3)", C_GREEN, "#FFFFFF"),
        ("Airpush/StopSMS", "Airpush/StopSMS (Top-3)", C_ORANGE, C_DARK),
        ("Boxer", "Boxer (Top-3)", C_SKY, C_DARK),
        ("MobiDash", "MobiDash (Top-3)", C_PURPLE, "#FFFFFF"),
    ]
    data = {k: [] for k, _, _, _ in series_defs}
    rest = []
    labels = []
    for key, lbl in order:
        r = t3[t3["window"] == key].iloc[0]
        labels.append(lbl)
        fam_shares = {
            str(r["top1_family"]): float(r["top1_share_pct"]),
            str(r["top2_family"]): float(r["top2_share_pct"]),
            str(r["top3_family"]): float(r["top3_share_pct"]),
        }
        top3_total = 0.0
        for fam, _, _, _ in series_defs:
            val = fam_shares.get(fam, 0.0)
            data[fam].append(val)
            top3_total += val
        rest.append(max(0.0, 100.0 - top3_total))

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order), dtype=float)

    for fam, legend_lbl, col, txt_col in series_defs:
        vals = np.array(data[fam], dtype=float)
        ax.barh(y, vals, height=0.60, left=left, color=col, edgecolor=C_DARK, linewidth=0.6, label=legend_lbl)
        for yi, li, v in zip(y, left, vals):
            if v >= 8.0:
                ax.text(li + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight="bold")
        left = left + vals

    re_a = np.array(rest, dtype=float)
    ax.barh(y, re_a, height=0.60, left=left, color="#E2E8F0", edgecolor=C_DARK, linewidth=0.6, label="All remaining families")
    for yi, li, v in zip(y, left, re_a):
        if v >= 8.0:
            ax.text(li + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center", fontsize=7.6, color="#475569", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0, 102)
    ax.set_xlabel("Window Composition (% of Rows)", fontsize=9.5)
    ax.set_title("Top-3 Family Share Shift Across Windows", fontsize=11.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=2, fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "top3_family_shares.png", out_dir=out_dir)


def _pick_col(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _short_label(label: str, max_len: int = 26) -> str:
    txt = str(label)
    return txt if len(txt) <= max_len else txt[: max_len - 3] + "..."


def fig6_extended_model_comparison(ext_ms: pd.DataFrame, out_dir: Path = RESULTS_FIGURES_DIR) -> None:
    """Plot pooled temporal accuracy and Macro-F1 across extended models/ablations."""
    if ext_ms.empty:
        raise ValueError("extended_metrics_summary.csv is empty")

    model_col = _pick_col(ext_ms, ("model", "model_name", "variant", "name"))
    if model_col is None:
        raise ValueError("extended_metrics_summary.csv is missing a 'model' column")

    df = ext_ms.copy()
    if "regime" in df.columns and (df["regime"] == "temporal_le2016").any():
        df_temp = df[df["regime"] == "temporal_le2016"].copy()
    else:
        df_temp = df.copy()

    if "window" in df_temp.columns and (df_temp["window"] == "POOLED_2017_2020").any():
        pooled = df_temp[df_temp["window"] == "POOLED_2017_2020"].copy()
    elif "window" in df_temp.columns:
        first_win = str(df_temp["window"].iloc[0])
        pooled = df_temp[df_temp["window"] == first_win].copy()
    else:
        pooled = df_temp.copy()

    acc_col = _pick_col(pooled, ("acc_mean", "acc", "accuracy"))
    if acc_col is None:
        raise ValueError("extended_metrics_summary.csv is missing an accuracy column (expected 'acc_mean')")
    mf1_col = _pick_col(pooled, ("mf1_present_mean", "mf1_mean", "mf1_present", "macro_f1"))

    pooled = pooled.drop_duplicates(subset=[model_col]).copy()
    pooled[acc_col] = pd.to_numeric(pooled[acc_col], errors="coerce")
    pooled = pooled.dropna(subset=[acc_col])
    if pooled.empty:
        raise ValueError("No valid accuracy rows found in extended_metrics_summary.csv")

    pooled = pooled.sort_values(acc_col, ascending=True)
    if len(pooled) > 14:
        pooled = pooled.iloc[-14:].copy()

    models = [str(m) for m in pooled[model_col]]
    n_models = len(models)
    y = np.arange(n_models, dtype=float)
    palette = [C_BLUE, C_SKY, C_GREEN, C_ORANGE, C_VERMILION, C_PURPLE, C_GRAY]

    panel_h = max(3.6, 0.31 * n_models + 0.8)
    fig, axes = plt.subplots(2, 1, figsize=(6.8, panel_h * 2.0))

    acc_vals = pooled[acc_col].to_numpy(dtype=float)
    acc_lo_col = _pick_col(pooled, ("acc_date_ci_lo", "acc_ci_lo"))
    acc_hi_col = _pick_col(pooled, ("acc_date_ci_hi", "acc_ci_hi"))
    acc_sd_col = _pick_col(pooled, ("acc_std",))

    ax0 = axes[0]
    bar_cols = [palette[i % len(palette)] for i in range(n_models)]
    ax0.barh(y, acc_vals, height=0.58, color=bar_cols, edgecolor=C_DARK, linewidth=0.7, alpha=0.90, label="Pooled 2017-2020")

    acc_right_edge = acc_vals.copy()
    if acc_lo_col and acc_hi_col:
        lo_v = pd.to_numeric(pooled[acc_lo_col], errors="coerce").to_numpy(dtype=float)
        hi_v = pd.to_numeric(pooled[acc_hi_col], errors="coerce").to_numpy(dtype=float)
        valid_ci = np.isfinite(lo_v) & np.isfinite(hi_v)
        if valid_ci.any():
            err_lo = np.where(valid_ci, np.maximum(0.0, acc_vals - lo_v), 0.0)
            err_hi = np.where(valid_ci, np.maximum(0.0, hi_v - acc_vals), 0.0)
            ax0.errorbar(acc_vals[valid_ci], y[valid_ci], xerr=[err_lo[valid_ci], err_hi[valid_ci]], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
            acc_right_edge = np.where(valid_ci, np.maximum(acc_right_edge, hi_v), acc_right_edge)
    elif acc_sd_col:
        sd_v = pd.to_numeric(pooled[acc_sd_col], errors="coerce").to_numpy(dtype=float)
        valid_sd = np.isfinite(sd_v)
        if valid_sd.any():
            ax0.errorbar(acc_vals[valid_sd], y[valid_sd], xerr=sd_v[valid_sd], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
            acc_right_edge = np.where(valid_sd, np.maximum(acc_right_edge, acc_vals + sd_v), acc_right_edge)

    if "window" in df_temp.columns and (df_temp["window"] == "POOLED_2017_2020_excl_SMSreg").any():
        excl_map = (
            df_temp[df_temp["window"] == "POOLED_2017_2020_excl_SMSreg"]
            .drop_duplicates(subset=[model_col])
            .set_index(model_col)[acc_col]
            .to_dict()
        )
        ex_x, ex_y = [], []
        for yi, m in zip(y, models):
            if m in excl_map and np.isfinite(float(excl_map[m])):
                val = float(excl_map[m])
                ex_x.append(val)
                ex_y.append(yi)
        if ex_x:
            ax0.scatter(ex_x, ex_y, marker="D", s=38, color=C_ORANGE, edgecolor=C_DARK, zorder=5, label="Excl. SMSreg")
            ax0.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            for yi, val in zip(ex_y, ex_x):
                idx = int(np.where(y == yi)[0][0])
                acc_right_edge[idx] = max(acc_right_edge[idx], val)

    for yi, v, xr in zip(y, acc_vals, acc_right_edge):
        ax0.text(xr + 2.2, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold")

    ax0.set_yticks(y)
    ax0.set_yticklabels([_short_label(m) for m in models], fontsize=8.9)
    ax0.set_xlim(0, max(105.0, float(np.nanmax(acc_right_edge)) + 14.0))
    ax0.set_xlabel("Accuracy (%)")
    ax0.set_title("Pooled Accuracy (95% Date CI)")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = axes[1]
    if mf1_col is not None:
        mf1_vals = pd.to_numeric(pooled[mf1_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        ax1.barh(y, mf1_vals, height=0.58, color=C_GREEN, edgecolor=C_DARK, linewidth=0.7, alpha=0.88)
        mf1_right = mf1_vals.copy()
        mf1_lo_col = _pick_col(pooled, ("mf1_present_date_ci_lo", "mf1_ci_lo"))
        mf1_hi_col = _pick_col(pooled, ("mf1_present_date_ci_hi", "mf1_ci_hi"))
        if mf1_lo_col and mf1_hi_col:
            lo_f = pd.to_numeric(pooled[mf1_lo_col], errors="coerce").to_numpy(dtype=float)
            hi_f = pd.to_numeric(pooled[mf1_hi_col], errors="coerce").to_numpy(dtype=float)
            valid_f = np.isfinite(lo_f) & np.isfinite(hi_f)
            if valid_f.any():
                err_lo = np.where(valid_f, np.maximum(0.0, mf1_vals - lo_f), 0.0)
                err_hi = np.where(valid_f, np.maximum(0.0, hi_f - mf1_vals), 0.0)
                ax1.errorbar(mf1_vals[valid_f], y[valid_f], xerr=[err_lo[valid_f], err_hi[valid_f]], fmt="none", ecolor=C_DARK, elinewidth=1.4, capsize=3.5)
                mf1_right = np.where(valid_f, np.maximum(mf1_right, hi_f), mf1_right)
        for yi, v, xr in zip(y, mf1_vals, mf1_right):
            ax1.text(xr + 0.9, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.4, fontweight="bold")
        ax1.set_xlim(0, max(55.0, float(np.nanmax(mf1_right)) + 10.0))
        ax1.set_xlabel("Macro-F1 over Present Families (%)")
        ax1.set_title("Pooled Macro-F1 (95% Date CI)")
    else:
        ax1.text(0.5, 0.5, "Macro-F1 column unavailable", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
        ax1.set_title("Pooled Macro-F1")
    ax1.set_yticks(y)
    ax1.set_yticklabels([_short_label(m) for m in models], fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    sd_col = _pick_col(pooled, ("acc_std",))
    has_multi_seed = bool(
        sd_col is not None and pd.to_numeric(pooled[sd_col], errors="coerce").notna().any()
    )
    seed_note = "Multi-seed" if has_multi_seed else "Single-seed"
    fig.suptitle(
        f"Extended Benchmark: Temporal Model & Ablation Comparison\n(Pooled 2017-2020, {seed_note})",
        fontsize=11.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_fig(fig, "extended_model_comparison.png", out_dir=out_dir)


def _select_section(df: pd.DataFrame, keywords: Sequence[str]) -> pd.DataFrame:
    type_col = _pick_col(df, ("record_type", "section", "analysis", "metric_group", "kind", "task"))
    if type_col is None:
        return pd.DataFrame()
    vals = df[type_col].astype(str).str.lower()
    mask = np.zeros(len(df), dtype=bool)
    for kw in keywords:
        mask |= vals.str.contains(kw, na=False)
    return df[mask].copy()


def fig7_extended_calibration_rejection_aut(ext_ra: pd.DataFrame, out_dir: Path = RESULTS_FIGURES_DIR) -> None:
    """Plot extended probability calibration, risk-coverage rejection, and window-weighted AUT."""
    if ext_ra.empty:
        raise ValueError("extended_rejection_aut.csv is empty")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    palette = [C_BLUE, C_VERMILION, C_GREEN, C_ORANGE, C_PURPLE, C_SKY]

    # Panel 1: Probability Calibration (ECE / NLL)
    ax0 = axes[0]
    cal_df = _select_section(ext_ra, ("cal", "ece", "brier", "nll"))
    if cal_df.empty and "ece" in ext_ra.columns:
        cal_df = ext_ra[ext_ra["ece"].notna()].copy()
    ece_col = _pick_col(cal_df, ("ece", "ece_mean")) if not cal_df.empty else None
    nll_col = _pick_col(cal_df, ("nll", "nll_mean")) if not cal_df.empty else None
    cal_lbl_col = _pick_col(cal_df, ("calibration", "method", "model", "variant")) if not cal_df.empty else None
    if not cal_df.empty and (ece_col or nll_col) and cal_lbl_col:
        if "window" in cal_df.columns and (cal_df["window"] == "POOLED_2017_2020").any():
            cal_plot = cal_df[cal_df["window"] == "POOLED_2017_2020"].copy()
        else:
            cal_plot = cal_df.copy()
        metric_col = ece_col if ece_col is not None else nll_col
        assert metric_col is not None
        cal_plot[metric_col] = pd.to_numeric(cal_plot[metric_col], errors="coerce")
        cal_plot = cal_plot.dropna(subset=[metric_col])
        grp_col = cal_lbl_col
        if "model" in cal_plot.columns and grp_col != "model" and cal_plot["model"].nunique() > 1:
            short_m = cal_plot["model"].astype(str).str.replace("ET500_all172", "ET500", regex=False)
            short_c = (
                cal_plot[grp_col]
                .astype(str)
                .str.replace("TemperatureScaling_2016", "TS16", regex=False)
                .str.replace("OOF_Sigmoid_CV3", "OOF_Sig", regex=False)
                .str.replace("Uncalibrated", "Uncal", regex=False)
            )
            cal_plot["_label"] = short_m + "\n" + short_c
            grp_col = "_label"
        cal_agg = cal_plot.groupby(grp_col, sort=False)[metric_col].mean().reset_index()
        if len(cal_agg) > 6:
            cal_agg = cal_agg.iloc[:6]
        x = np.arange(len(cal_agg))
        vals = cal_agg[metric_col].to_numpy(dtype=float)
        cols = [palette[i % len(palette)] for i in range(len(cal_agg))]
        ax0.bar(x, vals, width=0.56, color=cols, edgecolor=C_DARK, linewidth=0.7)
        for xi, v in zip(x, vals):
            ax0.text(xi, v + max(0.01, 0.03 * float(np.nanmax(vals))), f"{v:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels([str(s) for s in cal_agg[grp_col]], fontsize=7.6, rotation=28, ha="right")
        ax0.set_ylim(0, max(0.1, float(np.nanmax(vals)) * 1.24))
        ax0.set_ylabel("ECE (lower is better)" if metric_col == ece_col else "NLL (lower is better)")
        ax0.set_title("Probability Calibration")
    else:
        ax0.text(0.5, 0.5, "No calibration rows\nin CSV", ha="center", va="center", transform=ax0.transAxes, color=C_GRAY)
        ax0.set_title("Probability Calibration")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panel 2: Risk-Coverage / Abstention Curve
    ax1 = axes[1]
    rej_df = _select_section(ext_ra, ("reject", "risk", "coverage", "aurc"))
    if rej_df.empty and "coverage" in ext_ra.columns:
        rej_df = ext_ra[ext_ra["coverage"].notna()].copy()
    cov_col = _pick_col(rej_df, ("coverage", "target_coverage", "cov")) if not rej_df.empty else None
    racc_col = _pick_col(rej_df, ("retained_acc", "acc", "acc_mean", "accuracy")) if not rej_df.empty else None
    if not rej_df.empty and cov_col and racc_col:
        rej_plot = rej_df.copy()
        if "window" in rej_plot.columns and (rej_plot["window"] == "POOLED_2017_2020").any():
            rej_plot = rej_plot[rej_plot["window"] == "POOLED_2017_2020"].copy()
        rej_plot[cov_col] = pd.to_numeric(rej_plot[cov_col], errors="coerce")
        rej_plot[racc_col] = pd.to_numeric(rej_plot[racc_col], errors="coerce")
        rej_plot = rej_plot.dropna(subset=[cov_col, racc_col])
        if not rej_plot.empty:
            if rej_plot[cov_col].max() <= 1.05:
                rej_plot["_cov_pct"] = rej_plot[cov_col] * 100.0
            else:
                rej_plot["_cov_pct"] = rej_plot[cov_col]
            if rej_plot[racc_col].max() <= 1.05:
                rej_plot["_acc_pct"] = rej_plot[racc_col] * 100.0
            else:
                rej_plot["_acc_pct"] = rej_plot[racc_col]
            series_col = _pick_col(rej_plot, ("model", "calibration", "method", "variant"))
            if series_col is None:
                rej_plot["_series"] = "model"
                series_col = "_series"
            aurc_col = _pick_col(rej_plot, ("aurc",))
            markers = ["o", "s", "^", "D", "v", "P"]
            for idx, (sname, grp) in enumerate(rej_plot.groupby(series_col, sort=False)):
                if idx >= 5:
                    break
                lbl = _short_label(str(sname), 20)
                if aurc_col and grp[aurc_col].notna().any():
                    lbl = f"{lbl} (AURC={float(grp[aurc_col].dropna().iloc[0]):.3f})"
                g = grp.groupby("_cov_pct", as_index=False)["_acc_pct"].mean().sort_values("_cov_pct")
                ax1.plot(
                    g["_cov_pct"],
                    g["_acc_pct"],
                    marker=markers[idx % len(markers)],
                    linewidth=2.0,
                    markersize=5,
                    color=palette[idx % len(palette)],
                    label=lbl,
                )
            ax1.set_xlim(0, 105)
            ax1.set_ylim(0, 102)
            ax1.set_xlabel("Coverage (% Retained)")
            ax1.set_ylabel("Retained Accuracy (%)")
            ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            ax1.set_title("Risk-Coverage Abstention")
        else:
            ax1.text(0.5, 0.5, "No rejection curve\npoints", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
            ax1.set_title("Risk-Coverage Abstention")
    else:
        ax1.text(0.5, 0.5, "No rejection rows\nin CSV", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
        ax1.set_title("Risk-Coverage Abstention")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 3: Window-Weighted AUT
    ax2 = axes[2]
    aut_df = _select_section(ext_ra, ("aut",))
    if aut_df.empty and _pick_col(ext_ra, ("aut", "aut_acc", "aut_mean")) is not None:
        col_aut = _pick_col(ext_ra, ("aut", "aut_acc", "aut_mean"))
        assert col_aut is not None
        aut_df = ext_ra[ext_ra[col_aut].notna()].copy()
    aut_val_col = _pick_col(aut_df, ("aut_acc", "aut_mean", "aut", "acc", "value")) if not aut_df.empty else None
    if not aut_df.empty and aut_val_col:
        aut_plot = aut_df.copy()
        if "scope" in aut_plot.columns and (aut_plot["scope"] == "all").any():
            aut_plot = aut_plot[aut_plot["scope"] == "all"].copy()
        aut_plot[aut_val_col] = pd.to_numeric(aut_plot[aut_val_col], errors="coerce")
        aut_plot = aut_plot.dropna(subset=[aut_val_col])
        if not aut_plot.empty:
            if aut_plot[aut_val_col].max() <= 1.05:
                aut_plot["_aut_pct"] = aut_plot[aut_val_col] * 100.0
            else:
                aut_plot["_aut_pct"] = aut_plot[aut_val_col]
            x_col = _pick_col(aut_plot, ("model", "scope", "window", "variant"))
            w_col = _pick_col(aut_plot, ("weighting", "aut_weighting", "method"))
            if x_col is None:
                aut_plot["_x"] = "AUT"
                x_col = "_x"
            cats = list(dict.fromkeys(aut_plot[x_col].astype(str)))[:5]
            aut_plot = aut_plot[aut_plot[x_col].astype(str).isin(cats)]
            x = np.arange(len(cats))
            if w_col and aut_plot[w_col].nunique() > 1:
                weights = list(dict.fromkeys(aut_plot[w_col].astype(str)))[:3]
                bar_w = 0.72 / len(weights)
                for wi, wname in enumerate(weights):
                    sub = aut_plot[aut_plot[w_col].astype(str) == wname].groupby(x_col, sort=False)["_aut_pct"].mean()
                    vals = [float(sub.get(c, np.nan)) for c in cats]
                    offs = (wi - (len(weights) - 1) / 2.0) * bar_w
                    ax2.bar(x + offs, vals, width=bar_w, color=palette[wi % len(palette)], edgecolor=C_DARK, linewidth=0.65, label=wname)
                ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
            else:
                sub = aut_plot.groupby(x_col, sort=False)["_aut_pct"].mean()
                vals = [float(sub.get(c, np.nan)) for c in cats]
                ax2.bar(x, vals, width=0.52, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7)
            ax2.set_xticks(x)
            ax2.set_xticklabels([_short_label(c, 15) for c in cats], fontsize=7.8, rotation=24, ha="right")
            vmax = float(np.nanmax(aut_plot["_aut_pct"]))
            ax2.set_ylim(0, max(55.0, vmax * 1.25))
            ax2.set_ylabel("AUT Accuracy (%)")
            ax2.set_title("Area Under Time (AUT, All)")
        else:
            ax2.text(0.5, 0.5, "No valid AUT rows", ha="center", va="center", transform=ax2.transAxes, color=C_GRAY)
            ax2.set_title("Area Under Time (AUT)")
    else:
        ax2.text(0.5, 0.5, "No AUT rows\nin CSV", ha="center", va="center", transform=ax2.transAxes, color=C_GRAY)
        ax2.set_title("Area Under Time (AUT)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Extended Benchmark: Probability Calibration, Risk-Coverage Rejection, and AUT", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_fig(fig, "extended_calibration_rejection_aut.png", out_dir=out_dir)


# Measured baseline per-seed reference times (RFECV 87.5s + model fit, seconds)
# used only when fast_timing_log.csv does not supply baseline rows.
_BASELINE_REF_S_PER_SEED: dict[str, float] = {
    "ET18": 88.1,
    "RF100": 89.4,
    "XGBoost": 128.7,
    "LightGBM": 129.6,
}

_FAST_SHORT_LABELS: dict[str, str] = {
    "ET200_u_exact_172": "ET200 exact",
    "ET200_u_p05_sel_mdi": "ET200 p0.5 MDI",
    "ET200_u_tfidf": "ET200 TF-IDF",
    "RF200_u_p05_tfidf": "RF200 p0.5 TF-IDF",
    "KNN5_cos_perms_u": "kNN5 cos",
    "XGB_u_exact_b64": "XGB b64",
    "FastDriftBlend": "FastDriftBlend",
    "LightGBM": "LGB (base)",
    "XGBoost": "XGB (base)",
    "ET18": "ET18 (base)",
    "RF100": "RF100 (base)",
}


def _short_fast_label(name: str) -> str:
    txt = str(name)
    if txt in _FAST_SHORT_LABELS:
        return _FAST_SHORT_LABELS[txt]
    return _short_label(txt, max_len=18)


def _extract_model_seconds_per_seed(fast_tm: pd.DataFrame) -> dict[str, float]:
    """Extract mean wall-clock seconds per seed for each model from fast_timing_log.csv."""
    if fast_tm.empty:
        return {}
    model_col = _pick_col(fast_tm, ("model", "model_name", "variant", "name"))
    if model_col is None:
        return {}

    df = fast_tm.copy()
    if "regime" in df.columns and (df["regime"] == "temporal_le2016").any():
        df = df[df["regime"] == "temporal_le2016"].copy()

    # Drop generic non-model selector/overhead rows when matching model names.
    df = df[df[model_col].notna()].copy()
    if df.empty:
        return {}

    per_seed_col = _pick_col(
        df,
        ("total_s_per_seed", "sec_per_seed", "s_per_seed", "wall_s_per_seed", "mean_total_s", "mean_s"),
    )
    total_col = _pick_col(df, ("total_s", "total_sec", "wall_s", "seconds", "elapsed_s"))
    component_cols = [
        c for c in ("selector_s", "transform_s", "fit_s", "predict_s", "blend_s") if c in df.columns
    ]

    if per_seed_col is not None:
        df["_sec"] = pd.to_numeric(df[per_seed_col], errors="coerce")
        used_total_agg = False
    elif total_col is not None:
        df["_sec"] = pd.to_numeric(df[total_col], errors="coerce")
        used_total_agg = True
    elif component_cols:
        df["_sec"] = sum(pd.to_numeric(df[c], errors="coerce").fillna(0.0) for c in component_cols)
        used_total_agg = True
    else:
        return {}

    df = df.dropna(subset=["_sec"])
    if df.empty:
        return {}

    if "seed" in df.columns:
        per_model_seed = df.groupby([model_col, "seed"], as_index=False)["_sec"].sum()
        agg = per_model_seed.groupby(model_col)["_sec"].mean()
    else:
        # If there are stage rows (selector/fit/predict) per model, sum them per model.
        if _pick_col(df, ("stage", "phase", "step")) is not None:
            agg = df.groupby(model_col)["_sec"].sum()
        else:
            agg = df.groupby(model_col)["_sec"].mean()
        if used_total_agg and "n_seeds" in df.columns:
            n_seeds = pd.to_numeric(df.groupby(model_col)["n_seeds"].first(), errors="coerce")
            agg = agg / n_seeds.where(n_seeds > 0, 1.0)

    return {str(k): float(v) for k, v in agg.items() if np.isfinite(v) and v >= 0.0}


def _extract_temporal_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per model with pooled acc, excl_SMSreg acc, and pooled Macro-F1."""
    if df.empty:
        return pd.DataFrame(columns=["model", "acc", "excl_smsreg", "mf1"])
    model_col = _pick_col(df, ("model", "model_name", "variant", "name"))
    acc_col = _pick_col(df, ("acc_mean", "acc", "accuracy"))
    if model_col is None or acc_col is None:
        return pd.DataFrame(columns=["model", "acc", "excl_smsreg", "mf1"])

    mf1_col = _pick_col(df, ("mf1_present_mean", "mf1_mean", "mf1_present", "macro_f1"))
    excl_col = _pick_col(df, ("acc_excl_smsreg_mean", "acc_excl_smsreg", "excl_smsreg_acc"))

    sub = df.copy()
    if "regime" in sub.columns and (sub["regime"] == "temporal_le2016").any():
        sub = sub[sub["regime"] == "temporal_le2016"].copy()

    if "window" in sub.columns and (sub["window"] == "POOLED_2017_2020").any():
        pooled = sub[sub["window"] == "POOLED_2017_2020"].drop_duplicates(subset=[model_col]).copy()
    elif "window" in sub.columns:
        first_win = str(sub["window"].iloc[0])
        pooled = sub[sub["window"] == first_win].drop_duplicates(subset=[model_col]).copy()
    else:
        pooled = sub.drop_duplicates(subset=[model_col]).copy()

    excl_map: dict[str, float] = {}
    if "window" in sub.columns and (sub["window"] == "POOLED_2017_2020_excl_SMSreg").any():
        ex_rows = sub[sub["window"] == "POOLED_2017_2020_excl_SMSreg"].drop_duplicates(subset=[model_col])
        for _, r in ex_rows.iterrows():
            val = pd.to_numeric(r[acc_col], errors="coerce")
            if np.isfinite(val):
                excl_map[str(r[model_col])] = float(val)
    elif excl_col is not None:
        for _, r in pooled.iterrows():
            val = pd.to_numeric(r[excl_col], errors="coerce")
            if np.isfinite(val):
                excl_map[str(r[model_col])] = float(val)

    rows = []
    for _, r in pooled.iterrows():
        m = str(r[model_col])
        acc = pd.to_numeric(r[acc_col], errors="coerce")
        if not np.isfinite(acc):
            continue
        mf1 = pd.to_numeric(r[mf1_col], errors="coerce") if mf1_col is not None else np.nan
        rows.append(
            {
                "model": m,
                "acc": float(acc),
                "excl_smsreg": excl_map.get(m, np.nan),
                "mf1": float(mf1) if np.isfinite(mf1) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _pareto_frontier(xs: Sequence[float], ys: Sequence[float]) -> tuple[list[float], list[float]]:
    """Return non-dominated frontier points maximizing y while minimizing x."""
    pts = sorted(
        ((float(x), float(y)) for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y) and x > 0),
        key=lambda p: (p[0], -p[1]),
    )
    fx: list[float] = []
    fy: list[float] = []
    best_y = -np.inf
    for x, y in pts:
        if y > best_y:
            fx.append(x)
            fy.append(y)
            best_y = y
    return fx, fy


def _annotate_non_overlapping(
    ax: plt.Axes,
    items: list[tuple[float, float, str, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Place concise labels in normalized (log10-x, linear-y) space without collisions."""
    if not items:
        return
    lx0, lx1 = np.log10(xlim[0]), np.log10(xlim[1])
    ly0, ly1 = ylim[0], ylim[1]
    span_x = max(1e-9, lx1 - lx0)
    span_y = max(1e-9, ly1 - ly0)

    def to_norm(x: float, y: float) -> tuple[float, float]:
        return (np.log10(max(x, xlim[0])) - lx0) / span_x, (y - ly0) / span_y

    def to_data(nx: float, ny: float) -> tuple[float, float]:
        return float(10.0 ** (lx0 + nx * span_x)), float(ly0 + ny * span_y)

    # Candidate relative offsets in normalized axes space.
    offsets = [
        (0.032, 0.055),
        (0.032, -0.075),
        (-0.032, 0.055),
        (-0.032, -0.075),
        (0.035, 0.115),
        (0.035, -0.125),
        (-0.035, 0.115),
        (-0.035, -0.125),
        (0.045, 0.175),
        (0.045, -0.185),
        (-0.045, 0.175),
        (-0.045, -0.185),
        (0.075, 0.015),
        (-0.075, 0.015),
    ]

    placed_boxes: list[tuple[float, float, float, float]] = []
    # Sort by x then y so labels stay deterministic and fan outward cleanly.
    ordered = sorted(items, key=lambda t: (np.log10(max(t[0], xlim[0])), t[1]))
    point_norms = [to_norm(t[0], t[1]) for t in ordered]

    for idx, (x, y, text, color) in enumerate(ordered):
        px, py = point_norms[idx]
        w = max(0.09, 0.0135 * len(text) + 0.022)
        h = 0.060

        best_score = np.inf
        best_nx, best_ny = float(np.clip(px + 0.03, 0.02, 0.98 - w)), float(np.clip(py + 0.05, 0.03, 0.97 - h))
        for dx, dy in offsets:
            cx = (px + dx) if dx >= 0 else (px + dx - w)
            cy = (py + dy) if dy >= 0 else (py + dy - h)
            # Keep box inside axes with padding.
            nx0 = float(np.clip(cx, 0.02, 0.98 - w))
            ny0 = float(np.clip(cy, 0.03, 0.97 - h))
            nx1, ny1 = nx0 + w, ny0 + h

            overlap = 0.0
            for bx0, by0, bx1, by1 in placed_boxes:
                ox = max(0.0, min(nx1, bx1) - max(nx0, bx0))
                oy = max(0.0, min(ny1, by1) - max(ny0, by0))
                overlap += ox * oy * 180.0
            # Penalize covering ANY data marker (including its own).
            for ox_p, oy_p in point_norms:
                if nx0 - 0.022 <= ox_p <= nx1 + 0.022 and ny0 - 0.026 <= oy_p <= ny1 + 0.026:
                    overlap += 6.0
            dist = float(np.hypot((nx0 + 0.5 * w) - px, (ny0 + 0.5 * h) - py))
            score = overlap + dist
            if score < best_score:
                best_score = score
                best_nx, best_ny = nx0, ny0

        # Resolve any remaining overlap with a short vertical nudge pass.
        for _ in range(12):
            nx0, ny0, nx1, ny1 = best_nx, best_ny, best_nx + w, best_ny + h
            hit = False
            for bx0, by0, bx1, by1 in placed_boxes:
                if min(nx1, bx1) > max(nx0, bx0) and min(ny1, by1) > max(ny0, by0):
                    hit = True
                    push_up = by1 + 0.015
                    push_dn = by0 - h - 0.015
                    if push_up + h <= 0.97:
                        best_ny = push_up
                    elif push_dn >= 0.03:
                        best_ny = push_dn
                    else:
                        best_nx = float(np.clip(best_nx + 0.04, 0.02, 0.98 - w))
                    break
            if not hit:
                break

        placed_boxes.append((best_nx, best_ny, best_nx + w, best_ny + h))
        tx, ty = to_data(best_nx + 0.5 * w, best_ny + 0.5 * h)
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(tx, ty),
            fontsize=7.1,
            fontweight="bold",
            color=color,
            va="center",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", linewidth=0.75, shrinkA=2, shrinkB=5),
            zorder=6,
        )


def fig8_fast_speed_vs_accuracy(
    fast_ms: pd.DataFrame,
    fast_tm: pd.DataFrame,
    base_ms: pd.DataFrame | None = None,
    out_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    """Plot 2-panel Pareto comparison of wall-clock time per seed vs. accuracy and Macro-F1."""
    if fast_ms.empty:
        raise ValueError("fast_metrics_summary.csv is empty")
    if fast_tm.empty:
        raise ValueError("fast_timing_log.csv is empty")

    fast_metrics = _extract_temporal_metrics(fast_ms)
    if fast_metrics.empty:
        raise ValueError("No valid temporal metric rows found in fast_metrics_summary.csv")

    tm_map = _extract_model_seconds_per_seed(fast_tm)
    if not tm_map:
        raise ValueError("No valid timing rows found in fast_timing_log.csv")

    fast_rows = []
    for _, r in fast_metrics.iterrows():
        m = str(r["model"])
        t = tm_map.get(m, np.nan)
        if not np.isfinite(t):
            continue
        # Ensure strictly positive x for log-scale plotting (e.g. 0s blend overhead).
        fast_rows.append(
            {
                "model": m,
                "label": _short_fast_label(m),
                "sec": max(float(t), 0.1),
                "acc": float(r["acc"]),
                "excl": float(r["excl_smsreg"]),
                "mf1": float(r["mf1"]),
                "is_base": False,
            }
        )
    if not fast_rows:
        raise ValueError("No overlapping model names between fast_metrics_summary.csv and fast_timing_log.csv")

    base_rows = []
    used_ref_times = False
    if base_ms is not None and not base_ms.empty:
        base_metrics = _extract_temporal_metrics(base_ms)
        target_bases = ("ET18", "RF100", "LightGBM", "XGBoost")
        for _, r in base_metrics.iterrows():
            m = str(r["model"])
            if m not in target_bases:
                continue
            if m in tm_map and tm_map[m] > 0:
                t = tm_map[m]
            elif m in _BASELINE_REF_S_PER_SEED:
                t = _BASELINE_REF_S_PER_SEED[m]
                used_ref_times = True
            else:
                continue
            base_rows.append(
                {
                    "model": m,
                    "label": _short_fast_label(m),
                    "sec": max(float(t), 0.1),
                    "acc": float(r["acc"]),
                    "excl": float(r["excl_smsreg"]),
                    "mf1": float(r["mf1"]),
                    "is_base": True,
                }
            )

    all_rows = fast_rows + base_rows
    all_secs = [r["sec"] for r in all_rows]
    x_lo = max(0.08, min(all_secs) * 0.55)
    x_hi = max(all_secs) * 2.15

    # Y limits with generous breathing room for labels.
    acc_vals = [v for r in all_rows for v in (r["acc"], r["excl"]) if np.isfinite(v)]
    y_acc_lo = max(0.0, min(acc_vals) - 6.0)
    y_acc_hi = min(102.0, max(acc_vals) + 10.0)

    mf1_vals = [r["mf1"] for r in all_rows if np.isfinite(r["mf1"])]
    if mf1_vals:
        y_mf1_lo = max(0.0, min(mf1_vals) - 4.0)
        y_mf1_hi = min(102.0, max(mf1_vals) + 6.0)
    else:
        y_mf1_lo, y_mf1_hi = 0.0, 40.0

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))

    # Panel (a): Wall-clock time per seed vs. Pooled & excl_SMSreg Accuracy
    ax0 = axes[0]
    for r in fast_rows:
        if np.isfinite(r["excl"]):
            ax0.plot([r["sec"], r["sec"]], [r["acc"], r["excl"]], color=C_SKY, linewidth=1.2, linestyle=":", zorder=2)
    for r in base_rows:
        if np.isfinite(r["excl"]):
            ax0.plot([r["sec"], r["sec"]], [r["acc"], r["excl"]], color=C_GRAY, linewidth=1.0, linestyle=":", zorder=2)

    fx_a = [r["sec"] for r in fast_rows]
    fy_a = [r["acc"] for r in fast_rows]
    ax0.scatter(fx_a, fy_a, s=68, marker="o", color=C_BLUE, edgecolor=C_DARK, linewidth=0.8, zorder=4, label="Fast: Pooled 2017-2020")

    fex_x = [r["sec"] for r in fast_rows if np.isfinite(r["excl"])]
    fex_y = [r["excl"] for r in fast_rows if np.isfinite(r["excl"])]
    if fex_x:
        ax0.scatter(fex_x, fex_y, s=60, marker="D", color=C_ORANGE, edgecolor=C_DARK, linewidth=0.8, zorder=4, label="Fast: Excl. SMSreg")

    if base_rows:
        ax0.scatter(
            [r["sec"] for r in base_rows],
            [r["acc"] for r in base_rows],
            s=70,
            marker="s",
            facecolor="#FFFFFF",
            edgecolor=C_VERMILION,
            linewidth=1.5,
            zorder=4,
            label="Baseline: Pooled 2017-2020",
        )
        bex_x = [r["sec"] for r in base_rows if np.isfinite(r["excl"])]
        bex_y = [r["excl"] for r in base_rows if np.isfinite(r["excl"])]
        if bex_x:
            ax0.scatter(
                bex_x,
                bex_y,
                s=58,
                marker="D",
                facecolor="#FFFFFF",
                edgecolor=C_PURPLE,
                linewidth=1.4,
                zorder=4,
                label="Baseline: Excl. SMSreg",
            )

    pf_x, pf_y = _pareto_frontier([r["sec"] for r in all_rows], [r["acc"] for r in all_rows])
    if len(pf_x) >= 2:
        ax0.plot(pf_x, pf_y, color=C_GREEN, linestyle="--", linewidth=1.6, alpha=0.85, zorder=3, label="Pooled Pareto frontier")

    ax0.set_xscale("log")
    ax0.set_xlim(x_lo, x_hi)
    ax0.set_ylim(y_acc_lo, y_acc_hi)
    ax0.set_xlabel("Wall-Clock Time per Seed (s, log scale)")
    ax0.set_ylabel("Temporal Accuracy (%)")
    ax0.set_title("(a) Speed vs. Pooled & Excl. SMSreg Accuracy")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    lbl_items_a = []
    for r in all_rows:
        anchor_y = r["excl"] if np.isfinite(r["excl"]) and r["excl"] > r["acc"] else r["acc"]
        lbl_items_a.append((r["sec"], anchor_y, r["label"], C_DARK if not r["is_base"] else C_VERMILION))
    _annotate_non_overlapping(ax0, lbl_items_a, (x_lo, x_hi), (y_acc_lo, y_acc_hi))

    # Panel (b): Wall-clock time per seed vs. Pooled Macro-F1
    ax1 = axes[1]
    if mf1_vals:
        f_mf1 = [r for r in fast_rows if np.isfinite(r["mf1"])]
        b_mf1 = [r for r in base_rows if np.isfinite(r["mf1"])]
        if f_mf1:
            ax1.scatter(
                [r["sec"] for r in f_mf1],
                [r["mf1"] for r in f_mf1],
                s=68,
                marker="o",
                color=C_BLUE,
                edgecolor=C_DARK,
                linewidth=0.8,
                zorder=4,
            )
        if b_mf1:
            ax1.scatter(
                [r["sec"] for r in b_mf1],
                [r["mf1"] for r in b_mf1],
                s=70,
                marker="s",
                facecolor="#FFFFFF",
                edgecolor=C_VERMILION,
                linewidth=1.5,
                zorder=4,
            )
        pf2_x, pf2_y = _pareto_frontier(
            [r["sec"] for r in f_mf1 + b_mf1],
            [r["mf1"] for r in f_mf1 + b_mf1],
        )
        if len(pf2_x) >= 2:
            ax1.plot(pf2_x, pf2_y, color=C_GREEN, linestyle="--", linewidth=1.6, alpha=0.85, zorder=3)
        lbl_items_b = [
            (r["sec"], r["mf1"], r["label"], C_DARK if not r["is_base"] else C_VERMILION)
            for r in f_mf1 + b_mf1
        ]
        _annotate_non_overlapping(ax1, lbl_items_b, (x_lo, x_hi), (y_mf1_lo, y_mf1_hi))
    else:
        ax1.text(0.5, 0.5, "Macro-F1 column unavailable", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)

    ax1.set_xscale("log")
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_mf1_lo, y_mf1_hi)
    ax1.set_xlabel("Wall-Clock Time per Seed (s, log scale)")
    ax1.set_ylabel("Pooled Macro-F1 (%)")
    ax1.set_title("(b) Speed vs. Pooled Macro-F1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    handles, labels = ax0.get_legend_handles_labels()
    fig.suptitle("Fast Track vs. Baseline: Speed-Accuracy Pareto Frontier (Temporal 2017-2020)", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=min(5, max(1, len(labels))),
        fontsize=8.2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
    )
    if used_ref_times:
        fig.text(
            0.5,
            -0.015,
            "Note: Plot uses single-model baseline probe refs (RFECV 87.5s + fit); CSV speedup_x divides 5-model suite time (181.75s/seed).",
            ha="center",
            va="top",
            fontsize=7.4,
            color="#475569",
        )
    save_fig(fig, "fast_speed_vs_accuracy.png", out_dir=out_dir)


def run_baseline_figures(tables_dir: Path = TABLES_DIR, out_dir: Path = OUT_DIR) -> None:
    ms = pd.read_csv(tables_dir / "metrics_summary.csv")
    fc = pd.read_csv(tables_dir / "family_matched_control_summary.csv")
    dg = pd.read_csv(tables_dir / "date_grouped_control_summary.csv")
    lad = pd.read_csv(tables_dir / "dedup_decomposition_ladder.csv")
    r3e = pd.read_csv(tables_dir / "et18_vs_et500.csv")
    r3s = pd.read_csv(tables_dir / "june15_2018_scenarios.csv")
    t3 = pd.read_csv(tables_dir / "top_family_shares.csv")

    fig1_et18_regimes(ms, out_dir=out_dir)
    fig2_dedup_ladder(ms, fc, dg, lad, out_dir=out_dir)
    fig3_et18_vs_et500(r3e, out_dir=out_dir)
    fig4_june15_scenarios(ms, r3s, out_dir=out_dir)
    fig5_top3_family_share(t3, out_dir=out_dir)


def run_extended_figures(
    tables_dir: Path = TABLES_DIR,
    out_dir: Path = RESULTS_FIGURES_DIR,
    *,
    require: bool = True,
) -> bool:
    ext_ms_path = tables_dir / "extended_metrics_summary.csv"
    ext_ra_path = tables_dir / "extended_rejection_aut.csv"
    missing = [str(p) for p in (ext_ms_path, ext_ra_path) if not p.exists()]
    if missing:
        if require:
            raise FileNotFoundError(f"Extended figure inputs missing: {', '.join(missing)}")
        print(
            "Notice: skipping extended figures because extended CSVs are not present "
            f"({', '.join(Path(m).name for m in missing)})."
        )
        return False

    ext_ms = pd.read_csv(ext_ms_path)
    ext_ra = pd.read_csv(ext_ra_path)
    fig6_extended_model_comparison(ext_ms, out_dir=out_dir)
    fig7_extended_calibration_rejection_aut(ext_ra, out_dir=out_dir)
    return True


def run_fast_figures(
    tables_dir: Path = TABLES_DIR,
    out_dir: Path = RESULTS_FIGURES_DIR,
    *,
    require: bool = True,
) -> bool:
    fast_ms_path = tables_dir / "fast_metrics_summary.csv"
    fast_tm_path = tables_dir / "fast_timing_log.csv"
    missing = [str(p) for p in (fast_ms_path, fast_tm_path) if not p.exists()]
    if missing:
        if require:
            raise FileNotFoundError(f"Fast figure inputs missing: {', '.join(missing)}")
        print(
            "Notice: skipping fast figures because fast CSVs are not present "
            f"({', '.join(Path(m).name for m in missing)})."
        )
        return False

    fast_ms = pd.read_csv(fast_ms_path)
    fast_tm = pd.read_csv(fast_tm_path)
    base_ms_path = tables_dir / "metrics_summary.csv"
    base_ms = pd.read_csv(base_ms_path) if base_ms_path.exists() else None
    fig8_fast_speed_vs_accuracy(fast_ms, fast_tm, base_ms=base_ms, out_dir=out_dir)
    return True


def _lookup_metric_triplet(
    df: pd.DataFrame | None,
    *,
    model: str,
    regime: str,
    window: str,
    mean_col: str,
    lo_col: str,
    hi_col: str,
) -> tuple[float, float, float]:
    if df is None or df.empty or "model" not in df.columns:
        return np.nan, np.nan, np.nan
    sub = df[df["model"].astype(str) == model]
    if "regime" in sub.columns:
        sub = sub[sub["regime"].astype(str) == regime]
    if "window" in sub.columns:
        sub = sub[sub["window"].astype(str) == window]
    if sub.empty or mean_col not in sub.columns:
        return np.nan, np.nan, np.nan
    row = sub.iloc[0]
    m = pd.to_numeric(row.get(mean_col), errors="coerce")
    lo = pd.to_numeric(row.get(lo_col), errors="coerce") if lo_col in sub.columns else np.nan
    hi = pd.to_numeric(row.get(hi_col), errors="coerce") if hi_col in sub.columns else np.nan
    return (
        float(m) if np.isfinite(m) else np.nan,
        float(lo) if np.isfinite(lo) else np.nan,
        float(hi) if np.isfinite(hi) else np.nan,
    )


def _lookup_et500_all172_metrics(
    et18_vs_et500: pd.DataFrame | None,
    ext_ms: pd.DataFrame | None,
) -> dict[str, tuple[float, float, float]] | None:
    empty_t = (np.nan, np.nan, np.nan)
    dedup_t = _lookup_metric_triplet(
        ext_ms,
        model="ET500_all172",
        regime="dedup_temporal_le2016",
        window="POOLED_2017_2020",
        mean_col="acc_mean",
        lo_col="acc_date_ci_lo",
        hi_col="acc_date_ci_hi",
    )
    if et18_vs_et500 is not None and not et18_vs_et500.empty and "model" in et18_vs_et500.columns:
        sub = et18_vs_et500[et18_vs_et500["model"].astype(str) == "ET500_all172"]
        if not sub.empty:
            r = sub.iloc[0]
            return {
                "pooled_acc": (
                    float(pd.to_numeric(r.get("acc_mean"), errors="coerce")),
                    float(pd.to_numeric(r.get("acc_date_ci_lo"), errors="coerce")),
                    float(pd.to_numeric(r.get("acc_date_ci_hi"), errors="coerce")),
                ),
                "excl_smsreg": (
                    float(pd.to_numeric(r.get("acc_excl_smsreg_mean"), errors="coerce")),
                    float(pd.to_numeric(r.get("acc_excl_smsreg_date_ci_lo"), errors="coerce")),
                    float(pd.to_numeric(r.get("acc_excl_smsreg_date_ci_hi"), errors="coerce")),
                ),
                "pooled_mf1": (
                    float(pd.to_numeric(r.get("mf1_mean"), errors="coerce")),
                    float(pd.to_numeric(r.get("mf1_date_ci_lo"), errors="coerce")),
                    float(pd.to_numeric(r.get("mf1_date_ci_hi"), errors="coerce")),
                ),
                "dedup_acc": dedup_t,
            }
    if ext_ms is not None and not ext_ms.empty and "model" in ext_ms.columns:
        pooled_t = _lookup_metric_triplet(
            ext_ms,
            model="ET500_all172",
            regime="temporal_le2016",
            window="POOLED_2017_2020",
            mean_col="acc_mean",
            lo_col="acc_date_ci_lo",
            hi_col="acc_date_ci_hi",
        )
        if np.isfinite(pooled_t[0]):
            return {
                "pooled_acc": pooled_t,
                "excl_smsreg": _lookup_metric_triplet(
                    ext_ms,
                    model="ET500_all172",
                    regime="temporal_le2016",
                    window="POOLED_2017_2020_excl_SMSreg",
                    mean_col="acc_mean",
                    lo_col="acc_date_ci_lo",
                    hi_col="acc_date_ci_hi",
                ),
                "pooled_mf1": _lookup_metric_triplet(
                    ext_ms,
                    model="ET500_all172",
                    regime="temporal_le2016",
                    window="POOLED_2017_2020",
                    mean_col="mf1_present_mean",
                    lo_col="mf1_present_date_ci_lo",
                    hi_col="mf1_present_date_ci_hi",
                ),
                "dedup_acc": dedup_t,
            }
    return None


def _select_v2_models_for_track(
    v2_ms: pd.DataFrame,
    track_name: str,
    preferred: Sequence[str],
    max_models: int = 3,
) -> list[str]:
    if v2_ms.empty or "model" not in v2_ms.columns:
        return []
    sub = v2_ms
    if "track" in sub.columns:
        sub = sub[sub["track"].astype(str) == track_name]
    if "regime" in sub.columns and (sub["regime"].astype(str) == "temporal_le2016").any():
        sub = sub[sub["regime"].astype(str) == "temporal_le2016"]
    available = list(dict.fromkeys(str(m) for m in sub["model"].dropna()))
    chosen = [m for m in preferred if m in available]
    if len(chosen) < max_models:
        for m in available:
            if m not in chosen:
                chosen.append(m)
                if len(chosen) >= max_models:
                    break
    return chosen


_V2_MODEL_LABELS: dict[str, str] = {
    "ET18": "ET18 (base)",
    "ET500_all172": "ET500_all172 (base)",
    "FastDriftBlend": "FastDriftBlend (base)",
    "ET500_rich182": "ET500_rich182",
    "RF500_tfidf_u": "RF500_tfidf_u",
    "DriftStack_v2_expcv": "DriftStack_v2_expcv",
    "DriftStack_v2_recency_expcv": "DriftStack_v2_recency",
    "DriftBlend_v2_equal": "DriftBlend_v2_equal",
    "DriftStack_v2_RegSLD_pooled": "RegSLD (pooled)",
    "DriftStack_v2_RegSLD_perwin": "RegSLD (per-win)",
    "DriftStack_v2_RLLS_pooled": "RLLS (pooled)",
    "DriftStack_v2_RLLS_perwin": "RLLS (per-win)",
    "ET500_rich182_RegSLD_pooled": "ET500_rich RegSLD",
}


def _v2_short_model(name: str) -> str:
    return _V2_MODEL_LABELS.get(str(name), _short_label(str(name), max_len=24))


def fig9_v2_inductive_and_shift_comparison(
    v2_ms: pd.DataFrame,
    *,
    base_ms: pd.DataFrame | None = None,
    et18_vs_et500: pd.DataFrame | None = None,
    fast_ms: pd.DataFrame | None = None,
    ext_ms: pd.DataFrame | None = None,
    out_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    """Plot Canonical Baselines vs. Track 1 Inductive vs. Track 2 Label-Shift across 4 metrics."""
    if v2_ms.empty:
        raise ValueError("v2_metrics_summary.csv is empty")

    entries: list[dict[str, object]] = []

    def _from_standard_df(df: pd.DataFrame, model_name: str, group: str, color: str) -> dict[str, object] | None:
        pooled_acc = _lookup_metric_triplet(
            df, model=model_name, regime="temporal_le2016", window="POOLED_2017_2020",
            mean_col="acc_mean", lo_col="acc_date_ci_lo", hi_col="acc_date_ci_hi",
        )
        if not np.isfinite(pooled_acc[0]):
            return None
        return {
            "group": group,
            "model": model_name,
            "label": _v2_short_model(model_name),
            "color": color,
            "pooled_acc": pooled_acc,
            "excl_smsreg": _lookup_metric_triplet(
                df, model=model_name, regime="temporal_le2016", window="POOLED_2017_2020_excl_SMSreg",
                mean_col="acc_mean", lo_col="acc_date_ci_lo", hi_col="acc_date_ci_hi",
            ),
            "pooled_mf1": _lookup_metric_triplet(
                df, model=model_name, regime="temporal_le2016", window="POOLED_2017_2020",
                mean_col="mf1_present_mean", lo_col="mf1_present_date_ci_lo", hi_col="mf1_present_date_ci_hi",
            ),
            "dedup_acc": _lookup_metric_triplet(
                df, model=model_name, regime="dedup_temporal_le2016", window="POOLED_2017_2020",
                mean_col="acc_mean", lo_col="acc_date_ci_lo", hi_col="acc_date_ci_hi",
            ),
        }

    # Group 1: Canonical Baselines
    if base_ms is not None and not base_ms.empty:
        row_et18 = _from_standard_df(base_ms, "ET18", "Canonical Baselines", C_GRAY)
        if row_et18 is not None:
            entries.append(row_et18)
    et500_metrics = _lookup_et500_all172_metrics(et18_vs_et500, ext_ms)
    if et500_metrics is not None:
        entries.append(
            {
                "group": "Canonical Baselines",
                "model": "ET500_all172",
                "label": _v2_short_model("ET500_all172"),
                "color": C_GRAY,
                **et500_metrics,
            }
        )
    if fast_ms is not None and not fast_ms.empty:
        row_fast = _from_standard_df(fast_ms, "FastDriftBlend", "Canonical Baselines", C_GRAY)
        if row_fast is not None:
            entries.append(row_fast)

    # Group 2: Track 1 (Purely Inductive)
    t1_models = _select_v2_models_for_track(
        v2_ms,
        "inductive",
        ("ET500_rich182", "RF500_tfidf_u", "DriftStack_v2_expcv"),
        max_models=3,
    )
    v2_t1_df = v2_ms[v2_ms["track"].astype(str) == "inductive"] if "track" in v2_ms.columns else v2_ms
    for m in t1_models:
        row_t1 = _from_standard_df(v2_t1_df, m, "Track 1: Purely Inductive", C_BLUE)
        if row_t1 is not None:
            entries.append(row_t1)

    # Group 3: Track 2 (Unsupervised Label-Shift, X_test only)
    has_track2 = "track" in v2_ms.columns and (v2_ms["track"].astype(str) == "transductive_label_shift").any()
    if has_track2:
        t2_models = _select_v2_models_for_track(
            v2_ms,
            "transductive_label_shift",
            ("ET500_rich182_RegSLD_pooled", "DriftStack_v2_RegSLD_perwin", "DriftStack_v2_RLLS_pooled"),
            max_models=3,
        )
        v2_t2_df = v2_ms[v2_ms["track"].astype(str) == "transductive_label_shift"]
        for m in t2_models:
            row_t2 = _from_standard_df(v2_t2_df, m, "Track 2: Label-Shift (X_test only)", C_GREEN)
            if row_t2 is not None:
                entries.append(row_t2)

    if not entries:
        raise ValueError("No valid temporal rows found in v2_metrics_summary.csv for comparison figure")

    # Assign y coordinates top-to-bottom with visual group gaps
    y_coords: list[float] = []
    group_spans: list[tuple[str, str, float, float]] = []
    divider_ys: list[float] = []
    cur_y = 0.0
    # Build bottom-to-top by reversing entries so Group 1 sits at top
    rev_entries = list(reversed(entries))
    prev_grp = None
    grp_start = 0.0
    for idx, ent in enumerate(rev_entries):
        grp = str(ent["group"])
        if prev_grp is not None and grp != prev_grp:
            group_spans.append((prev_grp, str(rev_entries[idx - 1]["color"]), grp_start - 0.42, cur_y - 0.58))
            divider_ys.append(cur_y - 0.25)
            cur_y += 0.50
            grp_start = cur_y
        y_coords.append(cur_y)
        prev_grp = grp
        cur_y += 1.0
    if prev_grp is not None:
        group_spans.append((prev_grp, str(rev_entries[-1]["color"]), grp_start - 0.42, cur_y - 0.58))

    y_arr = np.asarray(y_coords, dtype=float)
    fig_h = float(np.clip(0.44 * len(rev_entries) + 2.2, 4.3, 6.4))
    fig, axes = plt.subplots(1, 4, figsize=(12.8, fig_h), sharey=True)

    metric_specs = [
        ("pooled_acc", "Pooled 2017-2020\nAccuracy (%)"),
        ("excl_smsreg", "Excl. SMSreg\nAccuracy (%)"),
        ("pooled_mf1", "Pooled 2017-2020\nMacro-F1 (%)"),
        ("dedup_acc", "Dedup Time-Ordered\nAccuracy (%)"),
    ]

    for ax, (mkey, title) in zip(axes, metric_specs):
        for _, gcol, y_lo, y_hi in group_spans:
            ax.axhspan(y_lo, y_hi, color=gcol, alpha=0.055, zorder=0)
        for dy in divider_ys:
            ax.axhline(dy, color="#94A3B8", linestyle="--", linewidth=0.95, zorder=1)

        vals = [ent[mkey][0] for ent in rev_entries]  # type: ignore[index]
        los = [ent[mkey][1] for ent in rev_entries]  # type: ignore[index]
        his = [ent[mkey][2] for ent in rev_entries]  # type: ignore[index]

        finite_edges = [v for v in vals if np.isfinite(v)] + [
            h for v, h in zip(vals, his) if np.isfinite(v) and np.isfinite(h)
        ]
        max_edge = max(finite_edges) if finite_edges else 50.0
        x_lim = max(45.0, min(115.0, max_edge * 1.28 + 5.0))

        for yi, ent, v, lo, hi in zip(y_arr, rev_entries, vals, los, his):
            col = str(ent["color"])
            if not np.isfinite(v):
                ax.text(2.0, yi, "N/A", va="center", ha="left", fontsize=7.6, color=C_GRAY, style="italic")
                continue
            ax.barh(yi, v, height=0.60, color=col, edgecolor=C_DARK, linewidth=0.7, alpha=0.90, zorder=3)
            right_edge = v
            if np.isfinite(lo) and np.isfinite(hi):
                err_lo = max(0.0, v - lo)
                err_hi = max(0.0, hi - v)
                ax.errorbar(
                    v, yi, xerr=[[err_lo], [err_hi]], fmt="none",
                    ecolor=C_DARK, elinewidth=1.35, capsize=3.2, zorder=4,
                )
                right_edge = max(right_edge, hi)
            ax.text(
                right_edge + max(1.2, 0.025 * x_lim),
                yi,
                f"{v:.1f}%",
                va="center",
                ha="left",
                fontsize=7.9,
                fontweight="bold",
                zorder=5,
            )

        ax.set_xlim(0, x_lim)
        ax.set_title(title, fontsize=10.0)
        ax.set_xlabel("Score (%) [95% Date CI]", fontsize=8.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y_arr)
    axes[0].set_yticklabels([str(ent["label"]) for ent in rev_entries], fontsize=8.7, fontweight="bold")
    axes[0].set_ylim(-0.6, float(y_arr.max()) + 0.6)

    from matplotlib.patches import Patch

    legend_handles: list[Patch] = []
    seen_groups: set[str] = set()
    for ent in entries:
        grp = str(ent["group"])
        if grp not in seen_groups:
            seen_groups.add(grp)
            legend_handles.append(
                Patch(facecolor=str(ent["color"]), edgecolor=C_DARK, linewidth=0.7, alpha=0.90, label=grp)
            )

    subtitle = (
        "Canonical Baselines vs. Track 1 (Purely Inductive) vs. Track 2 (Unsupervised Label-Shift, X_test only)"
        if has_track2
        else "Canonical Baselines vs. Track 1 (Purely Inductive) — Track 2 omitted (--no-transductive)"
    )
    fig.suptitle(subtitle, fontsize=11.3, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.93))
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=len(legend_handles),
        fontsize=8.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
    )
    save_fig(fig, "v2_inductive_and_shift_comparison.png", out_dir=out_dir)


def fig10_v2_calibration_rejection_priors(
    v2_ra: pd.DataFrame,
    v2_priors: pd.DataFrame,
    out_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    """Plot 3-panel v2 calibration/coverage, selective risk-coverage, and Track 2 priors."""
    if v2_ra.empty:
        raise ValueError("v2_calibration_rejection_aut.csv is empty")

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))

    # ------------------------------------------------------------------
    # Panel (a): Calibration ECE & tau >= 0.3 coverage on POOLED_2017_2020
    # ------------------------------------------------------------------
    ax0 = axes[0]
    cal_df = v2_ra[v2_ra["record_type"].astype(str) == "calibration"].copy() if "record_type" in v2_ra.columns else pd.DataFrame()
    if not cal_df.empty and "window" in cal_df.columns and (cal_df["window"].astype(str) == "POOLED_2017_2020").any():
        cal_df = cal_df[cal_df["window"].astype(str) == "POOLED_2017_2020"].copy()
    if not cal_df.empty and "ece" in cal_df.columns:
        cal_df["ece"] = pd.to_numeric(cal_df["ece"], errors="coerce")
        cal_df = cal_df.dropna(subset=["ece"])

    rej_tau = v2_ra[v2_ra["record_type"].astype(str) == "rejection"].copy() if "record_type" in v2_ra.columns else pd.DataFrame()
    if not rej_tau.empty:
        if "window" in rej_tau.columns and (rej_tau["window"].astype(str) == "POOLED_2017_2020").any():
            rej_tau = rej_tau[rej_tau["window"].astype(str) == "POOLED_2017_2020"].copy()
        if "score_kind" in rej_tau.columns and (rej_tau["score_kind"].astype(str) == "max_prob").any():
            rej_tau = rej_tau[rej_tau["score_kind"].astype(str) == "max_prob"].copy()
        if "threshold_kind" in rej_tau.columns and (rej_tau["threshold_kind"].astype(str) == "tau").any():
            rej_tau = rej_tau[rej_tau["threshold_kind"].astype(str) == "tau"].copy()
        if "tau" in rej_tau.columns:
            tau_vals = pd.to_numeric(rej_tau["tau"], errors="coerce")
            rej_tau = rej_tau[np.isclose(tau_vals, 0.3, atol=1e-6)].copy()
        if "coverage" in rej_tau.columns:
            rej_tau["coverage"] = pd.to_numeric(rej_tau["coverage"], errors="coerce")
            rej_tau = rej_tau.dropna(subset=["coverage"])

    has_any_cov = False
    if not cal_df.empty:
        preferred_pairs = [
            ("ET500_rich182", "Uncalibrated", "ET500_rich\nUncal"),
            ("ET500_rich182", "Unbounded_TS_2016", "ET500_rich\nUnb. TS"),
            ("ET500_rich182", "LS_TempScale_2016", "ET500_rich\nLS-TS16"),
            ("DriftStack_v2_expcv", "Uncalibrated", "Stack_v2\nUncal"),
            ("DriftStack_v2_expcv", "TempScale_ExpCV", "Stack_v2\nTS-ExpCV"),
            ("DriftStack_v2_expcv", "DedupOOF_Sigmoid_CV3", "Stack_v2\nDedupSig"),
        ]
        avail_pairs = {
            (str(r["model"]), str(r["calibration"]))
            for _, r in cal_df[["model", "calibration"]].drop_duplicates().iterrows()
        }
        chosen_pairs = [p for p in preferred_pairs if (p[0], p[1]) in avail_pairs]
        if len(chosen_pairs) < 3:
            rej_avail = set()
            if not rej_tau.empty and {"model", "calibration"}.issubset(rej_tau.columns):
                rej_avail = {
                    (str(r["model"]), str(r["calibration"]))
                    for _, r in rej_tau[["model", "calibration"]].drop_duplicates().iterrows()
                }
            # Prioritize pairs that also have tau=0.3 coverage
            rest_pairs = sorted(avail_pairs, key=lambda p: (0 if p in rej_avail else 1, p[0], p[1]))
            for m, c in rest_pairs:
                if all((m, c) != (cm, cc) for cm, cc, _ in chosen_pairs):
                    short_m = _short_label(m.replace("ET500_rich182", "ET500_rich").replace("DriftStack_v2_expcv", "Stack_v2"), 12)
                    short_c = (
                        c.replace("Unbounded_TS_2016", "Unb. TS")
                        .replace("LS_TempScale_2016", "LS-TS16")
                        .replace("TempScale_ExpCV", "TS-ExpCV")
                        .replace("DedupOOF_Sigmoid_CV3", "DedupSig")
                        .replace("Uncalibrated", "Uncal")
                    )
                    chosen_pairs.append((m, c, f"{short_m}\n{short_c}"))
                    if len(chosen_pairs) >= 6:
                        break

        ece_vals: list[float] = []
        cov_vals: list[float] = []
        x_labels: list[str] = []
        for m, c, lbl in chosen_pairs:
            sub_e = cal_df[(cal_df["model"].astype(str) == m) & (cal_df["calibration"].astype(str) == c)]["ece"]
            ece_vals.append(float(sub_e.mean()))
            cov_v = np.nan
            if not rej_tau.empty and {"model", "calibration"}.issubset(rej_tau.columns):
                sub_c = rej_tau[(rej_tau["model"].astype(str) == m) & (rej_tau["calibration"].astype(str) == c)]["coverage"]
                if not sub_c.empty:
                    cov_v = float(sub_c.mean())
                    if cov_v <= 1.05:
                        cov_v *= 100.0
            cov_vals.append(cov_v)
            x_labels.append(lbl)

        x = np.arange(len(chosen_pairs), dtype=float)
        has_any_cov = any(np.isfinite(cv) for cv in cov_vals)
        bar_w = 0.36 if has_any_cov else 0.54
        offs_e = -bar_w / 2.0 if has_any_cov else 0.0

        ece_max = max(0.08, max(ece_vals) * 1.38)
        b_ece = ax0.bar(
            x + offs_e, ece_vals, width=bar_w, color=C_VERMILION, edgecolor=C_DARK,
            linewidth=0.7, alpha=0.90, label="ECE (lower better)",
        )
        for xi, v in zip(x + offs_e, ece_vals):
            ax0.text(
                xi - (0.03 if has_any_cov else 0.0),
                v + 0.024 * ece_max,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold",
                color=C_VERMILION,
            )

        ax0.set_ylim(0, ece_max)
        ax0.set_ylabel("ECE (Pooled 2017-2020)", fontsize=8.8, color=C_VERMILION)
        ax0.tick_params(axis="y", labelcolor=C_VERMILION)

        legend_items = [b_ece]
        if has_any_cov:
            ax0_r = ax0.twinx()
            ax0_r.grid(False)
            plot_cov_x = [xi + bar_w / 2.0 for xi, cv in zip(x, cov_vals) if np.isfinite(cv)]
            plot_cov_v = [cv for cv in cov_vals if np.isfinite(cv)]
            b_cov = ax0_r.bar(
                plot_cov_x, plot_cov_v, width=bar_w, color=C_BLUE, edgecolor=C_DARK,
                linewidth=0.7, alpha=0.88, label="tau>=0.3 Cov (%)",
            )
            for xi, cv in zip(plot_cov_x, plot_cov_v):
                ax0_r.text(
                    xi + 0.03,
                    cv + 2.2,
                    f"{cv:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    fontweight="bold",
                    color=C_BLUE,
                )
            ax0_r.set_ylim(0, 126.0)
            ax0_r.set_ylabel("Coverage at tau >= 0.3 (%)", fontsize=8.8, color=C_BLUE)
            ax0_r.tick_params(axis="y", labelcolor=C_BLUE)
            ax0_r.spines["top"].set_visible(False)
            legend_items.append(b_cov)

        ax0.set_xticks(x)
        ax0.set_xticklabels(x_labels, fontsize=7.3, rotation=22, ha="right")
        ax0.legend(
            legend_items,
            [h.get_label() for h in legend_items],
            loc="upper right",
            fontsize=7.3,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#CBD5E1",
        )
    else:
        ax0.text(0.5, 0.5, "No calibration rows", ha="center", va="center", transform=ax0.transAxes, color=C_GRAY)
    ax0.set_title("(a) Calibration ECE & tau>=0.3 Coverage", fontsize=10.0)
    ax0.spines["top"].set_visible(False)
    if not has_any_cov:
        ax0.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (b): Selective Prediction Risk-Coverage / AURC
    # ------------------------------------------------------------------
    ax1 = axes[1]
    rej_df = v2_ra[v2_ra["record_type"].astype(str) == "rejection"].copy() if "record_type" in v2_ra.columns else pd.DataFrame()
    if not rej_df.empty and {"coverage", "retained_acc"}.issubset(rej_df.columns):
        rej_df["coverage"] = pd.to_numeric(rej_df["coverage"], errors="coerce")
        rej_df["retained_acc"] = pd.to_numeric(rej_df["retained_acc"], errors="coerce")
        rej_df = rej_df.dropna(subset=["coverage", "retained_acc"])
    if not rej_df.empty:
        rej_df["_cov_pct"] = rej_df["coverage"] * (100.0 if rej_df["coverage"].max() <= 1.05 else 1.0)
        rej_df["_acc_pct"] = rej_df["retained_acc"] * (100.0 if rej_df["retained_acc"].max() <= 1.05 else 1.0)
        if "score_kind" not in rej_df.columns:
            rej_df["score_kind"] = "max_prob"

        curve_specs = [
            ("DriftStack_v2_expcv", "TempScale_ExpCV", "POOLED_2017_2020", "max_prob", "Stack (Pooled, max_prob)", C_BLUE, "-", "o"),
            ("DriftStack_v2_expcv", "TempScale_ExpCV", "POOLED_2017_2020", "neg_entropy", "Stack (Pooled, neg_ent)", C_SKY, "--", "s"),
            ("DriftStack_v2_expcv", "TempScale_ExpCV", "POOLED_2017_2020_excl_SMSreg", "max_prob", "Stack (Excl.SMS, max_prob)", C_VERMILION, "-", "^"),
            ("DriftStack_v2_expcv", "TempScale_ExpCV", "POOLED_2017_2020_excl_SMSreg", "neg_entropy", "Stack (Excl.SMS, neg_ent)", C_ORANGE, "--", "D"),
        ]
        plotted_curves = 0
        x_min_b, y_min_b, y_max_b = 100.0, 100.0, 0.0

        def _plot_curve_df(sub: pd.DataFrame, base_lbl: str, col: str, ls: str, mk: str) -> bool:
            nonlocal x_min_b, y_min_b, y_max_b
            if sub.empty:
                return False
            sub_use = sub
            if "threshold_kind" in sub.columns:
                cov_t = sub[sub["threshold_kind"].astype(str) == "coverage_target"]
                if len(cov_t) >= 2:
                    sub_use = cov_t
            grp_cols = [c for c in ("threshold_kind", "tau", "target_coverage") if c in sub_use.columns]
            if grp_cols:
                pts = sub_use.groupby(grp_cols, dropna=False, as_index=False)[["_cov_pct", "_acc_pct"]].mean()
            else:
                pts = sub_use[["_cov_pct", "_acc_pct"]].copy()
            pts = pts.sort_values("_cov_pct")
            cov_s = pts["_cov_pct"].to_numpy(dtype=float)
            acc_s = pts["_acc_pct"].to_numpy(dtype=float)
            if len(cov_s) == 0:
                return False
            aurc_txt = ""
            if "aurc" in sub_use.columns and sub_use["aurc"].notna().any():
                aurc_val = float(pd.to_numeric(sub_use["aurc"], errors="coerce").dropna().mean())
                if np.isfinite(aurc_val):
                    aurc_txt = f" (AURC={aurc_val:.3f})"
            ax1.plot(
                cov_s, acc_s, linestyle=ls, marker=mk, markersize=4.5,
                linewidth=1.9, color=col, label=f"{base_lbl}{aurc_txt}",
            )
            x_min_b = min(x_min_b, float(np.nanmin(cov_s)))
            y_min_b = min(y_min_b, float(np.nanmin(acc_s)))
            y_max_b = max(y_max_b, float(np.nanmax(acc_s)))
            return True

        for m, c, w, sk, lbl, col, ls, mk in curve_specs:
            sub = rej_df[
                (rej_df["model"].astype(str) == m)
                & (rej_df["calibration"].astype(str) == c)
                & (rej_df["window"].astype(str) == w)
                & (rej_df["score_kind"].astype(str) == sk)
            ]
            if _plot_curve_df(sub, lbl, col, ls, mk):
                plotted_curves += 1

        if plotted_curves == 0:
            # Fallback for smaller/custom synthetic mocks
            styles = [(C_BLUE, "-", "o"), (C_SKY, "--", "s"), (C_VERMILION, "-", "^"), (C_ORANGE, "--", "D")]
            for idx, ((m, c, w, sk), grp) in enumerate(rej_df.groupby(["model", "calibration", "window", "score_kind"], sort=False)):
                if idx >= 4:
                    break
                win_tag = "Excl.SMS" if "excl_SMSreg" in str(w) else "Pooled"
                lbl = f"{_short_label(str(m), 12)} ({win_tag}, {sk})"
                col, ls, mk = styles[idx % len(styles)]
                if _plot_curve_df(grp, lbl, col, ls, mk):
                    plotted_curves += 1

        if plotted_curves > 0:
            ax1.set_xlim(max(0.0, x_min_b - 8.0), 105.0)
            ax1.set_ylim(max(0.0, y_min_b - 16.0), min(104.0, y_max_b + 8.0))
            ax1.set_xlabel("Coverage (% Retained)", fontsize=8.8)
            ax1.set_ylabel("Retained Accuracy (%)", fontsize=8.8)
            ax1.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
        else:
            ax1.text(0.5, 0.5, "No rejection curves", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
    else:
        ax1.text(0.5, 0.5, "No rejection rows", ha="center", va="center", transform=ax1.transAxes, color=C_GRAY)
    ax1.set_title("(b) Risk-Coverage: max_prob vs. neg_entropy", fontsize=10.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ------------------------------------------------------------------
    # Panel (c): Track 2 Recovered q_hat vs. Actual Priors Across Windows
    # ------------------------------------------------------------------
    ax2 = axes[2]
    pri_df = v2_priors.copy() if v2_priors is not None else pd.DataFrame()
    if not pri_df.empty and "track" in pri_df.columns:
        pri_df = pri_df[pri_df["track"].astype(str) == "transductive_label_shift"].copy()

    if pri_df.empty:
        ax2.text(
            0.5,
            0.5,
            "No Track 2 label-shift rows\n(--no-transductive)",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=9.2,
            color=C_GRAY,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
    else:
        if "adaptation_mode" in pri_df.columns and (pri_df["adaptation_mode"].astype(str) == "per_window_batch").any():
            pri_df = pri_df[pri_df["adaptation_mode"].astype(str) == "per_window_batch"].copy()

        avail_models = list(dict.fromkeys(str(m) for m in pri_df["model"].dropna()))
        chosen_model = None
        for cand in ("DriftStack_v2_RegSLD_perwin", "DriftStack_v2_RegSLD_pooled"):
            if cand in avail_models:
                chosen_model = cand
                break
        if chosen_model is None:
            regsld_cands = [m for m in avail_models if "RegSLD" in m]
            chosen_model = regsld_cands[0] if regsld_cands else avail_models[0]
        pri_df = pri_df[pri_df["model"].astype(str) == chosen_model].copy()

        target_wins = ["2017", "2018", "2019-2020"]
        avail_wins = [w for w in target_wins if (pri_df["window"].astype(str) == w).any()]
        if not avail_wins:
            avail_wins = list(dict.fromkeys(str(w) for w in pri_df["window"].dropna()))[:3]
        pri_df = pri_df[pri_df["window"].astype(str).isin(avail_wins)].copy()

        for col in ("q_hat_mean", "q_hat_std", "q_actual"):
            if col in pri_df.columns:
                pri_df[col] = pd.to_numeric(pri_df[col], errors="coerce")

        max_q_vals = [
            float(v)
            for v in (pri_df["q_actual"].max(), pri_df["q_hat_mean"].max())
            if pd.notna(v) and np.isfinite(v)
        ]
        max_q = max(max_q_vals) if max_q_vals else 1.0
        scale = 100.0 if max_q <= 1.05 else 1.0

        fam_peak = pri_df.groupby("family")["q_actual"].max().sort_values(ascending=False)
        pref_fams = [f for f in ("SMSreg", "Malap", "Agent") if f in fam_peak.index]
        for f in fam_peak.index:
            if f not in pref_fams:
                pref_fams.append(str(f))
            if len(pref_fams) >= 3:
                break
        pref_fams = pref_fams[:3]

        fam_cols = [C_VERMILION, C_BLUE, C_GREEN, C_ORANGE]
        x_w = np.arange(len(avail_wins), dtype=float)
        y_max_c = 10.0

        for fi, fam in enumerate(pref_fams):
            f_sub = pri_df[pri_df["family"].astype(str) == fam]
            q_act = []
            q_hat = []
            q_std = []
            for w in avail_wins:
                rw = f_sub[f_sub["window"].astype(str) == w]
                if rw.empty:
                    q_act.append(np.nan)
                    q_hat.append(np.nan)
                    q_std.append(0.0)
                else:
                    q_act.append(float(rw.iloc[0]["q_actual"]) * scale)
                    q_hat.append(float(rw.iloc[0]["q_hat_mean"]) * scale)
                    sd_v = rw.iloc[0].get("q_hat_std", 0.0)
                    q_std.append(float(sd_v) * scale if np.isfinite(sd_v) else 0.0)
            col = fam_cols[fi % len(fam_cols)]
            q_act_a = np.asarray(q_act, dtype=float)
            q_hat_a = np.asarray(q_hat, dtype=float)
            q_std_a = np.asarray(q_std, dtype=float)
            valid_a = np.isfinite(q_act_a)
            valid_h = np.isfinite(q_hat_a)
            if valid_a.any():
                ax2.plot(
                    x_w[valid_a], q_act_a[valid_a], linestyle="--", marker="s",
                    markersize=5.2, markerfacecolor="#FFFFFF", linewidth=1.7, color=col, label=f"{fam} actual",
                )
                y_max_c = max(y_max_c, float(np.nanmax(q_act_a[valid_a])))
            if valid_h.any():
                ax2.errorbar(
                    x_w[valid_h], q_hat_a[valid_h], yerr=q_std_a[valid_h], linestyle="-", marker="o",
                    markersize=5.2, linewidth=2.0, capsize=3.2, color=col, label=f"{fam} q_hat",
                )
                y_max_c = max(y_max_c, float(np.nanmax(q_hat_a[valid_h] + q_std_a[valid_h])))

        ax2.set_xticks(x_w)
        ax2.set_xticklabels(avail_wins, fontsize=8.8)
        ax2.set_xlim(-0.35, max(0.35, len(avail_wins) - 0.65))
        ax2.set_ylim(0, min(105.0, y_max_c * 1.24))
        ax2.set_ylabel("Family Prior Share (%)", fontsize=9.0)
        ax2.set_xlabel("Evaluation Window", fontsize=9.0)
        ax2.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.set_title("(c) Track 2 Priors: q_hat vs. Actual", fontsize=10.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("FAMDrift v2: Probability Calibration, Selective Rejection, and Label-Shift Prior Recovery", fontsize=11.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    save_fig(fig, "v2_calibration_rejection_priors.png", out_dir=out_dir)


def run_v2_figures(
    tables_dir: Path = TABLES_DIR,
    out_dir: Path = RESULTS_FIGURES_DIR,
    *,
    require: bool = True,
) -> bool:
    v2_ms_path = tables_dir / "v2_metrics_summary.csv"
    v2_ra_path = tables_dir / "v2_calibration_rejection_aut.csv"
    v2_pr_path = tables_dir / "v2_label_shift_priors.csv"
    missing = [str(p) for p in (v2_ms_path, v2_ra_path, v2_pr_path) if not p.exists()]
    if missing:
        if require:
            raise FileNotFoundError(f"v2 figure inputs missing: {', '.join(missing)}")
        print(
            "Notice: skipping v2 figures because v2 CSVs are not present "
            f"({', '.join(Path(m).name for m in missing)})."
        )
        return False

    v2_ms = pd.read_csv(v2_ms_path)
    v2_ra = pd.read_csv(v2_ra_path)
    v2_priors = pd.read_csv(v2_pr_path)

    base_ms_path = tables_dir / "metrics_summary.csv"
    et18_vs_et500_path = tables_dir / "et18_vs_et500.csv"
    fast_ms_path = tables_dir / "fast_metrics_summary.csv"
    ext_ms_path = tables_dir / "extended_metrics_summary.csv"

    base_ms = pd.read_csv(base_ms_path) if base_ms_path.exists() else None
    et18_vs_et500 = pd.read_csv(et18_vs_et500_path) if et18_vs_et500_path.exists() else None
    fast_ms = pd.read_csv(fast_ms_path) if fast_ms_path.exists() else None
    ext_ms = pd.read_csv(ext_ms_path) if ext_ms_path.exists() else None

    fig9_v2_inductive_and_shift_comparison(
        v2_ms,
        base_ms=base_ms,
        et18_vs_et500=et18_vs_et500,
        fast_ms=fast_ms,
        ext_ms=ext_ms,
        out_dir=out_dir,
    )
    fig10_v2_calibration_rejection_priors(v2_ra, v2_priors, out_dir=out_dir)
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate FAMDrift baseline, extended, fast, and v2 benchmark summary figures from CSV tables.",
    )
    parser.add_argument(
        "--mode",
        choices=("baseline", "extended", "fast", "v2", "all"),
        default="all",
        help="Figure set to generate under results/figures/: baseline, extended, fast, v2, or all (default).",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    tables_dir: Path = TABLES_DIR,
    docs_out_dir: Path = OUT_DIR,
    results_out_dir: Path = RESULTS_FIGURES_DIR,
) -> None:
    args = parse_args(argv)
    apply_style()
    if args.mode in ("baseline", "all"):
        run_baseline_figures(tables_dir=tables_dir, out_dir=docs_out_dir)
    if args.mode in ("extended", "all"):
        run_extended_figures(
            tables_dir=tables_dir,
            out_dir=results_out_dir,
            require=(args.mode == "extended"),
        )
    if args.mode in ("fast", "all"):
        run_fast_figures(
            tables_dir=tables_dir,
            out_dir=results_out_dir,
            require=(args.mode == "fast"),
        )
    if args.mode in ("v2", "all"):
        run_v2_figures(
            tables_dir=tables_dir,
            out_dir=results_out_dir,
            require=(args.mode == "v2"),
        )


if __name__ == "__main__":
    main()
