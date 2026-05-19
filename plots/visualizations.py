"""
plots/visualizations.py
========================
Matplotlib figure generators for the three target output plots:

  1. classification_stacked_bar  — 100% stacked bar per participant
  2. classification_summary_bar  — grouped bar showing % by class, grouped by site
  3. speed_distribution          — violin + strip plot of min approach speed by enc_class
  4. stop_duration_distribution  — violin + strip plot of stop duration by enc_class

Each function returns a matplotlib Figure and optionally saves to disk.
All functions handle missing columns gracefully and return an empty figure
rather than raising exceptions.

Colour scheme is consistent with CLASS_COLORS in config/settings.py.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for scripts and servers
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from config.settings import CLASS_COLORS, CLASS_LABELS, CLASS_ORDER, ROLLING_MAX_KMH

# ── Global figure style ───────────────────────────────────────────────────────
_STYLE: dict = {
    "font.family":         "DejaVu Sans",
    "axes.spines.top":     False,
    "axes.spines.right":   False,
    "axes.labelsize":      11,
    "axes.titlesize":      13,
    "figure.dpi":          150,
    "figure.facecolor":    "white",
    "axes.facecolor":      "white",
    "axes.grid":           True,
    "grid.alpha":          0.3,
    "grid.linestyle":      "--",
}

# Site colour map — keys match the 'site' column values set in data_loader.py.
# Update if your site identifiers differ.
SITE_COLORS = {"cohort_a": "#1565C0", "cohort_b": "#6A1B9A"}


def _apply_style() -> None:
    plt.rcParams.update(_STYLE)


def _class_legend_patches(classes: Optional[list] = None) -> list:
    """Return legend patches for the given (or all) classification classes."""
    if classes is None:
        classes = CLASS_ORDER
    return [
        mpatches.Patch(
            color=CLASS_COLORS.get(c, "#9E9E9E"),
            label=CLASS_LABELS.get(c, c.replace("_", " ").title()),
        )
        for c in classes
        if c in CLASS_COLORS
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Stacked 100% bar — one bar per participant
# ─────────────────────────────────────────────────────────────────────────────

def classification_stacked_bar(
    part_df: pd.DataFrame,
    sort_by: str = "pct_no_stop",
    title: str = "Stop Sign Classification per Participant",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    100% stacked horizontal bar chart with one bar per participant.
    Bars are sorted by sort_by (default: descending no-stop rate, so the
    least-compliant participants appear at the top).

    Parameters
    ----------
    part_df : pd.DataFrame
        Output of analysis.stop_analysis.participant_class_table().
    sort_by : str
        Column to sort bars by (ascending).
    title : str
    save_path : Path, optional
        If provided, save the figure to this path.

    Returns
    -------
    plt.Figure
    """
    _apply_style()

    pct_cols = [f"pct_{c}" for c in CLASS_ORDER if f"pct_{c}" in part_df.columns]
    if not pct_cols:
        return plt.figure()

    df = part_df.copy()
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=True)
    df = df.reset_index(drop=True)

    pids = df["pid"].tolist()
    n    = len(pids)

    fig, ax = plt.subplots(figsize=(9, max(4, n * 0.38)))

    left = np.zeros(n)
    for col, cls in zip(pct_cols, CLASS_ORDER):
        vals = df[col].fillna(0).values
        bars = ax.barh(
            range(n), vals, left=left,
            color=CLASS_COLORS.get(cls, "#9E9E9E"),
            label=CLASS_LABELS.get(cls, cls),
            height=0.75,
        )
        # Annotate bars wider than 8%
        for i, (v, l) in enumerate(zip(vals, left)):
            if v >= 8:
                ax.text(
                    l + v / 2, i, f"{v:.0f}%",
                    ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold",
                )
        left += vals

    ax.set_yticks(range(n))
    ax.set_yticklabels(pids, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of encounters (%)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))

    # Site colour strip on the left
    if "site" in df.columns:
        for i, site in enumerate(df["site"].fillna("unknown")):
            ax.barh(i, 0.8, left=-1.2, color=SITE_COLORS.get(site, "#9E9E9E"),
                    height=0.75, clip_on=False)
        # Mini legend for site
        site_patches = [
            mpatches.Patch(color=c, label=s.title())
            for s, c in SITE_COLORS.items()
            if s in df["site"].values
        ]
        if site_patches:
            leg1 = ax.legend(
                handles=site_patches, loc="lower left",
                fontsize=8, title="Site", title_fontsize=8,
                framealpha=0.9,
            )
            ax.add_artist(leg1)

    ax.legend(
        handles=_class_legend_patches(), loc="lower right",
        fontsize=8, ncol=2, framealpha=0.9,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Grouped summary bar — classification % by site (or any grouping column)
# ─────────────────────────────────────────────────────────────────────────────

def classification_summary_bar(
    breakdown_df: pd.DataFrame,
    group_col: str = "site",
    title: str = "Classification Distribution by Site",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Grouped bar chart showing % of each classification class per group.

    Parameters
    ----------
    breakdown_df : pd.DataFrame
        Output of analysis.stop_analysis.classification_breakdown().
    group_col : str
        Column that defines each bar cluster (e.g. "site").
    title : str
    save_path : Path, optional

    Returns
    -------
    plt.Figure
    """
    _apply_style()

    pct_cols  = [f"pct_{c}" for c in CLASS_ORDER if f"pct_{c}" in breakdown_df.columns]
    valid_cls = [c for c in CLASS_ORDER if f"pct_{c}" in breakdown_df.columns]
    if not pct_cols or breakdown_df.empty:
        return plt.figure()

    n_groups = len(breakdown_df)
    n_cls    = len(pct_cols)
    x        = np.arange(n_groups)
    width    = 0.7 / n_cls

    fig, ax = plt.subplots(figsize=(max(7, n_groups * 2.5), 5))

    for i, (col, cls) in enumerate(zip(pct_cols, valid_cls)):
        offset = (i - n_cls / 2 + 0.5) * width
        ax.bar(
            x + offset,
            breakdown_df[col].fillna(0),
            width=width * 0.9,
            color=CLASS_COLORS.get(cls, "#9E9E9E"),
            alpha=0.88,
        )

    group_labels = breakdown_df[group_col].astype(str).tolist()
    if "n_encounters" in breakdown_df.columns:
        group_labels = [
            f"{lbl}\n(n={int(n):,})"
            for lbl, n in zip(group_labels, breakdown_df["n_encounters"])
        ]
    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=10)
    ax.set_ylabel("Encounters (%)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
    ax.legend(
        handles=_class_legend_patches(valid_cls),
        loc="upper right", fontsize=8, ncol=2, framealpha=0.9,
    )
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Minimum approach speed — violin + strip plot by enc_class
# ─────────────────────────────────────────────────────────────────────────────

def speed_distribution(
    enc_df: pd.DataFrame,
    spd_col: str = "speed_imu_kmh_min",
    title: str = "Minimum Approach Speed by Classification",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Violin plot (with overlaid jittered strip) of minimum approach speed
    for each classification class.

    Parameters
    ----------
    enc_df : pd.DataFrame
        Encounter-level DataFrame.
    spd_col : str
        Column holding the per-encounter minimum speed (km/h).
    title : str
    save_path : Path, optional

    Returns
    -------
    plt.Figure

    Notes
    -----
    The 5 mph (8.047 km/h) rolling-stop threshold is drawn as a dashed
    reference line.
    """
    _apply_style()

    # Resolve speed column
    col = spd_col if spd_col in enc_df.columns else None
    if col is None:
        for alt in ["speed_min", "speed_imu_kmh_mean"]:
            if alt in enc_df.columns:
                col = alt
                break
    if col is None:
        print("[WARN] speed_distribution: no speed column found — skipping")
        return plt.figure()

    present_classes = [c for c in CLASS_ORDER if c in enc_df["enc_class"].values]
    if not present_classes:
        return plt.figure()

    data = [
        pd.to_numeric(enc_df.loc[enc_df["enc_class"] == c, col], errors="coerce")
        .dropna().values
        for c in present_classes
    ]
    labels = [CLASS_LABELS.get(c, c) for c in present_classes]
    colors = [CLASS_COLORS.get(c, "#9E9E9E") for c in present_classes]

    fig, ax = plt.subplots(figsize=(max(7, len(present_classes) * 1.6), 5))

    # Violin
    parts = ax.violinplot(
        data, positions=range(len(present_classes)),
        showmedians=True, showextrema=False,
    )
    for i, (body, col_hex) in enumerate(zip(parts["bodies"], colors)):
        body.set_facecolor(col_hex)
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)

    # Jittered strip
    rng = np.random.default_rng(42)
    for i, (d, col_hex) in enumerate(zip(data, colors)):
        if len(d) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(d))
        ax.scatter(
            np.full(len(d), i) + jitter, d,
            color=col_hex, alpha=0.35, s=12, linewidths=0,
        )

    # Rolling stop threshold line
    ax.axhline(
        ROLLING_MAX_KMH, color="#E65100", linestyle="--",
        linewidth=1.4, alpha=0.8,
        label=f"Rolling stop threshold ({ROLLING_MAX_KMH:.1f} km/h / 5 mph)",
    )
    ax.axhline(0, color="#B0BEC5", linestyle=":", linewidth=1)

    ax.set_xticks(range(len(present_classes)))
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Minimum approach speed (km/h)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    # Encounter count below each violin
    for i, d in enumerate(data):
        ax.text(i, ax.get_ylim()[0] - 0.5, f"n={len(d):,}",
                ha="center", va="top", fontsize=8, color="#555")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Stop duration — violin + strip plot for stopping encounters
# ─────────────────────────────────────────────────────────────────────────────

def stop_duration_distribution(
    enc_df: pd.DataFrame,
    dur_col: str = "zero_run_s",
    classes: Optional[list] = None,
    title: str = "Stop Duration Distribution",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Violin + strip plot of stop duration (zero-speed run in seconds) for
    each stopping classification.

    Only full_stop and candidate_full_stop are shown by default because
    rolling_stop and no_stop have zero_run_s ≈ 0 (no meaningful distribution).

    Parameters
    ----------
    enc_df : pd.DataFrame
        Encounter-level DataFrame.  Must contain the zero_run_s column,
        which is written by classify_stop_windows_kf_filter_v5c.py.
        Cohort B does not produce this column — the function
        returns an empty figure with an informative message.
    dur_col : str
        Column name for stop duration in seconds.
    classes : list of str, optional
        Which enc_class values to include.
    title : str
    save_path : Path, optional

    Returns
    -------
    plt.Figure
    """
    _apply_style()

    if dur_col not in enc_df.columns:
        print(
            f"[INFO] stop_duration_distribution: column '{dur_col}' not found. "
            "This is expected for cohort B data — the stop duration column is "
            "produced only by the cohort A classification pipeline."
        )
        return plt.figure()

    if classes is None:
        classes = ["full_stop", "candidate_full_stop"]

    present = [c for c in classes if c in enc_df["enc_class"].values]
    if not present:
        return plt.figure()

    data = [
        pd.to_numeric(
            enc_df.loc[enc_df["enc_class"] == c, dur_col], errors="coerce"
        ).dropna().values
        for c in present
    ]
    labels = [CLASS_LABELS.get(c, c) for c in present]
    colors = [CLASS_COLORS.get(c, "#9E9E9E") for c in present]

    from config.settings import FULL_STOP_MIN_S

    fig, ax = plt.subplots(figsize=(max(5, len(present) * 2.2), 5))

    parts = ax.violinplot(
        data, positions=range(len(present)),
        showmedians=True, showextrema=False,
    )
    for body, col_hex in zip(parts["bodies"], colors):
        body.set_facecolor(col_hex)
        body.set_alpha(0.55)
        body.set_edgecolor("none")
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)

    rng = np.random.default_rng(42)
    for i, (d, col_hex) in enumerate(zip(data, colors)):
        if len(d) == 0:
            continue
        jitter = rng.uniform(-0.12, 0.12, size=len(d))
        ax.scatter(
            np.full(len(d), i) + jitter, d,
            color=col_hex, alpha=0.40, s=14, linewidths=0,
        )

    # Full-stop threshold line
    ax.axhline(
        FULL_STOP_MIN_S, color="#1B5E20", linestyle="--",
        linewidth=1.4, alpha=0.8,
        label=f"Full stop threshold ({FULL_STOP_MIN_S:.0f} s)",
    )

    ax.set_xticks(range(len(present)))
    ax.set_xticklabels(labels, rotation=10, ha="right", fontsize=10)
    ax.set_ylabel("Stop duration (seconds)")
    ax.set_title(title, fontweight="bold", pad=10)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)

    for i, d in enumerate(data):
        ax.text(i, ax.get_ylim()[0] - 0.05, f"n={len(d):,}",
                ha="center", va="top", fontsize=8, color="#555")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    return fig
