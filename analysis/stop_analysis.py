"""
analysis/stop_analysis.py
==========================
Analysis functions for stop sign behaviour data.

Scope: classification breakdowns, speed profile statistics, and stop
duration statistics.  No group comparisons (healthy vs MCI) or
statistical hypothesis tests are included here — this module is purely
descriptive.

Functions
---------
classification_breakdown   — count/percent table grouped by any column
speed_stats_by_class       — min-speed distribution per enc_class
stop_duration_stats        — zero_run_s distribution for stopping encounters
participant_class_table    — wide table: one row per participant, columns per class
"""
from __future__ import annotations

import warnings
from typing import List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Classification breakdown
# ─────────────────────────────────────────────────────────────────────────────

def classification_breakdown(
    enc_df: pd.DataFrame,
    group_by: str = "site",
    class_col: str = "enc_class",
) -> pd.DataFrame:
    """
    Compute classification counts and percentages grouped by a column.

    Parameters
    ----------
    enc_df : pd.DataFrame
        Encounter-level DataFrame from data_loader.load_encounters().
    group_by : str
        Column to group by.  Typical values: "site", "pid", "matched_highway_type".
    class_col : str
        Column holding the classification label.

    Returns
    -------
    pd.DataFrame
        Rows = unique values of group_by.
        Columns = group_by, n_encounters, n_<class>, pct_<class>, compliance_rate.
    """
    if group_by not in enc_df.columns:
        return pd.DataFrame()

    from config.settings import CLASS_ORDER

    rows = []
    for grp_val, grp in enc_df.groupby(group_by, sort=True):
        n = len(grp)
        row: dict = {group_by: grp_val, "n_encounters": n}
        vc = grp[class_col].value_counts()
        for cls in CLASS_ORDER:
            cnt = int(vc.get(cls, 0))
            row[f"n_{cls}"]   = cnt
            row[f"pct_{cls}"] = round(100.0 * cnt / n, 1) if n > 0 else 0.0
        row["compliance_rate"] = round(
            100.0 * (row.get("n_full_stop", 0) + row.get("n_rolling_stop", 0)) / n, 1
        ) if n > 0 else 0.0
        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Min-speed statistics per classification class
# ─────────────────────────────────────────────────────────────────────────────

def speed_stats_by_class(
    enc_df: pd.DataFrame,
    spd_col: str = "speed_imu_kmh_min",
    class_col: str = "enc_class",
) -> pd.DataFrame:
    """
    Descriptive statistics of minimum approach speed per classification.

    Parameters
    ----------
    enc_df : pd.DataFrame
    spd_col : str
        Column containing the minimum speed value per encounter.
        Falls back to "speed_min" if the primary column is absent.
    class_col : str

    Returns
    -------
    pd.DataFrame
        Rows = enc_class values.
        Columns = n, mean, median, std, q25, q75 (all in km/h).
    """
    # Resolve speed column
    col = spd_col if spd_col in enc_df.columns else None
    if col is None:
        for alt in ["speed_min", "speed_imu_kmh_mean"]:
            if alt in enc_df.columns:
                col = alt
                break
    if col is None:
        return pd.DataFrame()

    from config.settings import CLASS_ORDER

    rows = []
    for cls in CLASS_ORDER:
        vals = pd.to_numeric(
            enc_df.loc[enc_df[class_col] == cls, col], errors="coerce"
        ).dropna()
        if len(vals) == 0:
            continue
        rows.append({
            "enc_class": cls,
            "n":         len(vals),
            "mean_kmh":  round(float(vals.mean()),   2),
            "median_kmh": round(float(vals.median()), 2),
            "std_kmh":   round(float(vals.std()),    2),
            "q25_kmh":   round(float(vals.quantile(0.25)), 2),
            "q75_kmh":   round(float(vals.quantile(0.75)), 2),
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Stop duration statistics (zero_run_s)
# ─────────────────────────────────────────────────────────────────────────────

def stop_duration_stats(
    enc_df: pd.DataFrame,
    dur_col: str = "zero_run_s",
    classes: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Descriptive statistics of stop duration (zero-speed run) for stopping
    encounters only.

    Parameters
    ----------
    enc_df : pd.DataFrame
    dur_col : str
        Column containing the stop duration in seconds.
        Produced by the cohort A classification pipeline.
    classes : list of str, optional
        Which enc_class values to include.
        Default: ["full_stop", "candidate_full_stop"] only (rolling/no-stop
        have zero_run_s ≈ 0 and add little information to the distribution).

    Returns
    -------
    pd.DataFrame
        One row per enc_class, descriptive statistics in seconds.

    Notes
    -----
    Returns empty DataFrame (with a warning) if dur_col is absent — this is
    expected for cohort B data which does not carry the zero_run_s column.
    """
    if dur_col not in enc_df.columns:
        return pd.DataFrame()

    if classes is None:
        classes = ["full_stop", "candidate_full_stop"]

    rows = []
    for cls in classes:
        vals = pd.to_numeric(
            enc_df.loc[enc_df["enc_class"] == cls, dur_col], errors="coerce"
        ).dropna()
        if len(vals) == 0:
            continue
        rows.append({
            "enc_class": cls,
            "n":         len(vals),
            "mean_s":    round(float(vals.mean()),   2),
            "median_s":  round(float(vals.median()), 2),
            "std_s":     round(float(vals.std()),    2),
            "q25_s":     round(float(vals.quantile(0.25)), 2),
            "q75_s":     round(float(vals.quantile(0.75)), 2),
            "max_s":     round(float(vals.max()),    2),
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Per-participant classification table (wide format)
# ─────────────────────────────────────────────────────────────────────────────

def participant_class_table(
    enc_df: pd.DataFrame,
    class_col: str = "enc_class",
) -> pd.DataFrame:
    """
    Build a wide table with one row per participant and columns for each
    class count and percentage.  Used as input to the stacked bar plot.

    Returns
    -------
    pd.DataFrame
        Columns: pid, site, n_encounters, n_<class>, pct_<class>,
                 compliance_rate, [speed stats], [duration stats]
    """
    from core.data_loader import make_participant_summary
    return make_participant_summary(enc_df)
