#!/usr/bin/env python3
"""
18_make_combined_summaries.py
Combines cohort A and cohort B encounter-level classification CSVs.
Input: CALGARY_ENC_DIR/summaries/ + TORONTO_CLASS_DIR/summaries/
Output: COMBINED_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    CALGARY_ENC_DIR,
    TORONTO_CLASS_DIR,
    COMBINED_DIR,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C001). "
                        "Default: all participants found on disk.")
    args, _ = p.parse_known_args()
    return set(args.pids) if args.pids else None
_PID_FILTER = _parse_pid_arg()

def _pid_match(pid_str):
    if _PID_FILTER is None:
        return True
    return any(pid_str.upper().startswith(p.upper()) for p in _PID_FILTER)


from pathlib import Path
import numpy as np
import pandas as pd

# =========================================================
# PATHS
# =========================================================
CALGARY_ENC_CSV = CALGARY_ENC_DIR / "summaries" / "ALL_stop_encounter_classification_v5_final5_qc_gps_kf.csv"

TORONTO_ENC_CSV = TORONTO_CLASS_DIR / "summaries" / "ALL_stop_encounter_classification_toronto_v5c_qc_gps_kf.csv"

OUT_DIR = COMBINED_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================
MAIN_CLASS_ORDER = [
    "full_stop",
    "candidate_full_stop",
    "rolling_stop",
    "candidate_rolling_stop",
    "no_stop",
    "unclassified",
]

SPEED_CLASSES = [
    "rolling_stop",
    "candidate_rolling_stop",
    "no_stop",
]

FULL_STOP_CLASSES = [
    "full_stop",
    "candidate_full_stop",
]

# =========================================================
# HELPERS
# =========================================================
def normalize_class_values(s):
    return (
        s.astype(str)
         .str.strip()
         .str.lower()
         .str.replace(" ", "_", regex=False)
    )


def q1(x):
    x = pd.Series(x).dropna()
    return x.quantile(0.25) if len(x) else np.nan

def q3(x):
    x = pd.Series(x).dropna()
    return x.quantile(0.75) if len(x) else np.nan

def iqr(x):
    x = pd.Series(x).dropna()
    return x.quantile(0.75) - x.quantile(0.25) if len(x) else np.nan


def load_site_encounters(csv_path, site_prefix, site_label):
    if not csv_path.exists():
        raise FileNotFoundError(f"{site_label} encounter summary not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)

    needed_core = ["participant_id", "encounter_id", "enc_class"]
    missing = [c for c in needed_core if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required {site_label} columns: {missing}")

    df = df[df["participant_id"].astype(str).str.startswith(site_prefix)].copy()

    min_spd_col = next((c for c in ["min_combined_speed_kmh", "min_speed_kmh"] if c in df.columns), None)
    max_spd_col = next((c for c in ["max_combined_speed_kmh", "max_speed_kmh"] if c in df.columns), None)
    zero_col    = next((c for c in ["zero_run_s", "zero_duration_s"] if c in df.columns), None)

    if min_spd_col is None:
        print(f"WARNING [{site_label}]: no min speed column found. Available: {list(df.columns)}")
    if zero_col is None:
        print(f"WARNING [{site_label}]: no zero_run_s column found.")

    rename_map = {}
    if min_spd_col and min_spd_col != "min_speed_kmh": rename_map[min_spd_col] = "min_speed_kmh"
    if max_spd_col and max_spd_col != "max_speed_kmh": rename_map[max_spd_col] = "max_speed_kmh"
    if zero_col and zero_col != "zero_run_s":           rename_map[zero_col]    = "zero_run_s"
    if rename_map:
        df = df.rename(columns=rename_map)
    for col in ["min_speed_kmh", "max_speed_kmh", "zero_run_s"]:
        if col not in df.columns:
            df[col] = np.nan

    df["enc_class"]      = normalize_class_values(df["enc_class"])
    df["participant_id"] = df["participant_id"].astype(str)
    df["encounter_id"]   = df["encounter_id"].astype(str)
    df["source_site"]    = site_label
    df["source_file"]    = csv_path.name

    keep_cols = [
        "participant_id", "encounter_id", "enc_class",
        "min_speed_kmh", "max_speed_kmh", "zero_run_s",
        "source_site", "source_file",
    ]
    return df[keep_cols].copy()


# =========================================================
# BUILD COMBINED DATASET
# =========================================================
cal_df = load_site_encounters(CALGARY_ENC_CSV, "C", "cohort_a")
tor_df = load_site_encounters(TORONTO_ENC_CSV, "T", "cohort_b")

print(f"Cohort A encounters loaded: {len(cal_df)}")
print(f"Cohort B encounters loaded: {len(tor_df)}")

all_df = pd.concat([cal_df, tor_df], ignore_index=True)
all_df["enc_class"] = pd.Categorical(all_df["enc_class"], categories=MAIN_CLASS_ORDER, ordered=True)

combined_csv = OUT_DIR / "combined_encounter_summary.csv"
all_df.to_csv(combined_csv, index=False)

# =========================================================
# SUMMARY CSV 1: cohort-level summary stats
# =========================================================
participant_total = (
    all_df.groupby("participant_id")["encounter_id"]
    .nunique()
    .rename("total_encounters")
    .reset_index()
)

summary_rows = []

total_vals = participant_total["total_encounters"].dropna()
summary_rows.append({
    "metric": "total_encounters",
    "mean":   total_vals.mean(),
    "median": total_vals.median(),
    "q1":     q1(total_vals),
    "q3":     q3(total_vals),
    "iqr":    iqr(total_vals),
})

for cls in MAIN_CLASS_ORDER:
    cls_counts = (
        all_df[all_df["enc_class"] == cls]
        .groupby("participant_id")["encounter_id"]
        .nunique()
        .reindex(participant_total["participant_id"], fill_value=0)
    )

    cls_pct = pd.Series(
        (cls_counts.values / participant_total["total_encounters"].replace(0, np.nan).values) * 100.0
    ).replace([np.inf, -np.inf], np.nan)

    summary_rows.append({
        "metric": f"{cls}_count",
        "mean":   cls_counts.mean(),
        "median": cls_counts.median(),
        "q1":     q1(cls_counts),
        "q3":     q3(cls_counts),
        "iqr":    iqr(cls_counts),
    })

    summary_rows.append({
        "metric": f"{cls}_percentage_of_total",
        "mean":   cls_pct.mean(),
        "median": cls_pct.median(),
        "q1":     q1(cls_pct),
        "q3":     q3(cls_pct),
        "iqr":    iqr(cls_pct),
    })

summary1_df = pd.DataFrame(summary_rows)
summary1_csv = OUT_DIR / "summary_1_cohort_average_median_iqr.csv"
summary1_df.to_csv(summary1_csv, index=False)

# =========================================================
# SUMMARY CSV 2: per-participant detailed summary
# =========================================================
participants = sorted(all_df["participant_id"].dropna().unique())
rows = []

for pid in participants:
    sub = all_df[all_df["participant_id"] == pid].copy()
    total_enc = sub["encounter_id"].nunique()

    row = {
        "participant_id": pid,
        "site":           sub["source_site"].iloc[0] if len(sub) else np.nan,
        "total_encounters": total_enc,
    }

    for cls in MAIN_CLASS_ORDER:
        cls_sub   = sub[sub["enc_class"] == cls]
        cls_count = cls_sub["encounter_id"].nunique()
        row[f"{cls}_count"]      = cls_count
        row[f"{cls}_normalized"] = cls_count / total_enc if total_enc > 0 else np.nan

    for cls in SPEED_CLASSES:
        vals = sub.loc[sub["enc_class"] == cls, "min_speed_kmh"].dropna()
        row[f"mean_min_speed_{cls}_kmh"] = vals.mean() if len(vals) else np.nan

    for cls in FULL_STOP_CLASSES:
        vals = sub.loc[sub["enc_class"] == cls, "zero_run_s"].dropna()
        row[f"mean_duration_{cls}_s"]   = vals.mean()   if len(vals) else np.nan
        row[f"median_duration_{cls}_s"] = vals.median() if len(vals) else np.nan
        row[f"q1_duration_{cls}_s"]     = q1(vals)      if len(vals) else np.nan
        row[f"q3_duration_{cls}_s"]     = q3(vals)      if len(vals) else np.nan
        row[f"iqr_duration_{cls}_s"]    = iqr(vals)     if len(vals) else np.nan

    rows.append(row)

summary2_df = pd.DataFrame(rows).sort_values("participant_id").reset_index(drop=True)
summary2_csv = OUT_DIR / "summary_2_per_participant_detailed.csv"
summary2_df.to_csv(summary2_csv, index=False)

# =========================================================
# DONE
# =========================================================
print("\nDONE")
print(f"Combined encounter summary: {combined_csv}")
print(f"Summary CSV 1 (cohort):     {summary1_csv}")
print(f"Summary CSV 2 (per-pid):    {summary2_csv}")
print(f"Output directory:           {OUT_DIR}")