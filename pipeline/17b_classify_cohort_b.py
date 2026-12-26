#!/usr/bin/env python3
from __future__ import annotations
"""
17b_classify_cohort_b.py
Classifies cohort B (T*) encounters using the same stop rules as the cohort A pipeline.
Input: TORONTO_WIN_DIR/ + BASELINES_DIR/
Output: TORONTO_CLASS_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    TORONTO_WIN_DIR,
    BASELINES_DIR,
    TORONTO_CLASS_DIR,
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

"""
Re-run classification on cohort B encounter windows using the same stop rules.

This script mirrors the cohort A classifier logic:
- stop if ANY GPS or KF row is zero
- longest contiguous zero run decides full vs candidate full stop
- for non-stop classes, use row-wise minimum of GPS and KF speeds
- if participant baseline missing at that speed limit, use mean from other
  participants at the same speed limit, then nearest global mean, then default

Input:
- Cohort B window CSVs in Data_approach_windows_v6_reclassified_imuspeed

Outputs:
- encounter-level classification CSVs per participant file
- row-level labeled CSVs per participant file
- master encounter classification CSV
- master counts CSV
- run log
- manifest JSON
"""


import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


INPUT_DIR = TORONTO_WIN_DIR
INPUT_GLOB = "T*.csv"

BASELINE_CSV = BASELINES_DIR / "participant_speedlimit_freeflow_baseline_v5.csv"

OUT_DIR = TORONTO_CLASS_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "classification_run_cohort_b_v5c.log"
MANIFEST_PATH = SUMMARY_DIR / "classification_manifest_cohort_b_v5c.json"

CLASS_PRE_M = -30.0
CLASS_POST_M = 20.0
FULL_STOP_MIN_DURATION_S = 3.0
ROLLING_STOP_MAX_KMH = 8.047
ZERO_TOL_KMH = 0.0
GLOBAL_STD_DEFAULT_KMH = 5.0
NEAREST_LIMIT_MAX_DIFF_KMH = 15.0
DEFAULT_DT_S = 1.0 / 12.5

ENC_COL_CANDIDATES = ["enc_id_merged", "encounter_id", "ss_encounter_id", "window_encounter_id"]
TIME_COL_CANDIDATES = ["hawkUtcTime", "hawkUtcTime_ms", "utc_datetime", "anchor_time"]
PID_COL_CANDIDATES = ["participant_id"]
DIST_COL = "window_dist_m"

GPS_SPEED_COL_CANDIDATES = ["speed_kmh", "speed"]
KF_SPEED_COL_CANDIDATES = ["speed_imu_kmh", "speed_imu", "speed_kf_kmh", "speed_kf_ms"]
LIMIT_COL_CANDIDATES = ["maxspeed_kmh", "speed_limit", "maxspeed"]


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def choose_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def get_pid_from_name(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def parse_time_series(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        out = pd.to_datetime(s, errors="coerce", utc=True)
        if out.notna().any():
            return out

    vals = pd.to_numeric(s, errors="coerce")
    if vals.notna().sum() == 0:
        return pd.to_datetime(pd.Series([pd.NaT] * len(s)), utc=True)

    med = vals.dropna().median()
    if med < 2e10:
        vals = vals * 1000.0

    return pd.to_datetime(vals, unit="ms", errors="coerce", utc=True)


def canonicalize_limit(x) -> float:
    try:
        x = float(x)
    except Exception:
        return np.nan
    return float(x) if np.isfinite(x) else np.nan


def build_dt_seconds(ts: pd.Series) -> np.ndarray:
    if ts.isna().all():
        return np.full(len(ts), DEFAULT_DT_S, dtype=float)

    ts_sorted = ts.reset_index(drop=True)
    dt = ts_sorted.diff().dt.total_seconds().to_numpy(dtype=float)
    if len(dt):
        dt[0] = DEFAULT_DT_S

    return np.where(np.isfinite(dt) & (dt > 0) & (dt < 5.0), dt, DEFAULT_DT_S)


def longest_true_run_duration(mask: np.ndarray, dt_s: np.ndarray) -> float:
    best = 0.0
    cur = 0.0
    for m, dt in zip(mask, dt_s):
        dt_use = float(dt) if np.isfinite(dt) and dt > 0 else DEFAULT_DT_S
        if m:
            cur += dt_use
            best = max(best, cur)
        else:
            cur = 0.0
    return float(best)


def summarize_speed_limit(enc: pd.DataFrame, limit_col: Optional[str]) -> float:
    if limit_col is None or limit_col not in enc.columns:
        return np.nan

    vals = pd.to_numeric(enc[limit_col], errors="coerce").dropna()
    if len(vals) == 0:
        return np.nan

    mode_vals = vals.mode(dropna=True)
    return float(mode_vals.iloc[0]) if len(mode_vals) else float(vals.median())


def load_baseline_lookup(baseline_csv: Path):
    b = pd.read_csv(baseline_csv)
    b["participant_id"] = b["participant_id"].astype(str)
    b["maxspeed_kmh"] = pd.to_numeric(b["maxspeed_kmh"], errors="coerce")
    b["baseline_std_speed_kmh"] = pd.to_numeric(b["baseline_std_speed_kmh"], errors="coerce")
    b = b.dropna(subset=["participant_id", "maxspeed_kmh", "baseline_std_speed_kmh"]).copy()

    exact = {}
    by_pid = {}
    global_by_limit = {}

    for _, row in b.iterrows():
        pid = str(row["participant_id"])
        lim = float(row["maxspeed_kmh"])
        std = float(row["baseline_std_speed_kmh"])

        exact[(pid, lim)] = std
        by_pid.setdefault(pid, []).append((lim, std))
        global_by_limit.setdefault(lim, []).append(std)

    global_means = {lim: float(np.mean(vals)) for lim, vals in global_by_limit.items()}
    return exact, by_pid, global_means


def lookup_baseline_std(pid: str, lim: float, exact: dict, by_pid: dict, global_means: dict):
    if np.isfinite(lim):
        lim = float(lim)

        if (pid, lim) in exact:
            return float(exact[(pid, lim)]), "participant_exact"

        other_vals = []
        for other_pid, pairs in by_pid.items():
            if other_pid == pid:
                continue
            for pair_lim, pair_std in pairs:
                if float(pair_lim) == lim:
                    other_vals.append(float(pair_std))

        if len(other_vals) > 0:
            return float(np.mean(other_vals)), "other_participants_same_limit"

        if len(global_means) > 0:
            arr = np.array(sorted(global_means.keys()), dtype=float)
            idx = int(np.argmin(np.abs(arr - lim)))
            nearest_lim = float(arr[idx])
            if abs(nearest_lim - lim) <= NEAREST_LIMIT_MAX_DIFF_KMH:
                return float(global_means[nearest_lim]), "global_nearest"

    return float(GLOBAL_STD_DEFAULT_KMH), "default"


@dataclass
class EncounterClassification:
    participant_id: str
    encounter_id: str
    n_rows_total: int
    n_rows_used: int
    maxspeed_kmh_context: float
    baseline_std_used_kmh: float
    baseline_source: str
    min_combined_speed_kmh: float
    max_combined_speed_kmh: float
    speed_drop_kmh: float
    zero_run_s: float
    enc_class: str


def classify_one_file(fp: Path, exact: dict, by_pid: dict, global_means: dict):
    df = pd.read_csv(fp, low_memory=False)

    pid_col = choose_col(df, PID_COL_CANDIDATES) or "participant_id"
    if pid_col not in df.columns:
        df["participant_id"] = get_pid_from_name(fp.name)
        pid_col = "participant_id"

    enc_col = choose_col(df, ENC_COL_CANDIDATES)
    gps_col = choose_col(df, GPS_SPEED_COL_CANDIDATES)
    kf_col = choose_col(df, KF_SPEED_COL_CANDIDATES)
    limit_col = choose_col(df, LIMIT_COL_CANDIDATES)
    time_col = choose_col(df, TIME_COL_CANDIDATES)

    if enc_col is None or DIST_COL not in df.columns:
        raise ValueError(f"{fp.name}: missing encounter or distance column")

    if gps_col is None and kf_col is None:
        raise ValueError(f"{fp.name}: no GPS/KF speed columns found")

    df[DIST_COL] = pd.to_numeric(df[DIST_COL], errors="coerce")

    if gps_col:
        df[gps_col] = pd.to_numeric(df[gps_col], errors="coerce")

    if kf_col:
        df[kf_col] = pd.to_numeric(df[kf_col], errors="coerce")
        if kf_col == "speed_kf_ms":
            df["_speed_kf_kmh_tmp"] = df[kf_col] * 3.6
            kf_col = "_speed_kf_kmh_tmp"

    if limit_col:
        df[limit_col] = pd.to_numeric(df[limit_col], errors="coerce").apply(canonicalize_limit)

    df["_ts"] = parse_time_series(df[time_col]) if time_col else pd.NaT

    enc_rows = []
    labeled_parts = []

    for encounter_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        use = enc[(enc[DIST_COL] >= CLASS_PRE_M) & (enc[DIST_COL] <= CLASS_POST_M)].copy()
        total_rows = len(enc)

        if len(use) == 0:
            row = EncounterClassification(
                str(enc[pid_col].iloc[0]),
                str(encounter_id),
                int(total_rows),
                0,
                np.nan,
                np.nan,
                "none",
                np.nan,
                np.nan,
                np.nan,
                0.0,
                "unclassified",
            )
            row_d = asdict(row)
            enc_rows.append(row_d)

            tmp = enc.copy()
            for k, v in row_d.items():
                tmp[k] = v
            labeled_parts.append(tmp)
            continue

        use = use.sort_values("_ts") if "_ts" in use.columns and use["_ts"].notna().any() else use.sort_values(DIST_COL)
        dt_s = build_dt_seconds(use["_ts"]) if "_ts" in use.columns else np.full(len(use), DEFAULT_DT_S)

        gps = pd.to_numeric(use[gps_col], errors="coerce").to_numpy(dtype=float) if gps_col else None
        kf = pd.to_numeric(use[kf_col], errors="coerce").to_numpy(dtype=float) if kf_col else None

        if gps is not None and kf is not None:
            combined = np.fmin(gps, kf)
            both_nan = ~np.isfinite(gps) & ~np.isfinite(kf)
            combined[both_nan] = np.nan
        elif gps is not None:
            combined = gps.copy()
        elif kf is not None:
            combined = kf.copy()
        else:
            combined = np.array([], dtype=float)

        gps_zero = np.isfinite(gps) & (gps <= ZERO_TOL_KMH) if gps is not None else None
        kf_zero = np.isfinite(kf) & (kf <= ZERO_TOL_KMH) if kf is not None else None
        any_zero = (
            (gps_zero | kf_zero)
            if gps_zero is not None and kf_zero is not None
            else (gps_zero if gps_zero is not None else kf_zero)
        )
        zero_run_s = longest_true_run_duration(any_zero, dt_s) if any_zero is not None else 0.0

        pid_val = str(enc[pid_col].iloc[0])
        limit_val = summarize_speed_limit(use, limit_col)
        baseline_std, baseline_source = lookup_baseline_std(pid_val, limit_val, exact, by_pid, global_means)

        min_speed = float(np.nanmin(combined)) if len(combined) and np.isfinite(combined).any() else np.nan
        max_speed = float(np.nanmax(combined)) if len(combined) and np.isfinite(combined).any() else np.nan
        speed_drop = float(max_speed - min_speed) if np.isfinite(min_speed) and np.isfinite(max_speed) else np.nan

        if any_zero is not None and bool(any_zero.any()):
            enc_class = "full_stop" if zero_run_s >= FULL_STOP_MIN_DURATION_S else "candidate_full_stop"
        else:
            if np.isfinite(min_speed) and (min_speed > 0.0) and (min_speed <= ROLLING_STOP_MAX_KMH):
                enc_class = "rolling_stop"
            elif np.isfinite(min_speed):
                enc_class = "candidate_rolling_stop" if np.isfinite(speed_drop) and speed_drop >= baseline_std else "no_stop"
            else:
                enc_class = "unclassified"

        row = EncounterClassification(
            pid_val,
            str(encounter_id),
            int(total_rows),
            int(len(use)),
            float(limit_val) if np.isfinite(limit_val) else np.nan,
            float(baseline_std),
            str(baseline_source),
            float(min_speed) if np.isfinite(min_speed) else np.nan,
            float(max_speed) if np.isfinite(max_speed) else np.nan,
            float(speed_drop) if np.isfinite(speed_drop) else np.nan,
            float(zero_run_s),
            str(enc_class),
        )

        row_d = asdict(row)
        enc_rows.append(row_d)

        tmp = enc.copy()
        for k, v in row_d.items():
            tmp[k] = v
        labeled_parts.append(tmp)

    enc_df = pd.DataFrame(enc_rows)
    labeled_df = pd.concat(labeled_parts, ignore_index=True) if labeled_parts else pd.DataFrame()

    stats = {
        "participant_id": get_pid_from_name(fp.name),
        "n_encounters": int(len(enc_df)),
        "n_full_stop": int((enc_df["enc_class"] == "full_stop").sum()),
        "n_candidate_full_stop": int((enc_df["enc_class"] == "candidate_full_stop").sum()),
        "n_rolling_stop": int((enc_df["enc_class"] == "rolling_stop").sum()),
        "n_candidate_rolling_stop": int((enc_df["enc_class"] == "candidate_rolling_stop").sum()),
        "n_no_stop": int((enc_df["enc_class"] == "no_stop").sum()),
        "n_unclassified": int((enc_df["enc_class"] == "unclassified").sum()),
    }

    return enc_df, labeled_df, stats


def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    files = sorted(fp for fp in INPUT_DIR.glob(INPUT_GLOB) if not fp.name.startswith("ALL_"))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if not files:
        raise FileNotFoundError(f"No cohort B input files found in {INPUT_DIR}")

    exact, by_pid, global_means = load_baseline_lookup(BASELINE_CSV)

    all_enc = []
    all_counts = []

    log(f"Found cohort B input files: {len(files)}")
    log("")

    for fp in files:
        pid = get_pid_from_name(fp.name)
        log("=" * 80)
        log(f"Processing {pid}")

        enc_df, labeled_df, stats = classify_one_file(fp, exact, by_pid, global_means)

        out_enc = OUT_DIR / f"{fp.stem}_encounter_classification_qc_gps_kf.csv"
        out_rows = OUT_DIR / f"{fp.stem}_rows_labeled_qc_gps_kf.csv"

        enc_df.to_csv(out_enc, index=False)
        labeled_df.to_csv(out_rows, index=False)

        all_enc.append(enc_df)
        all_counts.append(stats)

        log(f"Saved encounter summary: {out_enc}")
        log(f"Saved row-level labels:   {out_rows}")
        log(f"Encounters: {stats['n_encounters']}")
        log(f"  full_stop:              {stats['n_full_stop']}")
        log(f"  candidate_full_stop:    {stats['n_candidate_full_stop']}")
        log(f"  rolling_stop:           {stats['n_rolling_stop']}")
        log(f"  candidate_rolling_stop: {stats['n_candidate_rolling_stop']}")
        log(f"  no_stop:                {stats['n_no_stop']}")
        log(f"  unclassified:           {stats['n_unclassified']}")
        log("")

    all_enc_df = pd.concat(all_enc, ignore_index=True) if all_enc else pd.DataFrame()
    all_counts_df = pd.DataFrame(all_counts)

    all_enc_csv = SUMMARY_DIR / "ALL_stop_encounter_classification_cohort_b_v5c_qc_gps_kf.csv"
    all_counts_csv = SUMMARY_DIR / "ALL_stop_encounter_classification_counts_cohort_b_v5c_qc_gps_kf.csv"
    all_enc_df.to_csv(all_enc_csv, index=False)
    all_counts_df.to_csv(all_counts_csv, index=False)

    manifest = {
        "input_dir": str(INPUT_DIR),
        "input_glob": INPUT_GLOB,
        "baseline_csv": str(BASELINE_CSV),
        "out_dir": str(OUT_DIR),
        "summary_dir": str(SUMMARY_DIR),
        "class_pre_m": CLASS_PRE_M,
        "class_post_m": CLASS_POST_M,
        "speed_sources": ["GPS", "KF"],
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log("=" * 80)
    log("DONE")
    log(f"Saved ALL encounter classification: {all_enc_csv}")
    log(f"Saved ALL class counts:            {all_counts_csv}")
    log(f"Saved manifest:                    {MANIFEST_PATH}")


if __name__ == "__main__":
    main()