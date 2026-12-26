#!/usr/bin/env python3
from __future__ import annotations
"""
11_directional_quality_filter.py
Removes encounters with uncertain stop sign association.
Input: WINDOWS_SIG_DIR/
Output: WINDOWS_QUAL_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_SIG_DIR,
    WINDOWS_QUAL_DIR,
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
directional_quality_filter_v5c.py
===================================
Excludes encounters with uncertain stop sign association:

  1. NaN direction AND node_member_multi_prox
     — Can't confirm correct approach at multi-sign intersections
       where OSM has no direction tag.

  2. proximity link method
     — Sign matched by GPS proximity fallback only (no node membership).
       These are the least reliable associations.

Input:  stop_windows_v5c_signal_filtered/*_signal_filtered_keep.csv
Output: stop_windows_v5c_final/*_final_keep.csv
        stop_windows_v5c_final/summaries/ALL_directional_quality_summary.csv
"""


import re
import warnings
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

INPUT_DIR  = WINDOWS_SIG_DIR
INPUT_GLOB = "*_signal_filtered_keep.csv"

OUT_DIR     = WINDOWS_QUAL_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "directional_quality_filter.log"


# ============================================================
# HELPERS
# ============================================================

def flog(msg: str) -> None:
    print(msg, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(msg + "\n")


def get_pid(name: str) -> str:
    m = re.match(r"([A-Z]\d+)", name)
    return m.group(1) if m else Path(name).stem.split("_")[0]


def choose_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lmap = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lmap:
            return lmap[c.lower()]
    return None


def is_nan_dir(val) -> bool:
    return pd.isna(val) or str(val).strip().lower() in ("nan", "none", "")


def is_multi_prox(val) -> bool:
    return str(val).strip().lower() == "node_member_multi_prox"


def is_proximity(val) -> bool:
    return str(val).strip().lower() == "proximity"


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(fp: Path) -> dict:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col  = choose_col(df, ["enc_id_merged", "encounter_id"])
    dir_col  = choose_col(df, ["ss_direction", "ss_dir_mode"])
    link_col = choose_col(df, ["ss_link_method"])

    if enc_col is None:
        flog(f"  {pid}: SKIP — no encounter ID column")
        return {"participant_id": pid, "error": "no_enc_col"}

    n_total = df[enc_col].dropna().nunique()

    # Get one representative row per encounter for filter evaluation
    enc_rep = (
        df[df[enc_col].notna()]
        .groupby(enc_col, sort=False)
        .first()
        .reset_index()
    )

    # Flag encounters to exclude
    way_col  = choose_col(df, ["ss_way_id", "window_ss_way_id"])
    mway_col = choose_col(df, ["matched_osm_id"])
    dist_col = choose_col(df, ["window_dist_m"])

    excluded_ids = set()
    n_nan_multi  = 0
    n_prox       = 0

    for enc_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        anchor = (
            enc.loc[pd.to_numeric(enc[dist_col], errors="coerce").abs().idxmin()]
            if dist_col and dist_col in enc.columns else enc.iloc[0]
        )

        dir_val  = anchor.get(dir_col)  if dir_col  else None
        link_val = anchor.get(link_col) if link_col else None

        nan_dir  = is_nan_dir(dir_val)
        multi    = is_multi_prox(link_val)
        prox     = is_proximity(link_val)

        if nan_dir and multi:
            # Keep if vehicle was on the sign's way at anchor — confirmed approach
            if way_col and mway_col and way_col in enc.columns and mway_col in enc.columns:
                try:
                    ss_way      = int(float(anchor.get(way_col)))
                    matched_way = int(float(anchor.get(mway_col)))
                    if ss_way == matched_way:
                        continue  # vehicle on sign's way → keep
                except Exception:
                    pass
            excluded_ids.add(str(enc_id))
            n_nan_multi += 1

        elif prox:
            excluded_ids.add(str(enc_id))
            n_prox += 1

    n_excluded = len(excluded_ids)
    n_kept     = n_total - n_excluded

    # Split rows
    df["_enc_str"] = df[enc_col].astype(str)
    keep_df    = df[~df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])
    removed_df = df[df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])

    # Save
    stem     = fp.name.replace("_signal_filtered_keep.csv", "")
    out_keep = OUT_DIR / f"{stem}_final_keep.csv"
    out_rem  = OUT_DIR / f"{stem}_final_removed.csv"

    keep_df.to_csv(out_keep, index=False)
    if len(removed_df):
        removed_df.to_csv(out_rem, index=False)

    stats = {
        "participant_id":    pid,
        "n_in":              n_total,
        "n_kept":            n_kept,
        "n_nan_dir_multi":   n_nan_multi,
        "n_proximity":       n_prox,
        "n_excluded":        n_excluded,
    }

    flog(f"  {pid}: {n_total} in → {n_kept} kept "
         f"(NaN+multi: {n_nan_multi}, proximity: {n_prox})")

    return stats


# ============================================================
# MAIN
# ============================================================

def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    files = sorted(
        fp for fp in INPUT_DIR.glob(INPUT_GLOB)
        if not fp.name.startswith("ALL_")
    )
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if not files:
        raise FileNotFoundError(f"No files found in {INPUT_DIR}")

    flog("=" * 70)
    flog("DIRECTIONAL QUALITY FILTER v5c")
    flog(f"  Input  : {INPUT_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Excluding: NaN direction + node_member_multi_prox, proximity")
    flog("=" * 70)
    flog(f"\nFound {len(files)} files\n")

    all_stats = []
    for fp in files:
        stats = process_file(fp)
        all_stats.append(stats)

    stats_df = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_directional_quality_summary.csv"
    stats_df.to_csv(summary_csv, index=False)

    # Print summary table
    flog("\n" + "=" * 70)
    flog("SUMMARY")
    flog("=" * 70)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'NaN+Multi':>10}  {'Prox':>6}  {'Excluded':>9}")
    flog("-" * 55)
    for _, r in stats_df.iterrows():
        if "error" in r:
            continue
        flog(
            f"{r['participant_id']:<8}  "
            f"{int(r['n_in']):>6}  "
            f"{int(r['n_kept']):>6}  "
            f"{int(r['n_nan_dir_multi']):>10}  "
            f"{int(r['n_proximity']):>6}  "
            f"{int(r['n_excluded']):>9}"
        )
    flog("-" * 55)
    totals = stats_df[["n_in","n_kept","n_nan_dir_multi","n_proximity","n_excluded"]].sum()
    flog(
        f"{'TOTAL':<8}  "
        f"{int(totals['n_in']):>6}  "
        f"{int(totals['n_kept']):>6}  "
        f"{int(totals['n_nan_dir_multi']):>10}  "
        f"{int(totals['n_proximity']):>6}  "
        f"{int(totals['n_excluded']):>9}"
    )
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()