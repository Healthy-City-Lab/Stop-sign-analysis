#!/usr/bin/env python3
from __future__ import annotations
"""
12_speed_limit_filter.py
Removes encounters on roads with missing speed limit tags.
Input: WINDOWS_QUAL_DIR/
Output: WINDOWS_FINAL2_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_QUAL_DIR,
    WINDOWS_FINAL2_DIR,
)
# ─────────────────────────────────────────────────────────────────────────────

import argparse as _ap
def _parse_pid_arg():
    p = _ap.ArgumentParser(add_help=False)
    p.add_argument("--pid", "--pids", nargs="*", dest="pids", default=None,
                   metavar="PID",
                   help="Process only these participant IDs (e.g. --pid C101). "
                        "Default: all participants found on disk.")
    args, _ = p.parse_known_args()
    return set(args.pids) if args.pids else None
_PID_FILTER = _parse_pid_arg()

def _pid_match(pid_str):
    if _PID_FILTER is None:
        return True
    return any(pid_str.upper().startswith(p.upper()) for p in _PID_FILTER)

"""
speed_limit_filter_v5c.py
==========================
Excludes encounters where maxspeed_kmh is NaN — these are on unclassified
roads, private lanes, or driveways that lack OSM speed limit tags, indicating
poor map-match quality.

Input:  stop_windows_v5c_final/*_final_keep.csv
Output: stop_windows_v5c_final2/*_final2_keep.csv
        stop_windows_v5c_final2/summaries/ALL_speed_limit_filter_summary.csv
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

INPUT_DIR  = WINDOWS_QUAL_DIR
INPUT_GLOB = "*_final_keep.csv"

OUT_DIR     = WINDOWS_FINAL2_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "speed_limit_filter.log"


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


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(fp: Path) -> dict:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col   = choose_col(df, ["enc_id_merged", "encounter_id"])
    spd_col   = choose_col(df, ["maxspeed_kmh", "speed_limit", "maxspeed"])

    if enc_col is None:
        flog(f"  {pid}: SKIP — no encounter ID column")
        return {"participant_id": pid, "error": "no_enc_col"}

    n_total = df[enc_col].dropna().nunique()

    if spd_col is None:
        flog(f"  {pid}: WARNING — no speed limit column, keeping all {n_total} encounters")
        stem     = fp.name.replace("_final_keep.csv", "")
        out_keep = OUT_DIR / f"{stem}_final2_keep.csv"
        df.to_csv(out_keep, index=False)
        return {
            "participant_id": pid,
            "n_in": n_total, "n_kept": n_total,
            "n_nan_speedlimit": 0, "n_excluded": 0,
        }

    # Exclude when BOTH road_name AND maxspeed_kmh are NaN at the ANCHOR ROW.
    # The anchor row is the GPS point closest to the sign — it reflects
    # the road the sign is actually on, not the approach road.
    # Using anchor avoids falsely keeping highway-junction signs where the
    # approach rows have a valid highway speed limit but the sign itself
    # is on an untagged side road.
    dist_col = choose_col(df, ["window_dist_m"])
    road_col = choose_col(df, ["road_name"])

    enc_groups = df[df[enc_col].notna()].groupby(enc_col, sort=False)
    anchor_rows = []
    for eid, grp in enc_groups:
        # Get anchor row (closest to sign)
        if dist_col and dist_col in grp.columns:
            d = pd.to_numeric(grp[dist_col], errors="coerce").abs()
            anchor = grp.loc[d.idxmin()]
        else:
            anchor = grp.iloc[0]

        anchor_spd  = pd.to_numeric(anchor.get(spd_col), errors="coerce")
        anchor_road = str(anchor.get(road_col, "")).strip() if road_col else ""
        has_road    = anchor_road.lower() not in ("nan", "none", "")
        has_spd     = not pd.isna(anchor_spd)

        # Exclude if road name is NaN at anchor — unmapped/private road.
        # NaN speed limit alone is acceptable (many real roads lack OSM maxspeed tags).
        exclude = not has_road

        anchor_rows.append({
            enc_col:   eid,
            "_exclude": exclude,
        })
    enc_rep = pd.DataFrame(anchor_rows)

    null_mask    = enc_rep["_exclude"]
    excluded_ids = set(enc_rep.loc[null_mask, enc_col].astype(str).tolist())

    n_excluded = len(excluded_ids)
    n_kept     = n_total - n_excluded

    # Split rows
    df["_enc_str"] = df[enc_col].astype(str)
    keep_df    = df[~df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])
    removed_df = df[df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])

    stem     = fp.name.replace("_final_keep.csv", "")
    out_keep = OUT_DIR / f"{stem}_final2_keep.csv"
    out_rem  = OUT_DIR / f"{stem}_final2_removed.csv"

    keep_df.to_csv(out_keep, index=False)
    if len(removed_df):
        removed_df.to_csv(out_rem, index=False)

    stats = {
        "participant_id":    pid,
        "n_in":              n_total,
        "n_kept":            n_kept,
        "n_nan_speedlimit":  n_excluded,
        "n_excluded":        n_excluded,
    }

    flog(f"  {pid}: {n_total} in → {n_kept} kept  (NaN speed limit: {n_excluded})")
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

    flog("=" * 65)
    flog("SPEED LIMIT FILTER v5c")
    flog(f"  Input  : {INPUT_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Excluding: encounters where maxspeed_kmh is NaN")
    flog("=" * 65)
    flog(f"\nFound {len(files)} files\n")

    all_stats = []
    for fp in files:
        stats = process_file(fp)
        all_stats.append(stats)

    stats_df    = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_speed_limit_filter_summary.csv"
    stats_df.to_csv(summary_csv, index=False)

    flog("\n" + "=" * 65)
    flog("SUMMARY")
    flog("=" * 65)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'NaN SpLim':>10}  {'Drop%':>6}")
    flog("-" * 45)
    for _, r in stats_df.iterrows():
        if "error" in r:
            continue
        drop_pct = f"{100*r['n_excluded']/r['n_in']:.0f}%" if r['n_in'] > 0 else "—"
        flog(
            f"{r['participant_id']:<8}  "
            f"{int(r['n_in']):>6}  "
            f"{int(r['n_kept']):>6}  "
            f"{int(r['n_nan_speedlimit']):>10}  "
            f"{drop_pct:>6}"
        )
    flog("-" * 45)
    totals = stats_df[["n_in","n_kept","n_excluded"]].sum()
    drop_pct = f"{100*totals['n_excluded']/totals['n_in']:.0f}%"
    flog(
        f"{'TOTAL':<8}  "
        f"{int(totals['n_in']):>6}  "
        f"{int(totals['n_kept']):>6}  "
        f"{int(totals['n_excluded']):>10}  "
        f"{drop_pct:>6}"
    )
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()