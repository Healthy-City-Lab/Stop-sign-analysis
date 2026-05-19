#!/usr/bin/env python3
from __future__ import annotations
"""
13_minor_stop_filter.py
Removes encounters at minor-road stop signs that only control the side street.
Input: WINDOWS_FINAL2_DIR/
Output: WINDOWS_FINAL3_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_FINAL2_DIR,
    WINDOWS_FINAL3_DIR,
    STOP_SIGNS_PKL,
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
minor_stop_filter_v5c.py
=========================
Excludes encounters where the matched OSM stop sign has tag_stop=minor.
These signs only control the minor road approach at T-intersections —
vehicles on the main road should not be flagged for them.

Input:  stop_windows_v5c_final2/*_final2_keep.csv
Output: stop_windows_v5c_final3/*_final3_keep.csv
        stop_windows_v5c_final3/summaries/ALL_minor_stop_filter_summary.csv
"""


import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

INPUT_DIR = WINDOWS_FINAL2_DIR
INPUT_GLOB = "*_final2_keep.csv"

STOP_SIGNS_PKL_ = STOP_SIGNS_PKL

OUT_DIR     = WINDOWS_FINAL3_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "minor_stop_filter.log"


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
# LOAD MINOR STOP IDS
# ============================================================

def load_minor_stop_ids(pkl_path: Path) -> set[int]:
    flog(f"Loading stop signs: {pkl_path}")
    ss = pickle.load(open(pkl_path, "rb"))
    minor = ss[
        ss["tag_stop"].astype(str).str.lower() == "minor"
    ]["osm_id"].dropna()
    ids = set(minor.astype(int).tolist())
    flog(f"  Total sign nodes:      {len(ss)}")
    flog(f"  tag_stop=minor nodes:  {len(ids)}")
    return ids


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(fp: Path, minor_ids: set[int]) -> dict:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col = choose_col(df, ["enc_id_merged", "encounter_id"])
    osm_col = choose_col(df, ["ss_osm_id", "window_ss_osm_id"])

    if enc_col is None:
        flog(f"  {pid}: SKIP — no encounter ID column")
        return {"participant_id": pid, "error": "no_enc_col"}

    n_total = df[enc_col].dropna().nunique()

    if osm_col is None:
        flog(f"  {pid}: WARNING — no osm_id column, keeping all {n_total}")
        stem     = fp.name.replace("_final2_keep.csv", "")
        out_keep = OUT_DIR / f"{stem}_final3_keep.csv"
        df.to_csv(out_keep, index=False)
        return {"participant_id": pid, "n_in": n_total, "n_kept": n_total,
                "n_minor": 0, "n_excluded": 0}

    way_col  = choose_col(df, ["ss_way_id", "window_ss_way_id"])
    dist_col = choose_col(df, ["window_dist_m"])
    mway_col = choose_col(df, ["matched_osm_id"])

    excluded_ids = set()
    n_minor = 0

    for enc_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        # Check if sign is tagged minor
        osm_val = enc[osm_col].dropna().iloc[0] if enc[osm_col].notna().any() else None
        if osm_val is None:
            continue
        try:
            osm_int = int(float(osm_val))
        except Exception:
            continue
        if osm_int not in minor_ids:
            continue  # not a minor stop — keep

        # Sign is minor — check if vehicle was on the sign's way during approach
        sign_way = None
        if way_col and way_col in enc.columns:
            way_val = enc[way_col].dropna()
            if len(way_val):
                try:
                    sign_way = int(float(way_val.iloc[0]))
                except Exception:
                    pass

        if sign_way is not None and mway_col and mway_col in enc.columns and dist_col and dist_col in enc.columns:
            approach = enc[pd.to_numeric(enc[dist_col], errors="coerce") < -5]
            if len(approach) >= 3:
                approach_ways = pd.to_numeric(approach[mway_col], errors="coerce").dropna()
                if len(approach_ways):
                    approach_way_mode = int(approach_ways.mode().iloc[0])
                    if approach_way_mode == sign_way:
                        continue  # vehicle was on the minor road → legitimate, keep

        # Vehicle was on major road → exclude
        excluded_ids.add(str(enc_id))
        n_minor += 1

    n_kept = n_total - n_minor

    df["_enc_str"] = df[enc_col].astype(str)
    keep_df    = df[~df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])
    removed_df = df[df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])

    stem     = fp.name.replace("_final2_keep.csv", "")
    out_keep = OUT_DIR / f"{stem}_final3_keep.csv"
    out_rem  = OUT_DIR / f"{stem}_final3_removed.csv"

    keep_df.to_csv(out_keep, index=False)
    if len(removed_df):
        removed_df.to_csv(out_rem, index=False)

    stats = {
        "participant_id": pid,
        "n_in":           n_total,
        "n_kept":         n_kept,
        "n_minor":        n_minor,
        "n_excluded":     n_minor,
    }

    flog(f"  {pid}: {n_total} in → {n_kept} kept  (tag_stop=minor: {n_minor})")
    return stats


# ============================================================
# MAIN
# ============================================================

def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    minor_ids = load_minor_stop_ids(STOP_SIGNS_PKL)

    files = sorted(
        fp for fp in INPUT_DIR.glob(INPUT_GLOB)
        if not fp.name.startswith("ALL_")
    )
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if not files:
        raise FileNotFoundError(f"No files found in {INPUT_DIR}")

    flog("\n" + "=" * 65)
    flog("MINOR STOP FILTER v5c")
    flog(f"  Input  : {INPUT_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Excluding: encounters with tag_stop=minor")
    flog("=" * 65)
    flog(f"\nFound {len(files)} files\n")

    all_stats = []
    for fp in files:
        stats = process_file(fp, minor_ids)
        all_stats.append(stats)

    stats_df    = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_minor_stop_filter_summary.csv"
    stats_df.to_csv(summary_csv, index=False)

    flog("\n" + "=" * 65)
    flog("SUMMARY")
    flog("=" * 65)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'Minor':>7}  {'Drop%':>6}")
    flog("-" * 42)
    for _, r in stats_df.iterrows():
        if "error" in r:
            continue
        drop_pct = f"{100*r['n_excluded']/r['n_in']:.0f}%" if r['n_in'] > 0 else "—"
        flog(
            f"{r['participant_id']:<8}  "
            f"{int(r['n_in']):>6}  "
            f"{int(r['n_kept']):>6}  "
            f"{int(r['n_minor']):>7}  "
            f"{drop_pct:>6}"
        )
    flog("-" * 42)
    totals   = stats_df[["n_in","n_kept","n_excluded"]].sum()
    drop_pct = f"{100*totals['n_excluded']/totals['n_in']:.0f}%"
    flog(
        f"{'TOTAL':<8}  "
        f"{int(totals['n_in']):>6}  "
        f"{int(totals['n_kept']):>6}  "
        f"{int(totals['n_excluded']):>7}  "
        f"{drop_pct:>6}"
    )
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()