#!/usr/bin/env python3
from __future__ import annotations
"""
14_road_bleed_filter.py
Removes map-match bleed encounters where vehicle stayed on approach road.
Input: WINDOWS_FINAL3_DIR/
Output: WINDOWS_FINAL4_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_FINAL3_DIR,
    WINDOWS_FINAL4_DIR,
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
road_bleed_filter_v5c.py
=========================
Excludes map-match bleed encounters where the vehicle stayed on the
approach road throughout the window but the anchor row snapped to the
intersecting side street.

Detection logic:
  - approach_road = mode of road_name where window_dist_m < -5
  - anchor_road   = road_name at closest row to sign (window_dist_m ≈ 0)
  - post_road     = mode of road_name where window_dist_m > +5
  - BLEED if: anchor_road != approach_road AND post_road == approach_road
    (vehicle never changed roads — just drove past the junction)

Input:  stop_windows_v5c_final3/*_final3_keep.csv
Output: stop_windows_v5c_final4/*_final4_keep.csv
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

INPUT_DIR  = WINDOWS_FINAL3_DIR
INPUT_GLOB = "*_final3_keep.csv"

OUT_DIR     = WINDOWS_FINAL4_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "road_bleed_filter.log"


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


def is_null_road(v) -> bool:
    return pd.isna(v) or str(v).strip().lower() in ("nan", "none", "")


def road_mode(series: pd.Series) -> str:
    vals = series.dropna()
    if len(vals) == 0:
        return ""
    m = vals.mode()
    return str(m.iloc[0]).strip() if len(m) else ""


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(fp: Path) -> dict:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col  = next((c for c in ["enc_id_merged"] if c in df.columns), None)
    dist_col = next((c for c in ["window_dist_m"] if c in df.columns), None)
    road_col = next((c for c in ["road_name"] if c in df.columns), None)
    way_col  = next((c for c in ["ss_way_id", "window_ss_way_id"] if c in df.columns), None)
    mway_col = next((c for c in ["matched_osm_id"] if c in df.columns), None)

    if enc_col is None or dist_col is None or road_col is None:
        flog(f"  {pid}: SKIP — missing required columns")
        stem = fp.name.replace("_final3_keep.csv", "")
        df.to_csv(OUT_DIR / f"{stem}_final4_keep.csv", index=False)
        return {"participant_id": pid, "n_in": df[enc_col].dropna().nunique() if enc_col else 0,
                "n_kept": 0, "n_bleed": 0, "error": "missing_cols"}

    n_total = df[enc_col].dropna().nunique()
    excluded_ids = set()

    for enc_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        enc = enc.sort_values(dist_col)

        approach = enc[pd.to_numeric(enc[dist_col], errors="coerce") < -5]
        post     = enc[pd.to_numeric(enc[dist_col], errors="coerce") >  5]

        if len(approach) < 3:
            continue

        # Exclude if entire approach has NaN road name — vehicle was on an
        # untagged slip lane/ramp and the road only appears at the anchor node
        approach_roads = approach[road_col].dropna()
        if len(approach_roads) == 0:
            excluded_ids.add(str(enc_id))
            continue

        approach_mode = road_mode(approach[road_col])
        if is_null_road(approach_mode):
            continue

        # Anchor road
        d = pd.to_numeric(enc[dist_col], errors="coerce").abs()
        anchor_road = str(enc.loc[d.idxmin()].get(road_col, "")).strip()

        if not is_null_road(anchor_road) and anchor_road != approach_mode:
            # Bleed condition 1: vehicle was NEVER on the anchor road during approach
            approach_on_anchor = (approach[road_col] == anchor_road).sum()
            if approach_on_anchor == 0:
                excluded_ids.add(str(enc_id))
                continue

            # Bleed condition 2: far approach road (< -15m) matches post road
            # AND both differ from anchor road — vehicle came from main road,
            # snapped to side road at sign, then returned to main road.
            far_approach = enc[pd.to_numeric(enc[dist_col], errors="coerce") < -15]
            post         = enc[pd.to_numeric(enc[dist_col], errors="coerce") >  5]
            if len(far_approach) >= 3 and len(post) >= 3:
                far_roads  = far_approach[road_col].dropna()
                post_roads = post[road_col].dropna()
                if len(far_roads) > 0 and len(post_roads) > 0:
                    far_mode  = road_mode(far_approach[road_col])
                    post_mode = road_mode(post[road_col])
                    if (not is_null_road(far_mode) and
                            not is_null_road(anchor_road) and
                            far_mode != anchor_road and
                            post_mode == far_mode):
                        excluded_ids.add(str(enc_id))
                        continue

        # Bleed condition 3: vehicle was never on the sign's OSM way
        # during the full approach (< -5m) — sign is on a different road.
        # Runs unconditionally regardless of road name change detection.
        if way_col and mway_col:
            ss_way_ser = enc[way_col].dropna()
            if len(ss_way_ser):
                try:
                    ss_way_val = float(ss_way_ser.iloc[0])
                    approach_ways = pd.to_numeric(
                        approach[mway_col], errors="coerce"
                    ).dropna()
                    if len(approach_ways) and (approach_ways == ss_way_val).sum() == 0:
                        excluded_ids.add(str(enc_id))
                        continue

                    # Bleed condition 4: vehicle was never on sign's way in the
                    # FAR approach (< -15m) — only snapped near intersection.
                    far_app = enc[pd.to_numeric(enc[dist_col], errors="coerce") < -15]
                    if len(far_app) >= 3:
                        far_ways = pd.to_numeric(
                            far_app[mway_col], errors="coerce"
                        ).dropna()
                        # Allow at most 1 stray row on sign way in far approach
                    # (GPS jitter can cause 1 false snap)
                    if len(far_ways) >= 3 and (far_ways == ss_way_val).sum() <= 1:
                            excluded_ids.add(str(enc_id))
                            continue
                except Exception:
                    pass

    n_bleed = len(excluded_ids)
    n_kept  = n_total - n_bleed

    df["_enc_str"] = df[enc_col].astype(str)
    keep_df    = df[~df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])
    removed_df = df[df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])

    stem     = fp.name.replace("_final3_keep.csv", "")
    out_keep = OUT_DIR / f"{stem}_final4_keep.csv"
    out_rem  = OUT_DIR / f"{stem}_final4_removed.csv"

    keep_df.to_csv(out_keep, index=False)
    if len(removed_df):
        removed_df.to_csv(out_rem, index=False)

    flog(f"  {pid}: {n_total} in → {n_kept} kept  (bleed FP: {n_bleed})")
    return {"participant_id": pid, "n_in": n_total,
            "n_kept": n_kept, "n_bleed": n_bleed}


# ============================================================
# MAIN
# ============================================================

def main():
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    files = sorted(fp for fp in INPUT_DIR.glob(INPUT_GLOB)
                   if not fp.name.startswith("ALL_"))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    if not files:
        raise FileNotFoundError(f"No files found in {INPUT_DIR}")

    flog("=" * 65)
    flog("ROAD BLEED FILTER v5c")
    flog(f"  Input  : {INPUT_DIR}")
    flog(f"  Output : {OUT_DIR}")
    flog(f"  Excluding: map-match bleed (vehicle stayed on approach road)")
    flog("=" * 65)
    flog(f"\nFound {len(files)} files\n")

    all_stats = []
    for fp in files:
        all_stats.append(process_file(fp))

    stats_df    = pd.DataFrame(all_stats)
    summary_csv = SUMMARY_DIR / "ALL_road_bleed_filter_summary.csv"
    stats_df.to_csv(summary_csv, index=False)

    flog("\n" + "=" * 65)
    flog("SUMMARY")
    flog("=" * 65)
    flog(f"{'PID':<8}  {'In':>6}  {'Kept':>6}  {'Bleed':>6}  {'Drop%':>6}")
    flog("-" * 42)
    for _, r in stats_df.iterrows():
        if "error" in r:
            continue
        drop_pct = f"{100*r['n_bleed']/r['n_in']:.0f}%" if r['n_in'] > 0 else "—"
        flog(f"{r['participant_id']:<8}  {int(r['n_in']):>6}  "
             f"{int(r['n_kept']):>6}  {int(r['n_bleed']):>6}  {drop_pct:>6}")
    flog("-" * 42)
    totals   = stats_df[["n_in", "n_kept", "n_bleed"]].sum()
    drop_pct = f"{100*totals['n_bleed']/totals['n_in']:.0f}%"
    flog(f"{'TOTAL':<8}  {int(totals['n_in']):>6}  "
         f"{int(totals['n_kept']):>6}  {int(totals['n_bleed']):>6}  {drop_pct:>6}")
    flog(f"\nSaved summary: {summary_csv}")
    flog("DONE")


if __name__ == "__main__":
    main()