#!/usr/bin/env python3
from __future__ import annotations
"""
15b_sign_road_approach_filter.py
Removes encounters where the vehicle was not on the sign's road, or the sign
does not face the vehicle's direction of travel.
Input: WINDOWS_FINAL4_KF_DIR/
Output: WINDOWS_FINAL5_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    WINDOWS_FINAL4_KF_DIR,
    WINDOWS_FINAL5_DIR,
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
sign_road_approach_filter.py  v4
=================================
Excludes encounters where the vehicle was NOT travelling on the road
that has the stop sign, or where the stop sign does not apply to the
vehicle's direction of travel.

Four failure modes:

  1. THROUGH-ROAD BLEED — earliest zone (primary)
     Vehicle's road name at dist < -20m never matches sign road AND
     vehicle was not already on sign road in the pre-near zone
     (dist -25m to -20m). Correctly rescues genuine turn-then-stop
     encounters while catching mid-approach GPS snaps.

  2. THROUGH-ROAD BLEED — secondary (short windows)
     Fallback when earliest zone has too few rows.

  3. MAP-MATCH JUMP (random snap)
     Sign way appears briefly but never sustained, road name mismatch.

  4. BEARING MISMATCH (wrong direction)
     Runs for ALL encounters regardless of ss_direction tag.
     Uses ss_direction to interpret expected alignment:
       forward  → vehicle bearing should match way bearing (diff < threshold)
       backward → skip check (OSM backward convention ambiguous in this pipeline)
       NaN      → exclude if not aligned in either direction
     Catches vehicles on through-roads where sign faces cross traffic
     even when ss_direction is tagged (e.g. where the sign node is
     mapped on the wrong arm of the intersection).

Input:  stop_windows_v5c_final4_kf/*_final4_kf_keep.csv
Output: stop_windows_v5c_final5/*_final5_keep.csv
        stop_windows_v5c_final5/*_final5_removed.csv
        stop_windows_v5c_final5/*_final5_enc_audit.csv
        stop_windows_v5c_final5/summaries/ALL_sign_road_approach_summary.csv
"""


import re
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
INPUT_DIR  = WINDOWS_FINAL4_KF_DIR
INPUT_GLOB = "*_final4_kf_keep.csv"

OUT_DIR     = WINDOWS_FINAL5_DIR
SUMMARY_DIR = OUT_DIR / "summaries"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = SUMMARY_DIR / "sign_road_approach_filter.log"

# Approach zone
APPROACH_CUTOFF_M = 5.0

# Earliest approach zone — primary detection (dist < -20m)
EARLIEST_CUTOFF_M = 20.0
EARLIEST_MIN_ROWS = 4

# Pre-near zone: dist -25m to -20m
# Vehicle must be on sign road here to qualify as genuine early turn
PRE_NEAR_MIN_M    = -25.0
PRE_NEAR_MAX_M    = -20.0
PRE_NEAR_MIN_FRAC = 0.5
PRE_NEAR_MIN_ROWS = 2

# Secondary bleed fallback
MIN_SIGN_ROAD_PCT  = 0.25

# Map-match jump
MIN_SUSTAINED_ROWS = 3

# Bearing mismatch — applies to ALL encounters
# forward:  diff must be < this to be valid
# backward: skipped — see classify_encounter comments
# NaN dir:  exclude if diff is between threshold and (180-threshold)
BEARING_MISMATCH_THRESHOLD = 45.0
BEARING_MIN_ROWS = 5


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


def road_mode(series: pd.Series) -> str:
    vals = series.dropna()
    if len(vals) == 0:
        return ""
    m = vals.mode()
    return str(m.iloc[0]).strip() if len(m) else ""


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for v in mask:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def angle_diff(a: float, b: float) -> float:
    """Smallest angular difference between two bearings (0-180°)."""
    d = abs(a - b) % 360
    return min(d, 360 - d)


def compute_bearing(lat1, lon1, lat2, lon2) -> float:
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(lat2)
    y = (math.cos(lat1) * math.sin(lat2) -
         math.sin(lat1) * math.cos(lat2) * math.cos(dlon))
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def get_approach_bearing(approach: pd.DataFrame) -> float | None:
    """Vehicle approach bearing from GPS lat/lon.
    Handles GPS freeze by requiring meaningful position change between
    first and last point (at least 1e-5 degrees ~ 1m)."""
    lat_col = next((c for c in ["lat", "latitude"]        if c in approach.columns), None)
    lon_col = next((c for c in ["lon", "lng", "longitude"] if c in approach.columns), None)
    if lat_col is None or lon_col is None:
        return None

    valid = pd.concat([
        pd.to_numeric(approach[lat_col], errors="coerce").rename("lat"),
        pd.to_numeric(approach[lon_col], errors="coerce").rename("lon"),
    ], axis=1).dropna()

    if len(valid) < BEARING_MIN_ROWS:
        return None

    # Remove duplicate positions (GPS freeze rows)
    deduped = valid.drop_duplicates()
    if len(deduped) < 2:
        return None

    # Check that first and last points are meaningfully different
    lat_diff = abs(deduped["lat"].iloc[0] - deduped["lat"].iloc[-1])
    lon_diff = abs(deduped["lon"].iloc[0] - deduped["lon"].iloc[-1])
    if lat_diff < 1e-5 and lon_diff < 1e-5:
        return None

    try:
        return compute_bearing(
            deduped["lat"].iloc[0],  deduped["lon"].iloc[0],
            deduped["lat"].iloc[-1], deduped["lon"].iloc[-1],
        )
    except Exception:
        return None


def get_way_bearing(enc: pd.DataFrame, ss_way_val: float) -> float | None:
    """Sign way bearing from matched_lat/matched_lon on rows where
    matched_osm_id == ss_way_id."""
    if "matched_osm_id" not in enc.columns:
        return None

    lat_col = next((c for c in ["matched_lat"] if c in enc.columns), None)
    lon_col = next((c for c in ["matched_lon"] if c in enc.columns), None)
    if lat_col is None or lon_col is None:
        return None

    on_way = enc[
        pd.to_numeric(enc["matched_osm_id"], errors="coerce") == ss_way_val
    ].copy()

    if "window_dist_m" in on_way.columns:
        on_way = on_way.sort_values("window_dist_m")

    valid = pd.concat([
        pd.to_numeric(on_way[lat_col], errors="coerce").rename("lat"),
        pd.to_numeric(on_way[lon_col], errors="coerce").rename("lon"),
    ], axis=1).dropna()

    if len(valid) < 2:
        return None

    try:
        return compute_bearing(
            valid["lat"].iloc[0],  valid["lon"].iloc[0],
            valid["lat"].iloc[-1], valid["lon"].iloc[-1],
        )
    except Exception:
        return None


def get_sign_road(enc: pd.DataFrame, ss_way_val: float, road_col: str) -> str:
    if "matched_osm_id" not in enc.columns or road_col not in enc.columns:
        return ""
    on_way = enc[pd.to_numeric(enc["matched_osm_id"], errors="coerce") == ss_way_val]
    return road_mode(on_way[road_col]) if len(on_way) else ""


# ============================================================
# CLASSIFY ONE ENCOUNTER
# ============================================================
def classify_encounter(enc: pd.DataFrame,
                       dist_col: str,
                       road_col: str,
                       way_col: str) -> dict:
    enc = enc.copy()
    enc[dist_col] = pd.to_numeric(enc[dist_col], errors="coerce")

    approach = enc[enc[dist_col] < -APPROACH_CUTOFF_M]
    earliest = enc[enc[dist_col] < -EARLIEST_CUTOFF_M]
    pre_near = enc[
        (enc[dist_col] >= PRE_NEAR_MIN_M) &
        (enc[dist_col] <  PRE_NEAR_MAX_M)
    ]

    result = {
        "keep":             True,
        "reason":           "ok",
        "sign_road":        "",
        "approach_road":    "",
        "earliest_road":    "",
        "pre_near_road":    "",
        "sign_way_pct":     np.nan,
        "sustained":        0,
        "earliest_rows":    len(earliest),
        "pre_near_rows":    len(pre_near),
        "approach_bearing": np.nan,
        "way_bearing":      np.nan,
        "bearing_diff":     np.nan,
    }

    if len(approach) < 3:
        return result

    approach_road = road_mode(approach[road_col]) if road_col in approach.columns else ""
    earliest_road = (
        road_mode(earliest[road_col])
        if road_col in earliest.columns and len(earliest) >= EARLIEST_MIN_ROWS
        else ""
    )
    pre_near_road = (
        road_mode(pre_near[road_col])
        if road_col in pre_near.columns and len(pre_near) >= PRE_NEAR_MIN_ROWS
        else ""
    )

    result["approach_road"] = approach_road
    result["earliest_road"] = earliest_road
    result["pre_near_road"] = pre_near_road

    if not way_col or way_col not in enc.columns:
        return result

    ss_ways = pd.to_numeric(enc[way_col], errors="coerce").dropna()
    if len(ss_ways) == 0:
        return result

    try:
        ss_way_val = float(ss_ways.iloc[0])
    except Exception:
        return result

    sign_road = get_sign_road(enc, ss_way_val, road_col)
    result["sign_road"] = sign_road

    if not sign_road:
        return result

    sign_norm     = sign_road.strip().lower()
    approach_norm = approach_road.strip().lower()
    earliest_norm = earliest_road.strip().lower()

    # ----------------------------------------------------------
    # FAILURE MODE 1: THROUGH-ROAD BLEED — earliest zone
    # ----------------------------------------------------------
    if (len(earliest) >= EARLIEST_MIN_ROWS and
            earliest_norm and sign_norm and
            earliest_norm != sign_norm):

        if road_col in earliest.columns:
            # Require at least 2 earliest rows on sign road to avoid
            # single stray GPS snap rows rescuing bleed encounters
            early_sign_count = (
                earliest[road_col]
                .astype(str).str.strip().str.lower() == sign_norm
            ).sum()

            if early_sign_count < 2:
                # Check pre-near zone: genuine early turn rescue
                pre_near_on_sign = 0.0
                if len(pre_near) >= PRE_NEAR_MIN_ROWS and road_col in pre_near.columns:
                    pre_near_on_sign = (
                        pre_near[road_col]
                        .astype(str).str.strip().str.lower() == sign_norm
                    ).mean()

                if pre_near_on_sign >= PRE_NEAR_MIN_FRAC:
                    result["reason"] = "ok_turn_onto_sign_road"
                    return result

                result["keep"]   = False
                result["reason"] = (
                    f"through_road_bleed_early: "
                    f"earliest={earliest_road!r} "
                    f"sign_road={sign_road!r} "
                    f"pre_near_on_sign={pre_near_on_sign:.0%}"
                )
                return result

    # Way coverage stats
    sign_way_pct = np.nan
    sustained    = 0
    if "matched_osm_id" in enc.columns:
        app_matched  = (
            pd.to_numeric(approach["matched_osm_id"], errors="coerce") == ss_way_val
        ).to_numpy()
        sign_way_pct = float(app_matched.mean())
        sustained    = longest_run(app_matched)
        result["sign_way_pct"] = sign_way_pct
        result["sustained"]    = sustained

    # ----------------------------------------------------------
    # FAILURE MODE 2: THROUGH-ROAD BLEED — secondary
    # ----------------------------------------------------------
    if (len(earliest) < EARLIEST_MIN_ROWS and
            np.isfinite(sign_way_pct) and
            sign_way_pct < MIN_SIGN_ROAD_PCT and
            approach_norm and approach_norm != sign_norm):
        result["keep"]   = False
        result["reason"] = (
            f"through_road_bleed_secondary: "
            f"approach={approach_road!r} "
            f"sign_road={sign_road!r} "
            f"sign_way_pct={sign_way_pct:.0%}"
        )
        return result

    # ----------------------------------------------------------
    # FAILURE MODE 3: MAP-MATCH JUMP
    # ----------------------------------------------------------
    if (np.isfinite(sign_way_pct) and
            sign_way_pct > 0 and
            sustained < MIN_SUSTAINED_ROWS and
            approach_norm and approach_norm != sign_norm):
        result["keep"]   = False
        result["reason"] = (
            f"map_match_jump: "
            f"sustained={sustained} rows "
            f"approach={approach_road!r} "
            f"sign_road={sign_road!r}"
        )
        return result

    # ----------------------------------------------------------
    # FAILURE MODE 4: BEARING MISMATCH
    # Runs for ALL encounters regardless of ss_direction tag.
    # ss_direction is used to determine what alignment is expected.
    # ----------------------------------------------------------

    # Get ss_direction
    ss_direction = None
    for dir_col in ["ss_direction", "ss_dir_mode"]:
        if dir_col in enc.columns:
            vals = enc[dir_col].dropna()
            if len(vals):
                v = str(vals.iloc[0]).strip().lower()
                if v not in ("nan", "none", ""):
                    ss_direction = v
                    break

    app_bearing = get_approach_bearing(approach)
    way_bearing = get_way_bearing(enc, ss_way_val)

    # Only apply bearing check when vehicle was on the sign road throughout
    # the approach. If approach road != sign road, the vehicle turned onto
    # the sign road — bearing mismatch is expected and the check is invalid.
    # Use earliest zone road (dist < -20m) to determine if vehicle was on
    # sign road during approach — more reliable than full approach modal
    # since it's far enough from intersection to avoid GPS jitter snaps.
    # If earliest zone has no road data, fall back to approach road.
    bearing_road_norm = earliest_norm if earliest_norm else approach_norm
    bearing_check_applicable = (
        not bearing_road_norm or
        not sign_norm or
        bearing_road_norm == sign_norm
    )

    if app_bearing is not None and way_bearing is not None and bearing_check_applicable:
        diff = angle_diff(app_bearing, way_bearing)
        result["approach_bearing"] = round(app_bearing, 1)
        result["way_bearing"]      = round(way_bearing, 1)
        result["bearing_diff"]     = round(diff, 1)

        if ss_direction == "forward":
            # Vehicle should travel in same direction as way
            mismatch = diff > BEARING_MISMATCH_THRESHOLD

        elif ss_direction == "backward":
            # Skip bearing check for backward signs — OSM backward convention
            # is ambiguous relative to vehicle approach direction in this
            # pipeline. Backward-tagged encounters are validated upstream.
            mismatch = False


        elif ss_direction in ("both", "alternating"):
            # Sign applies to both directions — never a mismatch
            mismatch = False

        else:
            # No direction tag — exclude if not clearly aligned either way
            mismatch = (
                diff > BEARING_MISMATCH_THRESHOLD and
                diff < (180.0 - BEARING_MISMATCH_THRESHOLD)
            )

        if mismatch:
            result["keep"]   = False
            result["reason"] = (
                f"wrong_direction: "
                f"ss_dir={ss_direction} "
                f"approach={app_bearing:.0f}° "
                f"way={way_bearing:.0f}° "
                f"diff={diff:.0f}°"
            )
            return result

    return result


# ============================================================
# PROCESS ONE FILE
# ============================================================
def process_file(fp: Path) -> dict:
    pid = get_pid(fp.name)
    df  = pd.read_csv(fp, low_memory=False)

    enc_col  = next((c for c in ["enc_id_merged", "encounter_id"]  if c in df.columns), None)
    dist_col = next((c for c in ["window_dist_m"]                  if c in df.columns), None)
    road_col = next((c for c in ["road_name"]                      if c in df.columns), None)
    way_col  = next((c for c in ["ss_way_id", "window_ss_way_id"]  if c in df.columns), None)

    if enc_col is None or dist_col is None:
        flog(f"  {pid}: SKIP — missing enc/dist columns")
        stem = fp.name.replace("_final4_kf_keep.csv", "")
        df.to_csv(OUT_DIR / f"{stem}_final5_keep.csv", index=False)
        return {"participant_id": pid, "n_in": 0, "n_kept": 0,
                "n_early_bleed": 0, "n_secondary_bleed": 0,
                "n_map_jump": 0, "n_wrong_dir": 0,
                "n_excluded": 0, "error": "missing_cols"}

    n_total      = df[enc_col].dropna().nunique()
    excluded_ids = set()
    enc_rows     = []

    for enc_id, enc in df[df[enc_col].notna()].groupby(enc_col, sort=False):
        res = classify_encounter(enc, dist_col, road_col or "", way_col or "")
        enc_rows.append({"participant_id": pid, "encounter_id": str(enc_id), **res})
        if not res["keep"]:
            excluded_ids.add(str(enc_id))

    reasons     = [r["reason"] for r in enc_rows if not r["keep"]]
    n_early     = sum(1 for r in reasons if "early"     in r)
    n_secondary = sum(1 for r in reasons if "secondary" in r)
    n_jump      = sum(1 for r in reasons if "map_match" in r)
    n_wrong_dir = sum(1 for r in reasons if "wrong_dir" in r)
    n_kept      = n_total - len(excluded_ids)

    df["_enc_str"] = df[enc_col].astype(str)
    keep_df    = df[~df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])
    removed_df = df[ df["_enc_str"].isin(excluded_ids)].drop(columns=["_enc_str"])

    stem = fp.name.replace("_final4_kf_keep.csv", "")
    keep_df.to_csv(OUT_DIR / f"{stem}_final5_keep.csv", index=False)
    if len(removed_df):
        removed_df.to_csv(OUT_DIR / f"{stem}_final5_removed.csv", index=False)
    pd.DataFrame(enc_rows).to_csv(
        OUT_DIR / f"{stem}_final5_enc_audit.csv", index=False
    )

    flog(f"  {pid}: {n_total} in → {n_kept} kept  "
         f"(early_bleed: {n_early}, sec_bleed: {n_secondary}, "
         f"map_jump: {n_jump}, wrong_dir: {n_wrong_dir})")

    return {
        "participant_id":    pid,
        "n_in":              n_total,
        "n_kept":            n_kept,
        "n_early_bleed":     n_early,
        "n_secondary_bleed": n_secondary,
        "n_map_jump":        n_jump,
        "n_wrong_dir":       n_wrong_dir,
        "n_excluded":        len(excluded_ids),
    }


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

    flog("=" * 72)
    flog("SIGN ROAD APPROACH FILTER v4")
    flog(f"  Input                     : {INPUT_DIR}")
    flog(f"  Output                    : {OUT_DIR}")
    flog(f"  EARLIEST_CUTOFF_M         : {EARLIEST_CUTOFF_M}m")
    flog(f"  EARLIEST_MIN_ROWS         : {EARLIEST_MIN_ROWS}")
    flog(f"  PRE_NEAR zone             : {PRE_NEAR_MIN_M}m to {PRE_NEAR_MAX_M}m")
    flog(f"  PRE_NEAR_MIN_FRAC         : {PRE_NEAR_MIN_FRAC:.0%}")
    flog(f"  MIN_SIGN_ROAD_PCT         : {MIN_SIGN_ROAD_PCT:.0%}")
    flog(f"  MIN_SUSTAINED_ROWS        : {MIN_SUSTAINED_ROWS}")
    flog(f"  BEARING_MISMATCH_THRESHOLD: {BEARING_MISMATCH_THRESHOLD}°")
    flog(f"  Bearing check             : forward + NaN (backward skipped)")
    flog("=" * 72)
    flog(f"\nFound {len(files)} files\n")

    all_stats = []
    for fp in files:
        all_stats.append(process_file(fp))

    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(SUMMARY_DIR / "ALL_sign_road_approach_summary.csv", index=False)

    flog("\n" + "=" * 72)
    flog("SUMMARY")
    flog("=" * 72)
    flog(f"{'PID':<8}  {'In':>5}  {'Kept':>5}  {'EarlyBld':>9}  "
         f"{'SecBld':>7}  {'MapJmp':>7}  {'WrongDir':>9}  {'Excl':>5}  {'Drop%':>6}")
    flog("-" * 72)
    for _, r in stats_df.iterrows():
        if "error" in r:
            continue
        drop_pct = f"{100*r['n_excluded']/r['n_in']:.0f}%" if r["n_in"] > 0 else "—"
        flog(
            f"{r['participant_id']:<8}  "
            f"{int(r['n_in']):>5}  "
            f"{int(r['n_kept']):>5}  "
            f"{int(r['n_early_bleed']):>9}  "
            f"{int(r['n_secondary_bleed']):>7}  "
            f"{int(r['n_map_jump']):>7}  "
            f"{int(r['n_wrong_dir']):>9}  "
            f"{int(r['n_excluded']):>5}  "
            f"{drop_pct:>6}"
        )
    flog("-" * 72)
    totals = stats_df[["n_in","n_kept","n_early_bleed","n_secondary_bleed",
                        "n_map_jump","n_wrong_dir","n_excluded"]].sum()
    drop_pct = f"{100*totals['n_excluded']/totals['n_in']:.0f}%"
    flog(
        f"{'TOTAL':<8}  "
        f"{int(totals['n_in']):>5}  "
        f"{int(totals['n_kept']):>5}  "
        f"{int(totals['n_early_bleed']):>9}  "
        f"{int(totals['n_secondary_bleed']):>7}  "
        f"{int(totals['n_map_jump']):>7}  "
        f"{int(totals['n_wrong_dir']):>9}  "
        f"{int(totals['n_excluded']):>5}  "
        f"{drop_pct:>6}"
    )
    flog(f"\nSaved: {SUMMARY_DIR / 'ALL_sign_road_approach_summary.csv'}")
    flog("DONE")


if __name__ == "__main__":
    main()