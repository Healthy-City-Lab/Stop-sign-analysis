#!/usr/bin/env python3
from __future__ import annotations
"""
16_build_freeflow_baseline.py
Computes per-participant free-flow speed baseline by speed-limit zone.
Input: STOPS_DIR/
Output: BASELINES_DIR/
"""
# ── PATH CONFIGURATION ────────────────────────────────────────────────────────
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import (
    STOPS_DIR,
    BASELINES_DIR,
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


from pathlib import Path
from collections import defaultdict
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

# ============================================================
# FREE-FLOW BASELINE (participant x posted speed limit)
# Notebook-aligned logic, adapted to current v5 files.
#
# Main notebook logic preserved:
# - keep low-speed zones; only remove true stops / jitter (speed < 1 km/h)
# - remove stop-sign influence rows
# - remove high-dynamics rows (cruise-only baseline)
# - canonicalize posted speed limits
# - remove maxspeed mis-joins using speed-limit consistency filters
# - define free-flow relative to posted limit (strict, else relaxed)
# - compute participant x posted-limit mean/std
# - apply STD floor
# ============================================================

INPUT_DIR = STOPS_DIR
GLOB = "*_merged_12p5hz_with_mapmatch_stops_v5.csv"

OUT_DIR = BASELINES_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "participant_speedlimit_freeflow_baseline_v5.csv"
OUT_QC_JSON = OUT_DIR / "baseline_qc_v5.json"
OUT_LOG = OUT_DIR / "baseline_run_v5.log"

CHUNKSIZE = 400_000
LOW_MEMORY = True

# Keep low-speed zones; only remove true stops / jitter
MIN_SPEED_KMH = 1.0
MAX_SPEED_KMH = 160.0

# Stop-sign influence removal
NEAR_STOP_DIST_M = 30.0
DROP_IF_APPROACH_ZONE = True
DROP_IF_STOP_WARNING = True

# High dynamics removal (cruise only)
USE_DYNAMICS_FILTER = True
MAX_ACCEL_HORIZ_MPS2 = 0.60
MAX_YAW_RATE_DPS = 8.0

# Posted-limit canonicalization
CANON_LIMITS = np.array([10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130], dtype=float)
LIMIT_MIN, LIMIT_MAX = 10.0, 130.0

# Speed-limit consistency filter
MAX_SPEED_OVER_LIMIT_FACTOR = 1.30
LOW_LIMITS = {10.0, 15.0, 20.0, 30.0}
LOW_LIMIT_FAST_SPEED_CUTOFF = 60.0

# Free-flow definition relative to posted limit
FREEFLOW_FRAC_STRICT = 0.75
FREEFLOW_FRAC_RELAX = 0.65

MIN_GROUP_N = 80
STD_FLOOR = 2.0


def log(msg: str) -> None:
    print(msg, flush=True)
    with open(OUT_LOG, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n")


def participant_from_filename(fp: Path) -> str:
    m = re.match(r"([A-Za-z]\d{3})", fp.name)
    return m.group(1) if m else fp.stem.split("_")[0]


def to_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    ss = s.astype(str).str.strip().str.lower()
    return ss.isin(["1", "1.0", "true", "t", "yes", "y"])


def canonicalize_limit(x) -> float:
    try:
        x = float(x)
    except Exception:
        return np.nan
    if not np.isfinite(x) or x <= 0 or x > 200:
        return np.nan
    return float(CANON_LIMITS[np.argmin(np.abs(CANON_LIMITS - x))])


def first_existing(cols, candidates):
    for c in candidates:
        if c in cols:
            return c
    return None


class RunningMoments:
    __slots__ = ("n", "sum", "sumsq")

    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def update(self, arr: np.ndarray):
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        self.n += int(arr.size)
        self.sum += float(arr.sum())
        self.sumsq += float((arr * arr).sum())

    def mean(self) -> float:
        return float(self.sum / self.n) if self.n else np.nan

    def std(self) -> float:
        if self.n < 2:
            return np.nan
        m = self.mean()
        var = (self.sumsq - self.n * m * m) / (self.n - 1)
        return float(np.sqrt(max(var, 0.0)))


def main() -> None:
    if OUT_LOG.exists():
        OUT_LOG.unlink()

    moments = defaultdict(RunningMoments)
    counts = defaultdict(int)

    qc = {
        "files": 0,
        "rows_total": 0,
        "rows_after_basic": 0,
        "rows_after_stop_filters": 0,
        "rows_after_dynamics": 0,
        "rows_removed_inconsistent_limit": 0,
        "rows_removed_low_limit_fast": 0,
        "rows_after_freeflow": 0,
        "groups_kept": 0,
        "participant_limit_pairs": 0,
    }

    files = sorted(INPUT_DIR.glob(GLOB))
    files = [f for f in files if _pid_match(f.name.split('_')[0])]
    log(f"Found files: {len(files)}")
    if not files:
        raise FileNotFoundError(f"No input files found in {INPUT_DIR}")

    for fp in tqdm(files, desc="Compute baselines"):
        pid = participant_from_filename(fp)
        qc["files"] += 1
        log(f"Processing {pid}: {fp.name}")

        for chunk in pd.read_csv(fp, chunksize=CHUNKSIZE, low_memory=LOW_MEMORY):
            if len(chunk) == 0:
                continue

            qc["rows_total"] += len(chunk)

            speed_col = first_existing(chunk.columns, ["speed", "speed_kmh"])
            limit_col = first_existing(chunk.columns, ["maxspeed_kmh", "speed_limit", "maxspeed"])
            if speed_col is None or limit_col is None:
                continue

            work = chunk.copy()
            work["speed"] = pd.to_numeric(work[speed_col], errors="coerce")
            work["maxspeed_kmh"] = pd.to_numeric(work[limit_col], errors="coerce").apply(canonicalize_limit)

            # Basic validity
            work = work.dropna(subset=["speed", "maxspeed_kmh"])
            work = work[work["speed"].between(0, MAX_SPEED_KMH)]
            work = work[work["maxspeed_kmh"].between(LIMIT_MIN, LIMIT_MAX)]
            work = work[work["speed"] >= MIN_SPEED_KMH]
            if len(work) == 0:
                continue
            qc["rows_after_basic"] += len(work)

            # Stop-sign influence removal
            near_stop_col = first_existing(work.columns, [
                "nearest_stop_sign_dist_m", "ss_dist_m", "distance_to_stop_sign_m"
            ])
            if near_stop_col is not None and NEAR_STOP_DIST_M is not None:
                d = pd.to_numeric(work[near_stop_col], errors="coerce")
                work = work[(d.isna()) | (d > NEAR_STOP_DIST_M)]

            if DROP_IF_APPROACH_ZONE:
                approach_col = first_existing(work.columns, ["in_approach_zone"])
                if approach_col is not None:
                    work = work[~to_bool_series(work[approach_col])]

            if DROP_IF_STOP_WARNING:
                stop_warn_col = first_existing(work.columns, ["stop_warning"])
                if stop_warn_col is not None:
                    work = work[~to_bool_series(work[stop_warn_col])]

            # Also drop explicit stop-sign encounter rows if present in current files
            enc_flag_col = first_existing(work.columns, ["ss_encounter"])
            if enc_flag_col is not None:
                work = work[~to_bool_series(work[enc_flag_col])]

            if len(work) == 0:
                continue
            qc["rows_after_stop_filters"] += len(work)

            # High dynamics removal
            if USE_DYNAMICS_FILTER:
                ax_col = first_existing(work.columns, ["accel_x_Rot", "accelX_Rot", "accel_x_rot"])
                ay_col = first_existing(work.columns, ["accel_y_Rot", "accelY_Rot", "accel_y_rot"])
                if ax_col is not None and ay_col is not None:
                    ax = pd.to_numeric(work[ax_col], errors="coerce")
                    ay = pd.to_numeric(work[ay_col], errors="coerce")
                    a_h = np.sqrt(ax * ax + ay * ay)
                    work = work[a_h.notna() & (a_h <= MAX_ACCEL_HORIZ_MPS2)]

                gz_col = first_existing(work.columns, ["gyro_z_Rot", "gyroZ_Rot", "gyro_z_rot"])
                if gz_col is not None:
                    gz = pd.to_numeric(work[gz_col], errors="coerce")
                    work = work[gz.notna() & (gz.abs() <= MAX_YAW_RATE_DPS)]

            if len(work) == 0:
                continue
            qc["rows_after_dynamics"] += len(work)

            # Speed-limit consistency filter
            before = len(work)
            work = work[work["speed"] <= MAX_SPEED_OVER_LIMIT_FACTOR * work["maxspeed_kmh"]]
            qc["rows_removed_inconsistent_limit"] += int(before - len(work))

            before2 = len(work)
            bad_low = work["maxspeed_kmh"].isin(LOW_LIMITS) & (work["speed"] > LOW_LIMIT_FAST_SPEED_CUTOFF)
            work = work[~bad_low]
            qc["rows_removed_low_limit_fast"] += int(before2 - len(work))

            if len(work) == 0:
                continue

            # Free-flow
            strict = work[work["speed"] >= FREEFLOW_FRAC_STRICT * work["maxspeed_kmh"]]
            relax = work[work["speed"] >= FREEFLOW_FRAC_RELAX * work["maxspeed_kmh"]]
            use = strict if len(strict) >= MIN_GROUP_N else relax

            if len(use) == 0:
                continue
            qc["rows_after_freeflow"] += len(use)

            # Group by posted limit for participant baseline
            for lim, g in use.groupby("maxspeed_kmh", sort=False):
                if len(g) < MIN_GROUP_N:
                    continue

                sp = pd.to_numeric(g["speed"], errors="coerce").dropna()

                # IQR trimming
                q1 = sp.quantile(0.25)
                q3 = sp.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                sp = sp[(sp >= lower) & (sp <= upper)]

                if len(sp) < MIN_GROUP_N:
                    continue

                key = (pid, float(lim))
                arr = sp.to_numpy(dtype=float)
                moments[key].update(arr)
                counts[key] += int(arr.size)
                qc["groups_kept"] += 1

    rows = []
    for (pid, lim), m in moments.items():
        stdv = m.std()
        rows.append({
            "participant_id": pid,
            "maxspeed_kmh": float(lim),
            "baseline_mean_speed_kmh": m.mean(),
            "baseline_std_speed_kmh": max(stdv, STD_FLOOR) if np.isfinite(stdv) else STD_FLOOR,
            "n_samples": int(counts[(pid, lim)]),
        })

    baseline_df = pd.DataFrame(rows)
    if baseline_df.empty:
        raise ValueError("No baseline rows were produced. Check columns / thresholds.")

    baseline_df = baseline_df.sort_values(["participant_id", "maxspeed_kmh"]).reset_index(drop=True)
    qc["participant_limit_pairs"] = int(len(baseline_df))

    baseline_df.to_csv(OUT_CSV, index=False)
    with open(OUT_QC_JSON, "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)

    log(f"Saved baseline CSV: {OUT_CSV}")
    log(f"Saved QC JSON:     {OUT_QC_JSON}")
    log(f"Participant-limit pairs: {len(baseline_df)}")
    log("\nQC summary:")
    for k, v in qc.items():
        log(f"  {k}: {v}")

    log("\nHead:")
    log(baseline_df.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
