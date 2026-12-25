"""
config/settings.py
==================
All runtime paths and constants for the stop sign behaviour pipeline.

Configuration via environment variables — no hardcoded paths.

Quickest setup:
    export STOP_SIGN_BASE_DIR=/path/to/your/project
    python app.py

Full override (if your folder layout differs):
    export STOP_SIGN_COHORT_A_DIR=/path/to/stop_classification_v5c_final5
    export STOP_SIGN_TORONTO_DIR=/path/to/Data_approach_windows_v6_reclassified_imuspeed
    export STOP_SIGN_OUTPUT_DIR=/path/to/outputs
"""
import os
from pathlib import Path

# ── Root project directory ────────────────────────────────────────────────────
# Set via:  export STOP_SIGN_BASE_DIR=/your/data/path
# Default:  current working directory (useful for relative layouts)
BASE_DIR = Path(os.environ.get("STOP_SIGN_BASE_DIR", ".")).resolve()

# ── Cohort A (C* prefix) — encounter-level CSVs from classify_stop_windows step ─
# Each file: one row per encounter, columns include enc_class, min_combined_speed_kmh,
# zero_run_s, maxspeed_kmh_context, participant_id, etc.
# Override: export STOP_SIGN_COHORT_A_DIR=/absolute/path
CALGARY_ENC_DIR = Path(
    os.environ.get(
        "STOP_SIGN_COHORT_A_DIR",
        BASE_DIR / "mapmatching_from_gps_parquet_local" / "stop_classification_v5c_final5",
    )
)

# ── Cohort B (T* prefix) — row-level window CSVs (collapsed to encounter level on load) ─
# Override: export STOP_SIGN_COHORT_B_DIR=/absolute/path
TORONTO_WIN_DIR = Path(
    os.environ.get(
        "STOP_SIGN_COHORT_B_DIR",
        BASE_DIR / "Data_approach_windows_v6_reclassified_imuspeed",
    )
)

# ── Output directory ──────────────────────────────────────────────────────────
# Override: export STOP_SIGN_OUTPUT_DIR=/absolute/path
OUTPUT_DIR = Path(
    os.environ.get(
        "STOP_SIGN_OUTPUT_DIR",
        BASE_DIR / "outputs" / "stop_sign_plots",
    )
)

# ── Pipeline input/intermediate directories ───────────────────────────────────
# All intermediate outputs live under this common parent:
_PIPE = BASE_DIR / "mapmatching_from_gps_parquet_local"

# Step 01 — per-participant source parquets (<PID>_gps.parquet, <PID>_imu.parquet)
SOURCE_DIR = Path(os.environ.get("STOP_SIGN_SOURCE_DIR", BASE_DIR / "participant_data_new"))

# Step 02 — merge + downsample raw parquets to 12.5 Hz CSVs
# GPS_DIR is also the output of step 01 (*_gps_pipeline.parquet, *_imu_pipeline.parquet)
GPS_DIR    = Path(os.environ.get("STOP_SIGN_GPS_DIR",    BASE_DIR / "pipeline_inputs"))
MERGED_DIR = Path(os.environ.get("STOP_SIGN_MERGED_DIR", _PIPE / "merged_csv_downsampled_12p5hz_streaming"))

# Step 03 — IMU rotation output (run BEFORE step 02 if using rotated accel)
IMU_ROT_DIR = Path(os.environ.get("STOP_SIGN_IMU_ROT_DIR", BASE_DIR / "pipeline_imu_rotated"))

# Step 04 — LEGACY Kalman filter speed (kept for reproducing older outputs only)
KF_SPEED_DIR = Path(os.environ.get("STOP_SIGN_KF_DIR",  MERGED_DIR / "with_kf_speed"))

# Step 04r — rebuilt speed (de-overlapped segments, each GPS fix used once,
# IMU forward acceleration fitted per trip, Kalman filter + RTS smoother).
# Written under the same file name and column name (speed_kf_kmh) as step 04,
# so steps 15 and 17r can read either source.
REBUILT_SPEED_DIR = Path(os.environ.get("STOP_SIGN_REBUILT_SPEED_DIR",
                                        MERGED_DIR / "with_rebuilt_speed"))

# Which speed the classification steps (15, 17r, 19) read:
#   "rebuilt" (default, recommended) -> REBUILT_SPEED_DIR
#   "kf"      (legacy)               -> KF_SPEED_DIR
SPEED_SOURCE = os.environ.get("STOP_SIGN_SPEED_SOURCE", "rebuilt").strip().lower()
if SPEED_SOURCE not in ("rebuilt", "kf"):
    raise ValueError("STOP_SIGN_SPEED_SOURCE must be 'rebuilt' or 'kf'")
SPEED_DIR = REBUILT_SPEED_DIR if SPEED_SOURCE == "rebuilt" else KF_SPEED_DIR

# Step 05 — map matching output
MAPMATCH_DIR = Path(os.environ.get("STOP_SIGN_MM_DIR",  _PIPE / "merged_12p5hz_with_mapmatch"))

# Step 06 — stop sign association
STOPS_DIR = Path(os.environ.get("STOP_SIGN_STOPS_DIR",  _PIPE / "merged_12p5hz_with_mapmatch_stops_v5"))

# Steps 07–15b — sequential filter chain
WINDOWS_RAW_DIR    = _PIPE / "stop_windows_v5c"
WINDOWS_FILT_DIR   = _PIPE / "stop_windows_v5c_filtered"
WINDOWS_BEAR_DIR   = _PIPE / "stop_windows_v5c_bearing_filtered"
WINDOWS_SIG_DIR    = _PIPE / "stop_windows_v5c_signal_filtered"
WINDOWS_QUAL_DIR   = _PIPE / "stop_windows_v5c_final"
WINDOWS_FINAL2_DIR = _PIPE / "stop_windows_v5c_final2"
WINDOWS_FINAL3_DIR = _PIPE / "stop_windows_v5c_final3"
WINDOWS_FINAL4_DIR = _PIPE / "stop_windows_v5c_final4"
WINDOWS_FINAL4_KF_DIR = _PIPE / "stop_windows_v5c_final4_kf"   # step 15 output
WINDOWS_FINAL5_DIR = _PIPE / "stop_windows_v5c_final5"         # step 15b output

# Step 16 — free-flow speed baseline
BASELINES_DIR = _PIPE / "stop_baselines_v5"

# Step 17r — 50-m free-flow windows and final (median rule) classification
FREEFLOW_50M_DIR  = _PIPE / "freeflow_50m_windows"
REVISED_CLASS_DIR = _PIPE / "stop_classification_revised_median"

# Step 19 — final stop classes (ordered speed drop vs own free-flow median)
FINAL_CLASS_DIR = Path(os.environ.get("STOP_SIGN_FINAL_CLASS_DIR", _PIPE / "stop_classification_final"))

# OSM stop-sign nodes to exclude (e.g. tagged as stop in OSM but a yield sign
# on the ground). One integer node ID per line; '#' starts a comment.
# The shipped file is empty — add your own IDs after checking them.
EXCLUDED_SIGNS_FILE = Path(os.environ.get(
    "STOP_SIGN_EXCLUDED_SIGNS", Path(__file__).resolve().parent / "excluded_sign_ids.txt"))


def _read_id_list(fp: Path) -> frozenset:
    if not fp.exists():
        return frozenset()
    ids = []
    for line in fp.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(int(float(line)))
    return frozenset(ids)


EXCLUDED_SIGN_IDS = _read_id_list(EXCLUDED_SIGNS_FILE)

# Step 17b — Cohort B classification output
TORONTO_CLASS_DIR = _PIPE / "stop_classification_toronto_v5c"

# Step 18 — combined cohort summaries
COMBINED_DIR = BASE_DIR / "combined_cohort_summaries_v5c"

# OSM assets (pipeline steps 05, 09, 13)
OSM_BASE       = Path(os.environ.get("STOP_SIGN_OSM_BASE", BASE_DIR / "osm"))
STOP_SIGNS_PKL = Path(os.environ.get("STOP_SIGN_STOP_SIGNS_PKL",
                      OSM_BASE / "stop_signs" / "stop_signs_relinked_v3.pkl"))
ALBERTA_ROADS  = Path(os.environ.get("STOP_SIGN_ALBERTA_ROADS",
                      OSM_BASE / "road_networks" / "alberta_roads_with_nodes.pkl"))
ONTARIO_ROADS  = Path(os.environ.get("STOP_SIGN_ONTARIO_ROADS",
                      OSM_BASE / "road_networks" / "ontario_roads_with_nodes.pkl"))
SASK_ROADS     = Path(os.environ.get("STOP_SIGN_SASK_ROADS",
                      OSM_BASE / "road_networks" / "saskatchewan_roads_with_nodes.pkl"))

# ── Classification constants ──────────────────────────────────────────────────
CLASS_ORDER = [
    "full_stop",
    "candidate_full_stop",
    "rolling_stop",
    "candidate_rolling_stop",
    "no_stop",
]

CLASS_COLORS = {
    "full_stop":               "#2196F3",   # blue
    "candidate_full_stop":     "#64B5F6",   # light blue
    "rolling_stop":            "#FF9800",   # orange
    "candidate_rolling_stop":  "#FFB74D",   # light orange
    "no_stop":                 "#F44336",   # red
    "unknown":                 "#9E9E9E",   # grey
    "unclassified":            "#9E9E9E",
}

CLASS_LABELS = {
    "full_stop":               "Full Stop",
    "candidate_full_stop":     "Candidate Full Stop",
    "rolling_stop":            "Rolling Stop",
    "candidate_rolling_stop":  "Candidate Rolling Stop",
    "no_stop":                 "No Stop",
    "unknown":                 "Unknown",
    "unclassified":            "Unclassified",
}

# ── Behaviour thresholds (must match classify_stop_windows_kf_filter_v5c.py) ──
ROLLING_MAX_KMH   = 8.047          # 5 mph — upper bound for rolling stop
FULL_STOP_MIN_S   = 3.0            # minimum zero-speed duration for a full stop
IMU_HZ            = 12.5           # IMU sampling rate (Hz)

# ── Approach window geometry ──────────────────────────────────────────────────
APPROACH_PRE_M    = 30.0           # metres before stop sign
APPROACH_POST_M   = 20.0           # metres after stop sign

# ── Road type classification ──────────────────────────────────────────────────
URBAN_ROAD_TYPES = {
    "residential", "tertiary", "secondary", "primary",
    "unclassified", "service", "living_street",
}
RURAL_ROAD_TYPES = {
    "trunk", "trunk_link", "motorway", "motorway_link",
}

# ── UTC offsets for local time calculation ────────────────────────────────────
# UTC offsets by site name (as stored in the 'site' column).
# Adjust to match your deployment regions.
SITE_UTC_OFFSETS = {"calgary": -6, "toronto": -5}
