# pipeline/ — Processing Scripts

This directory holds the processing pipeline that converts raw
GPS/IMU/parquet telemetry into classified encounter-level CSVs.

**You do not need to run the pipeline** if you already have classified
encounter CSVs.  Copy them to the directories in `config/settings.py`
and run `python app.py` directly.

---

## Pipeline order

| # | Script | Input → Output |
|---|--------|----------------|
| 02 | `02_imu_rotation.py` | `GPS_DIR/*_imu_pipeline.parquet` → `IMU_ROT_DIR/` |
| 03 | `03_merge_and_downsample.py` | `GPS_DIR/*_gps.parquet` + `IMU_ROT_DIR/*_imu.parquet` → `MERGED_DIR/` |
| 04 | `04_kalman_filter_speed.py` | `MERGED_DIR/` → `KF_SPEED_DIR/` |
| 05 | `05_map_matching.py` | `GPS_DIR/` + `MERGED_DIR/` + road PKLs → `MAPMATCH_DIR/` |
| 06 | `06_associate_stop_signs.py` | `MAPMATCH_DIR/` + stop sign PKL → `STOPS_DIR/` |
| 07 | `07_extract_stop_windows.py` | `STOPS_DIR/` → `WINDOWS_RAW_DIR/` |
| 08 | `08_filter_stop_windows.py` | `WINDOWS_RAW_DIR/` → `WINDOWS_FILT_DIR/` |
| 09 | `09_bearing_filter.py` | `WINDOWS_FILT_DIR/` → `WINDOWS_BEAR_DIR/` |
| 10 | `10_traffic_signal_filter.py` | `WINDOWS_BEAR_DIR/` → `WINDOWS_SIG_DIR/` |
| 11 | `11_directional_quality_filter.py` | `WINDOWS_SIG_DIR/` → `WINDOWS_QUAL_DIR/` |
| 12 | `12_speed_limit_filter.py` | `WINDOWS_QUAL_DIR/` → `WINDOWS_FINAL2_DIR/` |
| 13 | `13_minor_stop_filter.py` | `WINDOWS_FINAL2_DIR/` → `WINDOWS_FINAL3_DIR/` |
| 14 | `14_road_bleed_filter.py` | `WINDOWS_FINAL3_DIR/` → `WINDOWS_FINAL4_DIR/` |
| 15 | `15_merge_kf_speed.py` | `WINDOWS_FINAL4_DIR/` + `KF_SPEED_DIR/` → `WINDOWS_FINAL5_DIR/` |
| 16 | `16_build_freeflow_baseline.py` | `STOPS_DIR/` → `BASELINES_DIR/` |
| 17a | `17a_classify_cohort_a.py` | `WINDOWS_FINAL5_DIR/` + `BASELINES_DIR/` → `CALGARY_ENC_DIR/` |
| 17b | `17b_classify_cohort_b.py` | `TORONTO_WIN_DIR/` + `BASELINES_DIR/` → `TORONTO_CLASS_DIR/` |
| 18 | `18_make_combined_summaries.py` | `CALGARY_ENC_DIR/` + `TORONTO_CLASS_DIR/` → `COMBINED_DIR/` |

> **Step 01** (fix_pipeline_inputs) is not included here — it prepares raw
> device exports into the `pipeline_inputs/` layout expected by step 02.

After step 17a/b, run `python app.py` to generate the three output plots.

---

## Why IMU rotation is step 02 (before merge)

`accel_y_Rot` (rotated longitudinal acceleration) is the primary input to
the Kalman filter in step 04.  By rotating first, the rotated columns are
present in every merged CSV and flow through the entire pipeline without
any extra join steps.  Step 03 reads IMU from `IMU_ROT_DIR/` (rotated)
rather than `GPS_DIR/` (raw), so the handoff is automatic.

---

## Path configuration

One environment variable drives everything:

```bash
export STOP_SIGN_BASE_DIR=/path/to/your/project
python pipeline/02_imu_rotation.py
python pipeline/03_merge_and_downsample.py
# … continue in order
```

Fine-grained overrides (see `config/settings.py` for all variables):

```bash
export STOP_SIGN_GPS_DIR=/data/pipeline_inputs
export STOP_SIGN_IMU_ROT_DIR=/data/pipeline_imu_rotated
export STOP_SIGN_MERGED_DIR=/data/merged_12p5hz
```

---

## OSM prerequisites

Steps 05, 09, and 13 require pre-built OSM asset `.pkl` files.
Place them under `$STOP_SIGN_BASE_DIR/osm/` or set `STOP_SIGN_OSM_BASE`.

---

## Expected output columns (steps 17a/b)

| Column | Description |
|--------|-------------|
| `participant_id` | e.g. C101, T104 |
| `encounter_id` | sequential encounter index |
| `enc_class` | full_stop / candidate_full_stop / rolling_stop / candidate_rolling_stop / no_stop |
| `min_combined_speed_kmh` | minimum approach speed (km/h) |
| `speed_drop_kmh` | speed reduction (max − min) |
| `zero_run_s` | zero-speed run duration (seconds) |
| `maxspeed_kmh_context` | posted speed limit |
| `ss_lat`, `ss_lon` | stop sign coordinates |
| `trip_id` | trip identifier |
