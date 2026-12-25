# pipeline/ — Processing Scripts

Raw GPS/IMU telemetry → stop-sign encounters → **stop behaviour classes**
(full stop, brief stop, rolling stop, moderate deceleration, no stop).

Run the steps in order. Each step skips participants whose output already
exists (use `--force` where offered to redo) and accepts `--pid` to process
selected participants only.

---

## Pipeline order

| # | Script | Input → Output |
| --- | --- | --- |
| 01 | `01_prepare_pipeline_inputs.py` | `SOURCE_DIR/*_gps.parquet` + `*_imu.parquet` → `GPS_DIR/*_gps_pipeline.parquet` + `*_imu_pipeline.parquet` |
| 02 | `02_imu_rotation.py` | `GPS_DIR/*_imu_pipeline.parquet` → `IMU_ROT_DIR/` |
| 03 | `03_merge_and_downsample.py` | `GPS_DIR/*_gps_pipeline.parquet` + `IMU_ROT_DIR/` → `MERGED_DIR/*_merged_12p5hz.csv` |
| **04r** | **`04r_rebuild_speed.py`** | `MERGED_DIR/` → `REBUILT_SPEED_DIR/` (rebuilt speed; **use this**) |
| 04 | `04_kalman_filter_speed.py` | `MERGED_DIR/` → `KF_SPEED_DIR/` (*legacy*, only to reproduce old outputs) |
| 05 | `05_map_matching.py` | `GPS_DIR/` + `MERGED_DIR/` + road PKLs → `MAPMATCH_DIR/` |
| 06 | `06_associate_stop_signs.py` | `MAPMATCH_DIR/` + stop sign PKL → `STOPS_DIR/` |
| 07 | `07_extract_stop_windows.py` | `STOPS_DIR/` → `WINDOWS_RAW_DIR/` (−30 m to +20 m around the sign) |
| 08 | `08_filter_stop_windows.py` | `WINDOWS_RAW_DIR/` → `WINDOWS_FILT_DIR/` |
| 09 | `09_bearing_filter.py` | `WINDOWS_FILT_DIR/` → `WINDOWS_BEAR_DIR/` |
| 10 | `10_traffic_signal_filter.py` | `WINDOWS_BEAR_DIR/` → `WINDOWS_SIG_DIR/` |
| 11 | `11_directional_quality_filter.py` | `WINDOWS_SIG_DIR/` → `WINDOWS_QUAL_DIR/` |
| 12 | `12_speed_limit_filter.py` | `WINDOWS_QUAL_DIR/` → `WINDOWS_FINAL2_DIR/` |
| 13 | `13_minor_stop_filter.py` | `WINDOWS_FINAL2_DIR/` → `WINDOWS_FINAL3_DIR/` |
| 14 | `14_road_bleed_filter.py` | `WINDOWS_FINAL3_DIR/` → `WINDOWS_FINAL4_DIR/` |
| 15 | `15_merge_kf_speed.py` | `WINDOWS_FINAL4_DIR/` + `SPEED_DIR/` → `WINDOWS_FINAL4_KF_DIR/` |
| 15b | `15b_sign_road_approach_filter.py` | `WINDOWS_FINAL4_KF_DIR/` → `WINDOWS_FINAL5_DIR/` |
| 16 | `16_build_freeflow_baseline.py` | `STOPS_DIR/` → `BASELINES_DIR/` |
| 17a | `17a_classify_cohort_a.py` | `WINDOWS_FINAL5_DIR/` + `BASELINES_DIR/` → `CALGARY_ENC_DIR/` (stop duration, minimum speed) |
| 17r | `17r_classify_freeflow_50m_median.py` | `STOPS_DIR/` + `SPEED_DIR/` + `CALGARY_ENC_DIR/` → `FREEFLOW_50M_DIR/` + `REVISED_CLASS_DIR/` |
| **19** | **`19_classify_final.py`** | `REVISED_CLASS_DIR/` + `WINDOWS_FINAL5_DIR/` + `STOPS_DIR/` + `SPEED_DIR/` → `FINAL_CLASS_DIR/` (**final classes**) |
| 17b, 18 | `17b_classify_cohort_b.py`, `18_make_combined_summaries.py` | older approach-window format and summaries (see below) |

`SPEED_DIR` is `REBUILT_SPEED_DIR` by default. Set
`STOP_SIGN_SPEED_SOURCE=kf` to run steps 15, 17r and 19 on the legacy speed
instead (not recommended; see `docs/METHODS.md`).

---

## What the new steps do

**Step 04r — rebuilt speed.** The device stores trips as overlapping ~10-s
segments and the merged rows repeat each 1 Hz GPS fix ~12 times. The legacy
filter (step 04) restarted every segment and treated every repeated fix as a
new measurement, which produced speed jumps. Step 04r removes the overlaps,
uses each GPS fix once at its own time (corrected for GPS latency), fits the
forward acceleration from the accelerometer to the GPS speed change per trip,
and runs a Kalman filter with a backward (RTS) smoother. Output keeps the
legacy file name and the column name `speed_kf_kmh`, so steps 15 and 17r read
it unchanged. Check it against CAN speed where available:
`python tools/validate_speed_vs_can.py --pid <PID>`.

**Step 15b** removes encounters where the vehicle was not on the sign's road
(through-road bleed, map-match jumps) or the sign faces another direction.

**Step 17r** builds 50-m free-flow windows and flags encounters at excluded
sign nodes (`config/excluded_sign_ids.txt`, empty by default).

**Step 19 — final classes.** Full, brief and rolling stops come from the
stationary time and minimum combined speed min(GPS, rebuilt) in the −30 m to
+20 m window. Encounters with a minimum above 8.047 km/h (5 mph) are compared
with the driver's own free-flow driving: the largest ordered speed drop
before the sign (D3) against the median of the same statistic in free-flow
windows with the same number of samples, the same split point and a similar
duration. Above the median → *moderate deceleration*, otherwise *no stop*.
`class_final` uses the rebuilt speed; `class_final_gpsref` builds the free-flow
reference on GPS speed (sensitivity). Full rules: `docs/METHODS.md`.

---

## Older formats

`17b_classify_cohort_b.py` is only for the older approach-window CSV format
(`TORONTO_WIN_DIR`). Data in the current parquet format (both cohorts) go
through steps 01–19 as above. `17a_classify_calgary.py` and
`17b_classify_toronto.py` are kept as aliases of the cohort A / B scripts.

## Path configuration

One environment variable drives everything:

```bash
export STOP_SIGN_BASE_DIR=/path/to/your/project
```

Fine-grained overrides are listed in `config/settings.py` (for example
`STOP_SIGN_MERGED_DIR`, `STOP_SIGN_REBUILT_SPEED_DIR`, `STOP_SIGN_FINAL_CLASS_DIR`).

## OSM prerequisites

Steps 05, 06, 09 and 13 need pre-built OSM asset `.pkl` files (road networks
and stop-sign nodes). Place them under `$STOP_SIGN_BASE_DIR/osm/` or set
`STOP_SIGN_OSM_BASE`. Building these files is not included.

## Final output columns (step 19)

| Column | Description |
| --- | --- |
| `participant_id`, `encounter_id` | identifiers (your own codes) |
| `zero_run_s` | stationary time in the window (s) |
| `v_min_comb` | minimum combined speed min(GPS, rebuilt) in the window (km/h) |
| `class_final` | full_stop / brief_stop / rolling_stop / moderate_deceleration / no_stop / unresolved / unclassified |
| `class_final_gpsref` | same, free-flow reference built on GPS speed (sensitivity) |
| `class_17r` | step 17r class (50-m max−min rule), for comparison |
| `exclude_yield_sign` | encounter at a node in the excluded-sign list |
| `n`, `k`, `dur`, `D3` | higher-speed encounters: window samples, samples up to the sign, duration (s), ordered drop (km/h) |
| `tier_*`, `nwin_*`, `ref_*` | reference tier, number of matched free-flow windows, P50 reference drop (km/h) |

No positions are written to the step 19 output.
