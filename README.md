# Stop Sign Behaviour Analysis

A pipeline that classifies stop-sign behaviour from naturalistic driving data
(GPS + IMU recorded in the vehicle). Every stop-sign encounter is labelled
**full stop, brief stop, rolling stop, moderate deceleration or no stop**.

Built for a multi-site naturalistic driving study with two cohorts
(`C*` and `T*` participant-code prefixes). **No data are included.**

---

## What is new in version 2

| Change | Why |
| --- | --- |
| **Step 04r — rebuilt speed** replaces the legacy Kalman speed (step 04) | The legacy speed restarted every ~10-s recording segment and reused each 1 Hz GPS fix ~12 times, which created speed jumps. The rebuilt speed removes segment overlaps, uses each GPS fix once, fits the accelerometer to GPS per trip, and smooths with a Kalman filter + RTS smoother. |
| **Step 19 — final classes** | Higher-speed approaches are split into *moderate deceleration* vs *no stop* by comparing the ordered speed drop before the sign with the driver's own free-flow driving (matched sample count, split point and duration). A GPS-reference version is provided as a sensitivity check. |
| Steps 01, 15b, 17r added | input preparation; sign-road / direction filter; 50-m free-flow windows and excluded-sign flag |
| `tools/validate_speed_vs_can.py` | compares the rebuilt speed with CAN speed where the vehicle reports it |
| `tools/synthetic.py`, `tests/` | synthetic data and tests, so the code can be checked without any real data |
| `docs/METHODS.md`, `docs/LIMITATIONS.md` | rules, thresholds and their basis; limitations |

---

## Pipeline overview

```text
clean GPS + IMU parquets (per participant)
  01 prepare inputs → 02 IMU rotation → 03 merge to 12.5 Hz
  04r rebuilt speed ─────────────────────────────────────────────┐
  05 map matching → 06 stop-sign association                      │
  07 windows −30 m…+20 m around each sign → 08–14 quality filters │
  15 add speed to windows ◄──────────────────────────────────────┤
  15b sign-road / direction filter                                │
  16 free-flow baseline → 17a stop time & minimum speed           │
  17r free-flow windows, excluded signs ◄─────────────────────────┤
  19 FINAL CLASSES ◄──────────────────────────────────────────────┘
```

Final output: `FINAL_CLASS_DIR/ALL_final_classes.csv`, one row per encounter
(columns in [pipeline/README.md](pipeline/README.md)). No positions are
written to it.

---

## Quick start

```bash
git clone https://github.com/Healthy-City-Lab/Stop-sign-analysis.git
cd Stop-sign-analysis
conda env create -f environment.yml && conda activate stop-sign-env
#   or: pip install -r requirements.txt

export STOP_SIGN_BASE_DIR=/path/to/your/project
export STOP_SIGN_OSM_BASE=/path/to/your/osm/assets
python check_setup.py
```

Run the steps in order (each accepts `--pid` and skips finished participants):

```bash
python pipeline/01_prepare_pipeline_inputs.py
python pipeline/02_imu_rotation.py
python pipeline/03_merge_and_downsample.py
python pipeline/04r_rebuild_speed.py
python pipeline/05_map_matching.py
python pipeline/06_associate_stop_signs.py
python pipeline/07_extract_stop_windows.py
python pipeline/08_filter_stop_windows.py
python pipeline/09_bearing_filter.py
python pipeline/10_traffic_signal_filter.py
python pipeline/11_directional_quality_filter.py
python pipeline/12_speed_limit_filter.py
python pipeline/13_minor_stop_filter.py
python pipeline/14_road_bleed_filter.py
python pipeline/15_merge_kf_speed.py
python pipeline/15b_sign_road_approach_filter.py
python pipeline/16_build_freeflow_baseline.py
python pipeline/17a_classify_cohort_a.py
python pipeline/17r_classify_freeflow_50m_median.py
python pipeline/19_classify_final.py
```

Or for one participant end to end: `bash test_one.sh C001`.

Check the rebuilt speed against CAN speed on vehicles that report it:

```bash
python tools/validate_speed_vs_can.py --pid C001
```

### Try it without real data

```bash
python tools/synthetic.py --out demo_data            # SYNTHETIC trip: full stop + rolling stop
STOP_SIGN_MERGED_DIR=demo_data STOP_SIGN_REBUILT_SPEED_DIR=demo_data/rebuilt \
    python pipeline/04r_rebuild_speed.py --pid C001
python tools/validate_speed_vs_can.py --pid C001     # same environment variables
python -m pytest -q tests
```

---

## Classes (step 19)

| Class | Rule (window −30 m to +20 m around the mapped sign) |
| --- | --- |
| `full_stop` | stationary ≥ 3 s |
| `brief_stop` | stationary < 3 s, or minimum combined speed = 0 |
| `rolling_stop` | 0 < minimum combined speed ≤ 8.047 km/h (5 mph) |
| `moderate_deceleration` | minimum > 8.047 km/h and the ordered speed drop before the sign is larger than the median of the same drop in the driver's own matched free-flow windows |
| `no_stop` | minimum > 8.047 km/h and the drop is not larger than that median |
| `unresolved` / `unclassified` | no free-flow reference / no usable speed |

Combined speed = min(GPS, rebuilt speed). Thresholds, their basis and all
parameters: [docs/METHODS.md](docs/METHODS.md).

---

## Configuration

All paths are set with environment variables; no source file needs editing.

| Variable | What it sets | Default |
| --- | --- | --- |
| `STOP_SIGN_BASE_DIR` | project root; other paths derive from it | `.` |
| `STOP_SIGN_SOURCE_DIR` | clean per-participant parquets read by step 01 | `$BASE/participant_data_new` |
| `STOP_SIGN_MERGED_DIR` | step 03 output (12.5 Hz merged CSVs) | `$BASE/.../merged_csv_downsampled_12p5hz_streaming` |
| `STOP_SIGN_REBUILT_SPEED_DIR` | step 04r output | `$MERGED_DIR/with_rebuilt_speed` |
| `STOP_SIGN_SPEED_SOURCE` | speed used by steps 15, 17r, 19: `rebuilt` or legacy `kf` | `rebuilt` |
| `STOP_SIGN_FINAL_CLASS_DIR` | step 19 output | `$BASE/.../stop_classification_final` |
| `STOP_SIGN_EXCLUDED_SIGNS` | file of OSM node IDs to exclude | `config/excluded_sign_ids.txt` (empty) |
| `STOP_SIGN_OSM_BASE` | OSM assets folder | `$BASE/osm` |
| `STOP_SIGN_STOP_SIGNS_PKL` | stop-sign nodes PKL | `$OSM_BASE/stop_signs/stop_signs_relinked_v3.pkl` |
| `STOP_SIGN_ALBERTA_ROADS`, `STOP_SIGN_ONTARIO_ROADS`, `STOP_SIGN_SASK_ROADS` | road-network PKLs | `$OSM_BASE/road_networks/...` |

See `config/settings.py` for every variable.

---

## Input data format

Step 01 reads `<PID>_gps.parquet` and `<PID>_imu.parquet` per participant
from `STOP_SIGN_SOURCE_DIR`. Columns:

- **GPS:** `utc_ms`, `gps_lat`, `gps_lng`, `gps_speed_kmh`, `gps_angle_deg`,
  `gps_satellites`, `trip_id`, `segment`, plus optional CAN columns.
- **IMU:** `utc_ms`, `accel_x_ms2`, `accel_y_ms2`, `accel_z_ms2`, the three
  `gyro_*_dps` columns, `trip_id`, `segment`.

The full rename tables are in `pipeline/01_prepare_pipeline_inputs.py`.
Participant codes start with a cohort letter followed by digits (e.g. `C001`,
`T001`). Extracting these parquets from raw device exports and building the
OSM `.pkl` assets are not included.

---

## Limitations

The main limitations are summarised here. The full list is in
[docs/LIMITATIONS.md](docs/LIMITATIONS.md).

- **The stop line is not mapped.** Windows are placed around the OSM stop-sign
  node. Misplaced, missing or mis-tagged signs shift or create encounters.
- **GPS and map matching errors** (~1 Hz, several metres) affect window
  position and which road the vehicle is on. The filters remove the cases
  they can detect, not all of them.
- **Rebuilt speed** depends on GPS between fixes. Long dropouts are left
  missing, and the filter settings are operational. Validate against CAN on
  your own vehicles.
- **Thresholds.** 5 mph follows the literature. The 3 s full stop, the 1 km/h
  stationary floor and the driver-relative split between moderate
  deceleration and no stop are operational choices.
- **`no_stop` should be checked on video.** It can be a map or matching error
  rather than a failure to stop.
- **Vehicle ahead and intersection context are not considered.** Queued
  approaches, all-way vs two-way stops, turns, weather and darkness are not
  part of the classes.
- **Device, region and naming assumptions** (accelerometer scale in step 02,
  Canadian province settings, `C*`/`T*` prefixes) need adapting for other
  data.

---

## Data privacy

- This repository contains **code only**: no driving data, no participant
  information, no results.
- All intermediate and output files contain participant data (GPS positions,
  time stamps of driving, behaviour). Keep them on secure storage and **never
  commit them**. The `.gitignore` blocks common data formats (`*.csv`,
  `*.parquet`, `*.pkl`, …) and the pipeline output folders.
- Steps 04r and 19 write no positions. Their time stamps and encounter
  records are still personal data.

---

## Legacy figures app

`app.py` draws three figures (class distribution, minimum approach speed,
stop duration) from the step 17a/17b outputs with the older class labels.
See `python app.py --help`. It is kept for reproducing earlier figures and
does not read the step 19 classes.

---

## Repository structure

```text
Stop-sign-analysis/
├── config/settings.py            ← all paths and constants (environment variables)
├── config/excluded_sign_ids.txt  ← OSM nodes to exclude (empty by default)
├── core/speed_rebuild.py         ← rebuilt speed (step 04r)
├── core/freeflow.py              ← final classification rules (step 19)
├── core/data_loader.py           ← loaders for the legacy app
├── pipeline/                     ← steps 01–19 (see pipeline/README.md)
├── tools/validate_speed_vs_can.py
├── tools/synthetic.py            ← synthetic test data
├── tests/test_core.py
├── docs/METHODS.md, docs/LIMITATIONS.md
├── app.py, dashboard.py, plots/, analysis/   ← legacy figures and run dashboard
├── check_setup.py, test_one.sh
├── requirements.txt, environment.yml
└── LICENSE
```

---

## Citation

If you use this code in your research, please cite this repository.

## License

MIT License — see [LICENSE](LICENSE).
