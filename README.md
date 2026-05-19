# Stop Sign Behaviour Analysis

A pipeline for classifying stop sign compliance behaviour from naturalistic
driving data, with automated figure generation.

Built for a multi-site naturalistic driving study with two cohorts
(C* and T* participant prefixes).

---

## What this repository does

Raw GPS/IMU dashcam data → classified stop sign encounters → three figures:

| Figure | Description |
|--------|-------------|
| Classification distribution | 100% stacked bar per participant + summary by site |
| Minimum approach speed | Violin plot of approach speed by classification class |
| Stop duration | Violin plot of zero-speed duration for stopping encounters |

---

## Choose your path

### Path A — I have pre-classified encounter CSVs

If you already have encounter-level CSVs with `enc_class`,
`min_combined_speed_kmh`, and `zero_run_s` columns, skip the pipeline
entirely.

```bash
git clone https://github.com/your-org/stop-sign-behaviour.git
cd stop-sign-behaviour
pip install -r requirements.txt

export STOP_SIGN_COHORT_A_DIR=/path/to/your/cohort_a_encounter_csvs
export STOP_SIGN_COHORT_B_DIR=/path/to/your/cohort_b_window_csvs

python check_setup.py   # verify everything is found
python app.py           # generate the three plots
```

Plots are saved to `$STOP_SIGN_BASE_DIR/outputs/stop_sign_plots/`
(or set `STOP_SIGN_OUTPUT_DIR` to choose your own folder).

---

### Path B — I have raw GPS/IMU parquet data

If you have raw telemetry and need to run the full pipeline:

```bash
git clone https://github.com/your-org/stop-sign-behaviour.git
cd stop-sign-behaviour
pip install -r requirements.txt

export STOP_SIGN_BASE_DIR=/path/to/your/project
export STOP_SIGN_OSM_BASE=/path/to/your/osm/assets

python check_setup.py   # verify paths and packages
```

Then run the pipeline steps in order:

```bash
python pipeline/02_imu_rotation.py
python pipeline/03_merge_and_downsample.py
python pipeline/04_kalman_filter_speed.py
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
python pipeline/16_build_freeflow_baseline.py
python pipeline/17a_classify_cohort_a.py
python pipeline/17b_classify_cohort_b.py

python app.py
```

Each step skips participants whose output already exists, so you can stop
and restart at any point.

**Want to test the full pipeline on one participant first?**
Use the included test script — it runs every step end-to-end for a single
participant and generates the plots at the end:

```bash
# Make sure your env vars are set first (see Configuration below)
bash test_one.sh C101          # run full pipeline for C101
bash test_one.sh C101 --show   # same, and open plots on screen
```

What a passing run looks like:

```
── Step 02 ──  IMU rotation          C101: SKIP (already exists)
── Step 03 ──  merge + downsample    C101: processed
── Step 04 ──  Kalman filter speed   C101: processed
── Step 05 ──  map matching          C101: SKIP (already exists)
...
── Step 17a ── classify cohort A     16 encounters classified
── Generating plots                  4 plots saved to outputs/test_C101/
```

Once that passes, run the full pipeline on everyone by running each
script without `--pid`. Each script also accepts `--pid` individually:

```bash
python pipeline/02_imu_rotation.py --pid C101
```

> **Note:** Step 01 (raw device export preparation) is not included.
> Input parquets must follow the schema in [Data format](#data-format).

---

## Installation

**Conda (recommended):**

```bash
conda env create -f environment.yml
conda activate stop-sign-env
```

**pip:**

```bash
pip install -r requirements.txt
```

**Verify your setup:**

```bash
python check_setup.py
```

---

## Configuration

All paths are set via environment variables — no source files need editing.

| Variable | What it sets | Default |
|----------|-------------|---------|
| `STOP_SIGN_BASE_DIR` | Project root — all other paths derive from here | `.` |
| `STOP_SIGN_COHORT_A_DIR` | Cohort A encounter CSVs (C* participants) | `$BASE/.../stop_classification_v5c_final5` |
| `STOP_SIGN_COHORT_B_DIR` | Cohort B window CSVs (T* participants) | `$BASE/Data_approach_windows_v6_reclassified_imuspeed` |
| `STOP_SIGN_OUTPUT_DIR` | Output figures and CSVs | `$BASE/outputs/stop_sign_plots` |
| `STOP_SIGN_OSM_BASE` | OSM assets folder (pipeline only) | `$BASE/osm` |
| `STOP_SIGN_STOP_SIGNS_PKL` | Stop signs PKL (pipeline only) | `$OSM_BASE/stop_signs/stop_signs_relinked_v3.pkl` |
| `STOP_SIGN_ALBERTA_ROADS` | Alberta road network PKL (pipeline only) | `$OSM_BASE/road_networks/alberta_roads_with_nodes.pkl` |
| `STOP_SIGN_ONTARIO_ROADS` | Ontario road network PKL (pipeline only) | `$OSM_BASE/road_networks/ontario_roads_with_nodes.pkl` |

Add exports to `~/.bashrc` so they persist across sessions:

```bash
echo 'export STOP_SIGN_BASE_DIR=/path/to/your/project' >> ~/.bashrc
source ~/.bashrc
```

---

## App usage

```bash
python app.py                          # all participants
python app.py --pids C101 C108 T103   # specific participants
python app.py --out /path/to/figures  # custom output folder
python app.py --show                  # display plots interactively
python app.py --help                  # all options
```

---

## Data format

> **No data is included in this repository.**
> All driving data, GPS traces, and participant information are private.

### Cohort A encounter CSVs (`C*` prefix)

One CSV per participant, one row per encounter.
Location: `STOP_SIGN_COHORT_A_DIR/`
Filename pattern: `C*_encounter_classification_*.csv`

| Column | Type | Description |
|--------|------|-------------|
| `participant_id` | str | e.g. `C101` |
| `encounter_id` | int | sequential index |
| `enc_class` | str | classification label |
| `min_combined_speed_kmh` | float | minimum approach speed (km/h) |
| `zero_run_s` | float | stop duration (seconds) |
| `speed_drop_kmh` | float | speed reduction max − min |

### Cohort B window CSVs (`T*` prefix)

One CSV per participant, many rows per encounter (time-series).
Location: `STOP_SIGN_COHORT_B_DIR/`
Filename pattern: `T*.csv`

Required columns: `enc_class`, `speed_imu_kmh`, and one of
`enc_id_merged` / `window_encounter_id` / `ss_encounter_id`.

### Classification labels

| Label | Description |
|-------|-------------|
| `full_stop` | Zero speed for ≥ 3 seconds |
| `candidate_full_stop` | Zero speed for < 3 seconds |
| `rolling_stop` | Min speed > 0 and ≤ 8.047 km/h (5 mph) |
| `candidate_rolling_stop` | Notable deceleration but above rolling threshold |
| `no_stop` | No meaningful speed reduction |

---

## Output files

| File | Description |
|------|-------------|
| `01a_classification_per_participant.png` | 100% stacked bar per participant |
| `01b_classification_by_site.png` | Grouped bar by site |
| `02_min_approach_speed.png` | Violin plot of min approach speed by class |
| `03_stop_duration.png` | Violin plot of stop duration (cohort A only) |
| `encounter_summary.csv` | One row per encounter |
| `participant_summary.csv` | Per-participant counts and statistics |

---

## Python API

```python
from app import run_analysis

enc_df, part_df, saved_paths = run_analysis(
    pids=["C101", "C108"],
    output_dir="my_outputs/",
)

print(enc_df["enc_class"].value_counts())
print(part_df[["pid", "n_encounters", "pct_full_stop", "pct_no_stop"]])
```

---

## Requirements

| Package | Version | Purpose |
|---------|---------|---------|
| Python | ≥ 3.10 | |
| pandas | ≥ 2.0 | Data loading |
| numpy | ≥ 1.24 | Numerics |
| scipy | ≥ 1.10 | Statistics |
| matplotlib | ≥ 3.7 | Figures |
| pyarrow | ≥ 12.0 | Parquet (pipeline) |
| tqdm | ≥ 4.65 | Progress bars (pipeline) |
| leuvenmapmatching | ≥ 1.1.0 | Map matching (step 05) |
| rtree | ≥ 1.0 | Spatial indexing (step 05) |

---

## Repository structure

```
stop-sign-behaviour/
├── app.py                  ← entry point
├── check_setup.py          ← verify environment and paths
├── config/settings.py      ← all paths and constants
├── core/data_loader.py     ← loads encounter CSVs
├── analysis/stop_analysis.py
├── plots/visualizations.py ← 3 plot generators
├── pipeline/               ← 17-step processing pipeline
│   ├── README.md
│   ├── 02_imu_rotation.py
│   ├── 03_merge_and_downsample.py
│   ├── 04_kalman_filter_speed.py
│   ├── 05_map_matching.py
│   ├── 06_associate_stop_signs.py
│   ├── 07_extract_stop_windows.py  
│   ├── 08_filter_stop_windows.py
│   ├── 09_bearing_filter.py
│   ├── 10_traffic_signal_filter.py
│   ├── 11_directional_quality_filter.py
│   ├── 12_speed_limit_filter.py
│   ├── 13_minor_stop_filter.py
│   ├── 14_road_bleed_filter.py
│   ├── 15_merge_kf_speed.py
│   ├── 16_build_freeflow_baseline.py
│   ├── 17a_classify_cohort_a.py
│   ├── 17b_classify_cohort_b.py
│   └── 18_make_combined_summaries.py
├── requirements.txt
├── environment.yml
├── .gitignore
└── LICENSE
```

---

## Citation

If you use this code in your research, please cite:

> [Your citation here]

---

## License

MIT License — see [LICENSE](LICENSE) for details.
