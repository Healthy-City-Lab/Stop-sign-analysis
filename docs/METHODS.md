# Methods: rebuilt speed and stop classification

This page documents what steps 04r and 19 compute and where each threshold
comes from. *Literature* = a published definition is reused; *operational* =
a choice made for this pipeline. Operational values were fixed before any
outcome analysis. Check them on your own data before relying on them.

## 1. Rebuilt speed (step 04r, `core/speed_rebuild.py`)

### Why the legacy speed (step 04) is replaced

| Problem in the merged 12.5 Hz files | Effect on the legacy Kalman speed |
| --- | --- |
| Trips are stored as ~10-s recording segments whose ends overlap | duplicated, interleaved rows |
| The filter restarted at every segment | two speed tracks in each overlap; jumps every ~10 s |
| Each row carries the nearest 1 Hz GPS fix | one fix used as ~12 measurements, some early |
| Prediction used a raw accelerometer axis | mounting tilt and gravity not removed |

Speed derivatives (deceleration, jerk) computed from the legacy speed are
dominated by these artefacts. Keep step 04 only to reproduce old outputs.

### Method (per trip)

1. **De-overlap.** Rows more than 15 s from their own segment's median time
   are clock glitches and removed. Segments are ordered by start time; rows
   already covered by an earlier segment are dropped; duplicate time stamps
   are dropped.
2. **GPS fixes.** A run of rows with identical (lat, lon, speed, heading) is
   one fix. Its time is the midpoint of those rows. Each fix is used once.
3. **Forward acceleration.** "Up" is the trip's median accelerometer vector.
   The two horizontal axes are combined by least squares so that their mean
   between two fixes matches the GPS speed change. This also gives the units
   and the GPS velocity latency (searched on a 0–2 s grid; best correlation).
4. **Kalman filter + RTS smoother** (Kalman, 1960; Rauch, Tung & Striebel,
   1965). State = [speed, acceleration bias]; the bias absorbs road grade and
   residual tilt. GPS speed variance 0.3² (m/s)² with ≥ 6 satellites, else
   1.0². The filter restarts at gaps > 2 s; samples more than 5 s from any
   GPS fix stay missing (no long dead reckoning); speed is clamped at ≥ 0.
5. **Trailing stationary trim.** Rows later than 5 s after the last moving
   sample (≥ 5 km/h) are removed.

| Parameter | Value | Basis |
| --- | --- | --- |
| Acceleration noise / bias random walk | 0.35 m/s²; 0.003 m/s²/√s | operational |
| GPS speed noise | 0.3 m/s (≥ 6 satellites), 1.0 m/s otherwise | operational |
| Max time from a GPS fix | 5 s | operational (prevents speed drift through GPS dropouts) |
| Restart gap | 2 s | operational |
| Plausibility check | output not written if any speed > 250 km/h | operational |

**Validation.** In the original study the rebuilt speed was checked against
vehicle CAN speed on the vehicles that report it, and against GPS on all
vehicles. CAN was used only as a reference, never as an outcome. Run
`tools/validate_speed_vs_can.py` on your own vehicles. It reports bias, MAE,
RMSE, the best time lag, jumps per moving hour, and acceleration agreement.
Check maximum speed and agreement with GPS on every participant, not only on
vehicles with CAN.

## 2. Stop classification (steps 17a, 17r and 19, `core/freeflow.py`)

**Window.** −30 m to +20 m along the path, relative to the point of closest
approach to the mapped stop-sign position (step 07). The stop line itself is
not mapped.

**Combined speed.** min(GPS speed, rebuilt speed) on each row (step 17a).
Taking the minimum guards against either source failing to reach zero.

| Class | Rule | Basis |
| --- | --- | --- |
| Full stop | stationary (`zero_run_s`) ≥ 3 s | operational. The literature defines a full stop as speed reduced to about zero with no duration rule (Basulto-Elias et al., 2023), which equals full + brief here |
| Brief stop | stationary < 3 s, or minimum combined speed = 0 | operational |
| Rolling stop | 0 < minimum combined speed ≤ 8.047 km/h | literature: rolling stop < 5 mph (Basulto-Elias et al., 2023) |
| Moderate deceleration | minimum > 8.047 km/h **and** D3 > the driver's own free-flow median | operational, driver-relative |
| No stop | minimum > 8.047 km/h and D3 ≤ the free-flow median | operational, driver-relative |
| Unresolved | no free-flow reference (< 5 matched windows in every tier) | – |
| Unclassified | no usable speed in the window | – |

**Ordered drop D3.** The largest v(t1) − v(t2) with t1 < t2 and t1 at or
before the mapped sign (window samples up to the sign). It measures slowing
toward the sign, not speed changes after it.

**Free-flow reference.** These are rows of the same driver's continuous
driving. Each row must be ≥ 1 km/h, more than 30 m from any stop sign, and not
inside an encounter or a flagged intersection zone. It must also lie inside
the 1.5 × IQR fences of the driver's speeds at that posted limit. Windows
start every 8 s within unbroken runs. A run breaks at gaps over max(0.5 s,
3.5 × the median sample interval). Each encounter is matched to windows with
the **same number of samples n, the same split index k and a similar
duration** (±25 %, at least ±2 s). Its reference is the median D3 of those
windows. The first tier with ≥ 5 windows is used:

1. same posted speed limit;
2. any limit;
3. all of the driver's eligible windows.

Free-flow rows are selected on the continuous file's speed (GPS); the
windows then use the rebuilt speed (`class_final`). `class_final_gpsref`
uses GPS speed throughout. Compare the two as a sensitivity check.

**Excluded signs.** Nodes listed in `config/excluded_sign_ids.txt` are
flagged `exclude_yield_sign` (for example OSM stop tags that are yield signs
on the ground). The list is empty by default.

## References

- Basulto-Elias, G., Hallmark, S., Barnwal, A., Sharma, A., Rizzo, M., &
  Merickel, J. (2023). Strategy and safety at stop intersections in older
  adults with mild cognitive impairment and visual decline. *Transportation
  Research Interdisciplinary Perspectives, 22*.
- Kalman, R. E. (1960). A new approach to linear filtering and prediction
  problems. *Journal of Basic Engineering, 82*(1), 35–45.
- Rauch, H. E., Tung, F., & Striebel, C. T. (1965). Maximum likelihood
  estimates of linear dynamic systems. *AIAA Journal, 3*(8), 1445–1450.
- Tukey, J. W. (1977). *Exploratory data analysis*. Addison-Wesley (IQR fences).
