# Limitations

Read this before using the pipeline or interpreting its classes.

## Location of the stop

- **The stop line is not mapped.** The window (−30 m to +20 m) is placed
  around the mapped OpenStreetMap (OSM) stop-sign node. Where the node is set
  back from the stop line, sits on the wrong side of the intersection or on
  another arm, a correct stop can fall near the window edge or outside it. The
  minimum speed and the stop classes depend less on the exact point than
  measures tied to the sign position, but they are not immune.
- **OSM coverage and tagging vary by city.** Stop signs may be missing,
  duplicated, or tagged as stop where the sign is a yield sign. Missing signs
  mean missed encounters; wrong tags create false encounters (`no_stop` is
  the class most affected). Use `config/excluded_sign_ids.txt` for nodes you
  have checked, and check a sample on street-level imagery or video.
- **Direction of travel.** OSM direction tags for stop signs are often
  missing or ambiguous. Steps 09 and 15b use bearings and road names to keep
  only approaches on the sign's road. These filters can drop genuine
  encounters (e.g. after a turn just before the sign) and can keep some
  approaches on a cross road.

## GPS and map matching

- GPS is ~1 Hz with position errors of several metres, more in urban
  canyons, under trees and near large buildings. Map matching can snap to a
  parallel or crossing road; steps 13–15b remove the cases they can detect,
  not all of them.
- Distance along the path in the window comes from GPS positions, so the
  −30/+20 m window boundaries carry GPS error.

## Rebuilt speed

- The speed relies on GPS for its level and on the accelerometer only between
  fixes. Long GPS dropouts are left missing (> 5 s from a fix); encounters in
  those gaps cannot be classified.
- The accelerometer is assumed fixed in the vehicle within a trip. A device
  that moves during a trip degrades the forward acceleration fit.
- The GPS latency and forward-axis fit are estimated per trip. Short trips
  with few fixes get less reliable estimates.
- Filter noise settings are operational. Validate against CAN speed on
  vehicles that report it (`tools/validate_speed_vs_can.py`); vehicles without
  CAN can only be checked against GPS.
- Stationary detection uses a 1 km/h noise floor on min(GPS, rebuilt speed).
  A very slow creep below that floor counts as stationary.

## Classification

- **Thresholds.** The 5 mph rolling-stop ceiling follows the literature; the
  3 s full-stop duration and the driver-relative rule for the higher-speed
  branch are operational choices (see `docs/METHODS.md`). Class
  proportions change if these values change.
- **Driver-relative branch.** *Moderate deceleration* vs *no stop* compares
  each encounter with the same driver's free-flow driving. Drivers with
  little free-flow driving fall back to broader reference tiers or end as
  *unresolved*. The two classes therefore mean "slowed more / not more than
  this driver usually varies in free flow", not an absolute speed reduction.
- **The free-flow reference is mixed-source.** Free-flow rows are selected on
  the continuous file's (GPS) speed and the windows then use the rebuilt
  speed, as in the original analysis. `class_final_gpsref` (GPS throughout) is
  provided as a sensitivity check.
- **`no_stop` needs checking.** A *no stop* can be a genuine failure to stop
  or a map / matching error (a sign that does not apply, a wrong road). Check
  `no_stop` encounters on video before interpreting them; do not merge them
  silently into another class.
- **Vehicle ahead is not considered.** A driver queued behind another vehicle
  stops (or creeps) because of that vehicle, not only because of the sign.
  The pipeline cannot tell first-in-line approaches from queued ones;
  this needs forward video and a vehicle detector, which are not included.
- **Context is not part of the classes.** All-way vs two-way stops, turning
  vs straight, sight distance, pedestrians, weather, darkness and traffic
  are not used by the classifier. Analyse them separately if they matter for
  your question.
- **Classes are per encounter, not per driver.** Drivers contribute very
  different numbers of encounters, often at a few repeated signs. Account for
  driver and sign clustering in any analysis.
- **Validation.** The class rules were checked against video in the original
  study, but agreement depends on the data. Validate on a video sample from
  your own data before use.

## Data, devices and scope

- **Inputs.** Step 01 starts from clean per-participant GPS and IMU parquet
  files. Extracting these from the raw device exports, and building the OSM
  road and stop-sign files, are not included.
- **Device-specific settings.** Step 02 multiplies the accelerometer by 4:
  the original study's input files were scaled for a ±2 g range while the
  device records ±8 g. Check the scale for your device. (Step 04r fits its
  own scale per trip and does not depend on this.)
- **Regional settings.** Province bounding boxes and road-network files in
  step 05 are set for Canadian provinces; participant-code prefixes (`C*`,
  `T*`) select the cohort and default province. Adapt `config/settings.py`
  and step 05/08 for other regions or naming schemes.
- **Legacy outputs.** Steps 04 (legacy speed), 17b and 18 and the plotting app
  (`app.py`) use the older class labels and speed. They are kept for
  reproducibility only.
- **Resources.** Intermediate files are large CSVs. Run one participant per
  process on machines with limited memory.

## Privacy

Every intermediate and output file is participant data: GPS positions, time
stamps (which reveal dates and times of driving) and per-encounter behaviour.
Keep them on secure storage; never commit them. The `.gitignore` blocks
common data formats, but it does not replace checking what you commit.
