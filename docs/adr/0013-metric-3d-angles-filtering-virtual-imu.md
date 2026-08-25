# ADR-0013 — Angle accuracy: filtering and a gravity reference adopted; metric 3D tried and reverted

- **Status:** Accepted (2026-08-22)
- **Context tag:** Post-demo accuracy work
- **Related:** ADR-0009 (mono USB webcam, side view — **still binding**), ADR-0007
  (pose model), ADR-0004 (latency budget), ADR-0010 (posture-error approach)

## Context

Angle detection was bad enough to undermine the coaching, in three separate ways
that were being mistaken for one problem.

1. **Angles are 2D projections.** `angle_at()` measures the angle of the limb's
   *shadow* on the image plane. When a joint's plane of motion doesn't face the
   camera, the projection foreshortens and the angle collapses. From a
   **front-facing** camera a sagittal-plane curl is nearly degenerate: the measured
   elbow angle flips between ~2° and ~178°, reporting a 176° range for a 135°
   movement. That matches the junk in this project's own history log —
   "elbow angles of 0.9 deg and ROM of 173.7 deg."
2. **No temporal filtering existed.** Raw per-frame landmarks fed the gauges, the
   rep counter's thresholds and the hold detector directly. BlazePose jitters a
   couple of pixels frame to frame — several degrees at the elbow. Worse, ROM is
   `max - min` over a rep, and the extremes of a noisy signal are biased outward by
   roughly 2σ, so ~6° of every reported ROM was noise.
3. **"Vertical" meant image-up.** `angle_from_vertical()` assumed the image y-axis
   was gravity, so tilting the camera added its tilt to every trunk-lean reading. At
   20° of tilt a correct 25° squat lean reads as 45° — exactly
   `CueConfig.spine_warn_deg`, so the app coaches a fault that does not exist.

## Decision

**Adopted:**

1. **Two-state Kalman filter per angle channel** (`runtime/fusion/angle_filter.py`),
   state = [angle, angular velocity], sitting between the metrics and *all*
   consumers. Two states rather than one because a plain EMA buys smoothness only
   by adding lag: at matched smoothing this tracks a real curl to ~1.8° where an
   EMA trails by 11–24°. Missing measurements coast for up to 300 ms marked stale
   rather than blanking, since a dropout resetting rep state was itself a defect.
   Disable with `--no-smoothing`.
2. **A gravity reference calibrated from the athlete** (`vision/camera_pose.py`).
   When someone stands upright their torso axis *is* vertical. Accepted only after
   ~1 s of closely-agreeing samples so a frame captured mid-movement can't bake in
   a lean; `c` recalibrates. This is what makes a low or floor-standing camera
   usable, and it is **independent of 2D vs 3D**.
3. **A virtual MPU6050** (`runtime/sensor_manager/virtual_imu.py`) deriving accel
   and gyro from the forearm orientation the camera measures, at 100 Hz, through
   the real 20-byte `GlovePacket` codec. `--gloves virtual`.

**Tried and reverted: computing joint angles from metric 3D landmarks.**

MediaPipe returns `pose_world_landmarks` (33 landmarks in metres, hip-centred) in
the same result object, so this was free and strictly better geometry. Measured on
synthetic poses with a true 70° elbow, as the plane of motion swings off-axis:

| off-axis | 0° | 30° | 45° | 60° | 75° | 85° |
|---|---|---|---|---|---|---|
| 2D error | 0.0° | 2.8° | 7.2° | 16.0° | 34.6° | 56.5° |
| 3D error | 0.0° | 0.0° | 0.0° | 0.0° | 0.0° | 0.0° |

It was reverted anyway, and the reason is the important part of this ADR.

## Why 3D was reverted

**Every threshold in `runtime/decision_engine` is calibrated against the projected
values.** Changing the measurement basis moved the numbers out from under the rules,
which then reclassified correct reps as faults. The clearest case, measured:

`ArmFormConfig.swing_threshold_deg = 25°` turns the limb red and flags "swinging"
via `shoulder_flexion_deg`, the angle between the torso axis and the upper arm.

| upper-arm forward drift | 2D | 3D | 3D verdict |
|---|---|---|---|
| 0° (still) | 16.9° | 16.9° | green |
| 10° | **16.9°** | 19.5° | green |
| 20° (normal curl) | **16.9°** | 25.9° | **RED** |
| 25° | **16.9°** | 29.9° | **RED** |

Two compounding faults:

- **`shoulder_flexion_deg` reads ~17° on a perfectly resting arm.** It is the raw
  angle between shoulder→hip and shoulder→elbow, which conflates torso taper
  (shoulders are wider than hips, ~10°), abduction (arm held away from the body,
  ~7°), and actual forward swing — and only the last is what "swinging" means. That
  leaves just 8° of headroom before a 25° threshold trips.
- **The 25° threshold was only ever "safe" because the 2D metric was blind.** Note
  the 2D column: 16.9° regardless of drift. From a front view the projection cannot
  see forward swing *at all*, so the rule could never fire. Making the measurement
  correct made the rule fire constantly.

The same hazard applies to `ArmRepConfig.curl_enter=70` / `extend_exit=150`,
`full_rom_deg=120`, `HoldConfig.curl_enter_deg=70`, and the reference angles in
`vision/muscle_gui/activation.py`.

## Consequences

- **ADR-0009's side (sagittal) placement remains a correctness requirement**, not a
  preference. A front-facing camera still produces near-meaningless elbow angles,
  and the "swinging" rule still cannot detect the fault it names. This is a known
  limitation, restored knowingly.
- `Keypoint` carries **no depth fields**. `tests/test_accuracy.py` asserts this, so
  depth cannot creep back in without the thresholds being revisited.
- The filter and gravity reference are unaffected by the reversal — neither changes
  what an angle means; they only reduce noise and fix the vertical reference.
- **No measurable latency cost.** The filter is 2x2 scalar arithmetic over ~8
  channels; ADR-0004's 80 ms pose budget is unaffected.

## What adopting 3D would require

Not "flip the flag back". In order:

1. **Replace `shoulder_flexion_deg` with true sagittal flexion.** Build a torso
   frame (up = hip→shoulder, right = shoulder→shoulder, forward = up × right),
   project the upper-arm direction into it, and take only the forward/back
   component — discarding abduction and torso taper. A resting arm then reads ~0°
   for any body shape, and 25° means 25° of genuine heaving.
2. **Re-derive the elbow thresholds** against the corrected angle, on recorded
   sessions rather than by inspection.
3. **Re-check the activation reference angles** in `activation.py`.
4. Only then re-enable 3D, keeping `angle_space` reporting so a silent fallback to
   2D is visible.

Steps 1–3 are the actual work; the 3D switch itself is a few lines.

## Rationale for the virtual IMU's limits

A sensor derived from vision angles carries **no information those angles don't
already have**, and three consequences follow that the implementation respects:

- **It never feeds the angle filter.** Handing back a rate obtained by
  differentiating the same angle just supplied as the measurement is one
  measurement arriving twice; the filter would shrink its covariance as though two
  sensors agreed. The rate channel exists, but only an independent gyro may drive
  it. Data flows one way: pose → filter → metrics → virtual IMU.
- **It never claims independent confirmation.** `Fuser.source` reports "virtual"
  and `is_independent` is False. The UI shows `SIM`; history records `imu_source`
  so `tools/history_report.py` cannot count echoes as corroboration.
- **Pressure stays absent, not zero.** There is no vision proxy for grip force, and
  0 is a legitimate reading (an open hand). `GloveState.has_pressure` distinguishes
  them, because `activation.forearm_flexor_level()` prefers a measured grip over its
  own estimate and the muscle panel prints it under "MEASURED" — a fabricated zero
  would launder itself into the one part of the UI reserved for real sensor data.

What it buys: a hardware-free exercise of the entire glove path (codec, queue,
freshness, rolling buffers, rep cross-check) against traffic that tracks the real
limb, which `fake_sensor.py`'s fixed-cadence noise does not.

## Verification

`tests/test_accuracy.py` asserts the filter beats a matched EMA by >2x and de-biases
ROM; that coasting expires rather than drifting; that the gravity reference cancels
tilt and clears the false back-round cue; that keypoints carry no depth; and that
the virtual source can never report grip or independent confirmation.
`tests/test_layout.py` asserts the panel's card stack always fits the canvas.
