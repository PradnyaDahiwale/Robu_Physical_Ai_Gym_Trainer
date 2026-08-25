# ADR-0015 — Drop the squat workout; upper body (arms) only

- **Status:** Accepted (2026-08-23) — retroactively documented; the code has
  implemented this decision for some time and cites it throughout
  (`vision/keypoints.py`, `vision/pose_backend.py`, `vision/metrics.py`,
  `vision/coach_app.py`, `vision/muscle_gui/anatomy.py`, `tests/synth.py`).
- **Context tag:** Scope cut, follow-on to ADR-0014
- **Related:** ADR-0009 (side-view requirement), ADR-0013 (metric filtering),
  ADR-0014 (camera placement / azimuth)

## Context

The project originally tracked both a squat workout and an arms (curl) workout,
sharing one pose pipeline. The squat path was never more than half-maintained: it
had its own metrics (`squat_depth_ratio`, `knee_angle_deg`, `knee_valgus_norm`,
`spine_angle_deg`), its own rep counter and cue engine, and its own muscle groups
in the body-chart GUI (quadriceps, adductors, hamstrings, glutes, calves).

Meanwhile, every accuracy investment the project made — azimuth estimation
(ADR-0014), foreshortening recovery, torso-frame flexion decomposition, the
readiness/presence gate — was designed and validated against the arms workout.
The squat path did not benefit from any of it, kept contributing geometry that
had not been through the same scrutiny, and doubled the surface area (metrics,
keypoints, muscle definitions, tests) for half the accuracy.

## Decision

**Track and coach the arms (curl) workout only.** Concretely:

- `vision/pose_backend.py`'s `_MP_MAP` maps 15 of MediaPipe's 33 landmarks — nose,
  shoulders, elbows, wrists, the hand triplets, and hips (kept as a torso anchor,
  not a leg joint). Knees, ankles, heels and foot indices are never mapped, by any
  backend.
- `vision/keypoints.py`'s `KP` schema and `CORE_KEYPOINTS`/`REQUIRED_FOR_ARM` stop
  at hips; there is no knee/ankle/foot entry to populate even if a backend
  supplied one.
- `vision/metrics.py` only computes arm metrics (`ArmMetrics`); the squat metrics
  (depth ratio, knee angle, knee valgus, ankle angle) and their landmarks were
  removed outright — there is no `SquatMetrics`.
- `vision/coach_app.py --workout` accepts only `"arms"`. The squat rep counter and
  cue engine were removed, not just disabled.
- `vision/muscle_gui/anatomy.py`'s `MUSCLE_SETS` defines only the arm muscle group
  (`_ARM_MUSCLES` — biceps, forearm flexors, anterior deltoid, upper trapezius,
  abdominals); there is no leg `MuscleDef`.
- `tests/synth.py` generates only upper-body synthetic poses.

## Consequences

- **One accuracy effort, one workout.** Azimuth estimation, foreshortening
  recovery and the readiness gate apply to the only workout that exists; there is
  no second, unvalidated code path silently producing worse coaching.
- **Half the state to keep consistent.** Keypoints, metrics, muscle definitions
  and tests all shrink to the arms-only case, which is what most of this
  project's actual engineering time has gone into.
- **No lower-body coaching today.** Reintroducing a leg-based workout (squat,
  lunge, etc.) would mean redoing the ADR-0014-style accuracy work — azimuth
  handling, foreshortening, readiness — for a different joint set, not just
  re-adding the old squat metrics.
- **Leftover artifacts from the cut are cleaned up alongside this ADR**: dead
  lower-body region polygons and a full-leg silhouette in
  `vision/muscle_gui/body_chart.py`, and a capture-rig script
  (`tools/capture_rig/collect_raw_data.py`) that had never been updated when the
  squat path was removed and imported modules that no longer exist.

## Verification

`tests/synth.py`, `vision/keypoints.py`, and `vision/pose_backend.py` have no
knee/ankle/foot concept to test in the first place — their test suites
(`tests/test_placement.py`, `tests/test_accuracy.py`, `tests/test_muscle_gui.py`,
etc.) exercise the arms-only schema exclusively.
