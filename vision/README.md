# vision — Mono pose + spine pipeline (WS-3)

Runs on the compute host (RPi5 today — ADR-0012 amends ADR-0001's original UNO Q plan).
Captures a frame from either a **UVC source** (plain webcam or ESP32-P4 bridge, over USB,
ADR-0011) or a **CSI source** (RPi5 + OV5647 module, via picamera2, ADR-0012), estimates
pose, derives arm metrics, and emits timestamped metrics to the runtime. Select with
`--source uvc` (default) or `--source csi`.

## Camera configuration (see ADR-0011, ADR-0012, ADR-0013; supersedes/extends ADR-0009)

Two interchangeable capture backends:

- **UVC** (default): any UVC-compliant source — plain USB webcam or the ESP32-P4/OV5647
  bridge — via Linux `uvcvideo`/V4L2, pinned to MJPEG (ADR-0011; size is now a
  `--resolution` choice, default 1280x720). Zero code change to swap sources.
- **CSI** (`--source csi`): RPi5 + OV5647 camera module over the CSI-2 ribbon connector, via
  `picamera2`/libcamera (`vision/csi_capture.py`, ADR-0012) — this module is not a UVC device
  and can't use the V4L2 path above.

Still a **single mono camera**, and **2D pose only** — one inference per frame. Joint
angles are computed from the image projection, so a projected angle is faithful only when
the joint's plane of motion faces the camera.

Metric 3D landmarks (MediaPipe's `pose_world_landmarks`) were implemented and **reverted**:
they are strictly better geometry, but every threshold in `runtime/decision_engine` is
calibrated against the projected values, so changing the basis reclassified correct reps as
faults — a normal curl started flagging "swinging". ADR-0013 has the measurements and the
ordered list of what must be re-tuned first.

### Where to put the camera (ADR-0014)

**Azimuth is what matters; height is nearly free.** Measured error on a true 70° curl:

| camera azimuth | floor (5 cm) | knee (50 cm) | chest (1.4 m) |
|---|---|---|---|
| 0° (in front) | 70.0° | 70.0° | 70.0° |
| 60° | 12.6° | 9.6° | 1.7° |
| 90° (side-on) | **2.1°** | 0.8° | 0.2° |

So **a phone on the floor beside your foot is a good rig**; the same phone in front of your
feet is not, at any height. Read down a column, then across a row.

Azimuth is estimated automatically from the pose (`vision/view_angle.py`) and coached on
screen — a `VIEW` chip in the status strip plus a banner telling you how far to turn. It is
no longer possible to record a session from a hopeless angle without being told.

- **Declare the height** with `--camera-height below|mid|up`. This is *not* cosmetic:
  pitching a camera up does not rotate the image (a vertical torso still projects
  vertically), so pitch is invisible in the pose and the gravity calibration measures
  **roll** only. Declaring the height supplies the elevation used to undo vertical
  foreshortening — worth 28.5° → 4.3° of accuracy on a floor-level camera.
- **Calibrate once per session:** stand upright FACING the camera, arms hanging, hold ~1 s.
  That single pose captures gravity, the square-on shoulder width (for azimuth) and every
  limb length (for foreshortening recovery). `c` redoes it. It refuses a side-on or
  arms-raised pose rather than calibrating from a bad one.
- **Foreshortening recovery** (`vision/foreshorten.py`) reconstructs joint angles in 2.5D
  from calibrated limb lengths, so error is ≤9° from *any* azimuth. It blends out
  automatically when the view is already good.
- **Metrics from 2D keypoints:**
  - **Elbow / shoulder angles** — interior angles in the image plane.
  - **Spine rounding proxy** (shoulder–hip axis vs. *calibrated* vertical — a *proxy* for
    curvature, not true 3D curvature; frame it honestly in the demo).

## Session controls

| key | action |
|---|---|
| `r` | **restart set** — discard this set's reps and run its prep window again. The session total is untouched; only the set is rebased. |
| `space` (or `s`) | **stop / resume** — holds the set exactly where it was. Stopping during prep gives you the full window back on resume, since you are probably off your mark. |
| `e` | **finish** — ends the workout and shows the summary. Terminal: `resume` will not revive it. |
| `c` | recalibrate the setup pose |
| `f` | fullscreen · `q` quit |

The keys are listed on screen in the band under the video, because an unlabelled
keyboard interface is a hidden one.

**Finish shows a workout summary** over the video: duration, sets, total and per-side
reps, the good-form percentage, average and best ROM per side, and the form flags
ranked by frequency. It is drawn from the same `SessionState` the panel used all
session, so the summary cannot disagree with what was on screen. Pressing finish also
closes the history log immediately, so `session_end` lands on disk with the totals the
summary is showing.

Averages cover reps that were actually **logged** — after the readiness gate that
means reps the viewpoint could support, so a session may total fewer reps than you
performed. That is the intended trade (ADR-0014).

## Sets, and the readiness gate

Training is organised in sets: a **10-second "IN POSITION" countdown**, then a set of
reps, then the next set (`--reps-per-set`, `--prep-seconds`, `--total-sets`).

The prep window runs **mostly in the background**: `IN POSITION`, then a big 5-4-3-2-1
digit in the last 5 seconds, then `STARTING SET n`, and counting starts. It runs
regardless of the athlete's posture -- the window is a hard maximum wait, not a
wait-until-ready, so it always elapses after `--prep-seconds` whether or not everything
lined up. The countdown digit is suppressed while a real blocker (uncalibrated camera,
unusable view) is showing, since there's no point counting down to a set that can't
start yet.

`vision/readiness.py` produces one verdict per frame -- calibrated, view usable, at
least one arm measurable -- and everything obeys it. It deliberately does not gate on
presence or posture. While the geometry can't be trusted (uncalibrated camera, unusable
view, no arm tracked) no reps are counted and nothing is written to history; the screen
names the one thing to fix.

Two things stop that gate from becoming a permanent block:

- **A calibration that never completes gives up.** `SetupCalibration.stalled` trips
  after `stall_frames` frames of failing to calibrate, and once it has, readiness stops
  demanding "CALIBRATE FIRST" and falls through to the plain uncalibrated 2D path
  instead. A session that can never calibrate previously logged **zero reps for its
  entire length** -- worse than running on raw, uncorrected angles.
- **"Don't know" is not "unusable."** A view with unknown quality (uncalibrated, or the
  torso not yet tracked) does not block, only a view that was actually *measured* as
  poor does (`ViewEstimate.known`). Conflating the two is the same mistake
  `ArmMetrics.usable()` was written to avoid for `CONF_UNKNOWN` vs `CONF_UNUSABLE` --
  and readiness had it too, for view quality.

`vision/presence.py` still exists, but scoped to a narrower job: protecting the
one-time gravity calibration from a hallucinated skeleton. It validates that the
landmark set is geometrically consistent with a human body -- proportions, arrangement
along gravity, and frame-to-frame rigidity -- because MediaPipe emits confident
landmarks for an empty room or a coat on a door, and `Keypoint.ok` only asks whether
the model believes itself. Hysteresis means one noisy frame can't start a calibration
attempt and a brief occlusion can't abandon one already in progress. Whether there is
really anyone there measurable enough to train falls out of the arm-trackability check
in `readiness.py` instead: an empty or absent pose yields `CONF_UNUSABLE` on both
sides, which "ARM NOT TRACKED" catches.

This is a hard gate, not a warning, and deliberately so: every session logged before
it existed contained reps scored from geometry that cannot exist. A rep that is never
recorded is recoverable; a rep recorded from nonsense corrupts the history.

Every metric is **graded** — `ok` / `low` / `unusable` / `unknown` — from the viewpoint and
the tracking quality, and a side the viewpoint cannot support is withheld from the rep
counter entirely rather than logged. A chain under 75% of its mirror's confidence is treated
as occluded: that asymmetry is what a side-on view always produces, and accepting it is how
`shoulder_flexion_deg` came to be computed against an invented torso axis.

Angles are **temporally filtered** before anything consumes them: a two-state Kalman filter
per channel (`runtime/fusion/angle_filter.py`) roughly halves landmark jitter, de-biases
reported ROM, and coasts up to 300 ms through pose dropouts instead of blanking.
`--no-smoothing` turns it off for comparison. This changes noise, not meaning, so no
threshold re-tuning was needed.

## Pipeline

```
UVC webcam/bridge ──USB──> uvcvideo, /dev/video*  ─┐
OV5647 (RPi5)     ──CSI──> picamera2/libcamera     ─┴─> grab frame
        │
        ▼
  downscale to pose input (POSE_MAX_WIDTH, display keeps full res)
        │
        ▼
  MediaPipe BlazePose x1   [ADR-0007]  ──> 2D normalized landmarks
        │
        ▼
  metrics: interior angles in the image plane, vertical-referenced ones
           corrected by the gravity reference   [ADR-0013]
        │
        ▼
  2-state Kalman filter per angle channel       [ADR-0013]
        │
        ├──> runtime/decision_engine (reps, form rules, holds, cues)
        ├──> runtime/fusion  (timestamped, + real/virtual glove data)
        └──> vision/gui | vision/muscle_gui
```

One pose inference per frame — comfortably within the ≤80 ms pose budget (ADR-0004). The
filter is 2x2 scalar arithmetic over ~8 channels, so it doesn't change that budget.

## Glove sources

`--gloves` selects where IMU data comes from. All three are interface-compatible, so
`runtime/fusion` and the UI don't branch on it:

| Value | Source | Confirms reps? |
|---|---|---|
| `real` *(default)* | BLE ESP32-C3 gloves | Yes — an independent sensor |
| `virtual` | **Derived** from the forearm orientation the camera measures, 100 Hz, through the real `GlovePacket` codec | **No** — shown as `SIM` |
| `fake` | Unrelated synthetic noise on a fixed cadence | Nominally, but it's unrelated to you |
| `off` | No glove ingest | — |

`virtual` exists to exercise the whole glove path without hardware while tracking your actual
arm. It deliberately **cannot** corroborate a rep: its samples are computed from the same
angles that detected the rep, so `Fuser.is_independent` is False, the chip reads `SIM`, and
history records `imu_source`. It also reports **no** grip pressure rather than zero, because
zero is a real reading (an open hand) and the muscle panel treats grip as *measured* data.
See ADR-0013.

## Display modes

`vision/coach_app.py` composes one of three views. Selected with `--gui`; the window is
resizable in all of them, `f` toggles fullscreen, and `c` recalibrates the gravity reference.

| Mode | Flag | What it draws |
|---|---|---|
| Panel | `--gui panel` | 1280×720 video + data panel (`vision/gui.py`). |
| Muscle map *(default with a window)* | `--gui muscles` | Clean camera + front/back target-muscle chart shaded by **inferred** activation (`vision/muscle_gui/`). |

The video is **letterboxed, never stretched**, in both views: the skeleton is placed by
scaling normalized keypoints, so squashing a 16:9 frame into a 4:3 pane would draw limb
angles that disagree with the numbers reported beside them. The resulting band under the
video carries a status strip — `COASTING`, camera `TILT`, glove source, fps — so how much to
trust the readout is always on screen.

Panel cards declare a preferred and a minimum height and are allocated space against the
canvas (`gui.allocate_heights`), rather than carrying fixed pixel heights that had to sum to
less than 720 by hand. Both views share one card list, so their layouts cannot drift apart.

```bash
python -m vision.coach_app --workout arms  --gui muscles --gloves virtual
python -m vision.coach_app --workout arms  --no-smoothing   # raw angles, for comparison
```

**The muscle map infers activation from joint angles — it does not measure it.** Real
activation is EMG. The curves are biomechanically reasoned heuristics, and the view
distinguishes three data grades: *measured* (glove palm pressure — a real sensor),
*estimated* (physics proxies such as lumbar moment from trunk lean), and *inferred*
(the activation curves). Intramuscular pressure is not obtainable from this hardware and
is not claimed anywhere. See `vision/muscle_gui/REFERENCES.md` for sources, the full list
of what is deliberately not modelled, and the plausibility gate that refuses
anatomically impossible angles rather than rendering them as peak activation.

Side-on camera placement matters more in this mode than any other: a front-facing camera
collapses the forearm's projection, and the muscle map surfaces that as "no data" rather
than quietly showing wrong colours. The plausibility gate exists precisely because the 2D
projection produces anatomically impossible angles off-axis.

## Interface (draft)

Metrics message consumed by `runtime/fusion`:

```json
{
  "timestamp_us": 123456789,
  "keypoints": [[x, y, conf], ...],
  "metrics": {
    "spine_angle_deg": 0.0,
    "torso_lean_deg": 0.0
  }
}
```

## Open questions (Day-1 hardware triage — SPRINT.md)

- CSI path (RPi5 + OV5647): confirm `libcamera-hello` / `picamera2` sees the module and
  `Picamera2Capture` grants the requested 640x480@30 without frame drops.
- UVC path: which USB webcam / bridge, and its supported UVC modes/FPS
  (`v4l2-ctl --list-formats-ext`)?

## Fallback (12-day sprint)

If the active camera path misbehaves, run this pipeline on a **laptop** with `--source uvc`
and a plain USB webcam, and stream cue events to the host (ADR-0009/ADR-0011 fallback). The
always-green demo slice does not depend on any one camera source.

## Deferred (post-demo)

Stereo depth + 3D pose (ADR-0008 design, preserved) if a stereo cam is sourced. True spine
curvature returns then.

Note that camera-independent joint angles do **not** need stereo — MediaPipe's
model-estimated 3D would do it, and ADR-0013 records a working implementation. What blocks
it is the decision-engine thresholds, which are calibrated against the 2D projection; that
re-tuning is the prerequisite, not new hardware.

## Next steps

1. **Day 1:** confirm the OV5647 enumerates + streams over CSI on the RPi5; measure FPS.
2. Live 2D pose keypoints overlay.
3. 2D arm metrics + timestamped output to the runtime.
