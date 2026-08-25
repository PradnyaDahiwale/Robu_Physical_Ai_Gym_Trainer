# ADR-0014 — Camera placement: azimuth is what matters; recover angles from foreshortening

- **Status:** Accepted (2026-08-23)
- **Context tag:** Post-demo accuracy work, follow-on to ADR-0013
- **Related:** ADR-0009 (side-view requirement — **relaxed by this ADR**), ADR-0013
  (filtering adopted, metric 3D reverted)

## Context

ADR-0009 told users to stand side-on and the code silently accepted whatever it got
when they didn't. Every session ever logged shows the consequence:

```
session              reps  min elbow  max swing   impossible
2026-08-22_102050     15       0.9°     162.4°      12/15
2026-08-22_124148     21       0.2°     148.4°      18/21
2026-08-22_160434     14       0.1°     156.7°      14/14
2026-08-23_075746      7       1.6°     122.3°       6/7
```

A real full curl bottoms out at 30–40°; 10 of 12 sessions reported minima near 0°.
Shoulder-swing values of 50–177° would put the upper arm overhead. Every rep in the
most recent session was flagged `swinging`, so the athlete was told their form was
bad on every single rep, on the basis of geometry that cannot exist.

And the placement guidance was itself unachievable in practice: people put a phone
on the floor, not a tripod at chest height beside them.

## The measurement that reframed the problem

Projected elbow-angle error for a true 70° curl, 2 m away:

| camera azimuth | floor (5 cm) | knee (50 cm) | chest (1.4 m) |
|---|---|---|---|
| **0° (in front)** | 70.0° | 70.0° | 70.0° |
| 30° | 35.4° | 30.1° | 4.8° |
| 60° | 12.6° | 9.6° | 1.7° |
| **90° (side-on)** | **2.1°** | 0.8° | 0.2° |

**Camera HEIGHT is nearly free. Camera AZIMUTH is everything.** A phone on the floor
beside your foot loses ~2°; the same phone in front of your feet loses 70° at any
height. The original guidance conflated the two and emphasised the wrong one.

## Decision

**One setup pose calibrates everything placement-dependent.** Upright, FACING the
camera, arms hanging, held ~1 s (`vision/camera_pose.py:SetupCalibration`). It
yields the gravity up-vector (trunk lean), the square-on shoulder width (azimuth
zero point) and every limb length (foreshortening reference) — and, because the arms
hang in the image plane, a known depth-zero start that resolves the recovery's sign
ambiguity. Those three needs are met by the same pose, so it is one step. It refuses
a side-on or arms-raised pose rather than calibrating from a bad one.

**A — Estimate view azimuth from the pose** (`vision/view_angle.py`). Apparent
shoulder width shrinks as the subject turns away while torso length doesn't, so
`shoulder_width / torso_length` compared against the calibrated square-on ratio
inverts to an azimuth. Graded GOOD / MARGINAL / POOR, with an on-screen instruction
("turn 70° more side-on") and a permanent `VIEW` chip in the status strip.

**B — Grade every metric** (`CONF_OK / CONF_LOW / CONF_UNUSABLE / CONF_UNKNOWN`).
Uncalibrated reports `unknown` rather than assuming good. A poor view with no
correction available reports `unusable`, and `ArmMetrics.usable(side)` gates the rep
counter, so impossible geometry no longer reaches the form rules or the history log.

**C — Reject a poorly tracked side instead of guessing.** `TRACK_MIN_CONF = 0.6`
(vs `Keypoint.ok`'s 0.3, which is fine for *drawing* but not for *measuring*), plus a
relative test: a chain under 75% of its mirror's confidence is occluded. This is the
direct fix for the 50–177° swing values — they came from `shoulder_flexion_deg` being
computed against a torso axis built on an inferred far hip.

**D — Recover the angle from limb foreshortening** (`vision/foreshorten.py`). A
segment's true length is fixed, so `cos(out-of-plane angle) = apparent / reference`,
and the joint angle can be reconstructed in 2.5D. Blended with the projected angle by
confidence, and by how much the view needs it, so a good side-on setup is never
perturbed.

**E — Grade squat depth by keystone severity, and apply no numeric correction.**

## Results

Mean |error| across a whole curl (170°→40°):

| azimuth | declared height | 2D only | with D |
|---|---|---|---|
| **0° (in front)** | **below** | 46.6° | **4.3°** |
| 0° | mid | 40.6° | 9.0° |
| 20° | below | 32.6° | 4.0° |
| 40° | below | 18.0° | 5.5° |
| 60° | below | 10.2° | 7.0° |
| 90° (side-on) | below | 2.4° | 3.0° |

Error is now ≤9° from **any** viewpoint, and nothing got worse. A camera on the floor
in front of the athlete — the placement people actually use — goes from unusable to
4°.

## Why the camera height must be DECLARED

This was the subtle part, and it is why `--camera-height below|mid|up` exists rather
than being inferred.

**Pitching a camera up does not rotate the image.** A vertical torso still projects
to a vertical line, so the gravity calibration — which reads the torso's apparent
direction — measures camera **roll** and is completely blind to **pitch**. Measured:
a floor-level camera and a chest-height one both report ~0° tilt.

What pitch does instead is foreshorten *vertical* things by `cos(elevation)`. Since
the calibration pose is a standing one, that factor is baked into every limb length
it captures — so a vertical arm on a floor camera looks like it lies in the image
plane, and the recovery finds no depth to restore. Dividing the declared elevation
back out (`BodyReference.true_segment`) is what took the floor-level in-front case
from 28.5° to 4.3°.

Nothing in a single image reveals camera pitch. Declaring it is not a convenience.

## Two design errors worth recording

**Combining segment confidences with `min` disabled the correction entirely.** The
segment that sets the frame's scale gets `cos θ = 1` by construction, hence zero
depth confidence — but that means "this segment is in the image plane and has no
depth to recover", a statement of fact, not of uncertainty. `max` is correct: what
matters is whether the *foreshortened* segment is well determined, and the in-plane
one is what anchors it.

**Estimating scale as `m = max(ratio)` silently absorbed any component the two
segments SHARED.** A whole arm tilted away from the image plane — exactly what a
floor camera produces — then looked perfectly in-plane. With tilt-corrected
references the ratio *is* `cos θ` absolutely, so no relative scale is needed; `m`
survives only as an overshoot guard.

## Consequences

- **ADR-0009's side-view requirement is relaxed, not removed.** Side-on is still
  best and needs no correction at all. But any azimuth is now usable, and the app
  *tells* the athlete when their placement is costing them accuracy instead of
  silently producing nonsense.
- **The rep counter now sees fewer, better reps.** Sides the viewpoint can't support
  are withheld, so a session may log fewer reps than the athlete performed. That is
  the intended trade: a missing rep is recoverable, a rep scored on impossible
  geometry poisons the history.
- **Calibration is now mandatory for the corrections** — uncalibrated, everything
  degrades to the previous 2D behaviour and reports `unknown` confidence.
- **`shoulder_flexion_deg` has since been replaced** — see the addendum below.
- **No keystone correction for squat depth.** Validating one needs a squat model with
  anatomically constant segment lengths; the synthetic model built for this work had
  a thigh that changed length with depth, so its evidence was void. Measured bias was
  identical at all three camera heights, i.e. no height-dependent effect was
  demonstrated. Depth is flagged `low` on a floor camera and left numerically alone.

## Verification

`tests/test_placement.py` asserts the founding premise (azimuth dominates, height is
nearly free — if that inverts, revisit this ADR); that azimuth tracks the true camera
position monotonically and is height-insensitive; that calibration refuses side-on and
arms-raised poses; that a poorly tracked or asymmetrically occluded side is withheld;
that a poor view never reports `ok`; that recovery halves the error from a front-on
camera and stands down on a good one; and, concretely, that reported elbow minima stay
above 25° so the impossible values in the session history cannot recur.


---

## Addendum (2026-08-23): sagittal flexion, and set structure

### `shoulder_flexion_deg` -> `sagittal_flexion`

The metric listed above as the outstanding weak point is now replaced. It used to be
`angle_at(shoulder, hip, elbow)` — the angle between the upper arm and the SAME-SIDE
shoulder->hip line — which summed three unrelated quantities:

| source | contributes (front-ish view) |
|---|---|
| torso taper (shoulders wider than hips) | ~10° |
| arm abduction (arm hangs away from the body) | ~7° |
| forward swing — the only one that means "swinging" | 0° |
| **total on a RESTING arm** | **16.9°** |

Against a 25° threshold that left ~8° of headroom, so the limb turned red after about
8° of real movement. Measured front-on, the old metric barely responded to actual
swing at all: 16.9° at 0° of swing, 21.5° at 40°.

One correction to the earlier diagnosis: **this error is view-dependent.** Side-on,
the taper lies along the depth axis and is invisible, so the old metric was already
correct there (0°→0°, 25°→25.4°). The 16.9° baseline is a front-ish-view artefact.

`sagittal_flexion` decomposes the upper arm against the torso's own axes:

    along   projection onto the hip-mid -> shoulder-mid axis  (kills the taper)
    p       the remaining IN-IMAGE component
    d       the OUT-OF-IMAGE component, from foreshortening recovery

and separates abduction from flexion using the view azimuth, because which of `p` and
`d` is "forward" depends entirely on where the camera is:

    abduction = p*cos(az) + d*sin(az)
    forward   = -p*sin(az) + d*cos(az)

`d`'s sign is ambiguous, so the sign implying least abduction is chosen — a curl is a
sagittal movement, so assuming the athlete is not also abducting hard is the right
prior. It returns **None** when the camera is front-on and no depth estimate exists,
because the forward swing is genuinely not in the image; reporting abduction as
"swing" is the bug being removed.

Verified: tracks true swing within 2° side-on, varies under 1.5° across body shapes
that previously moved it by 10°, ignores 30° of pure abduction, and refuses a
front-on view without depth.

### Set structure and a hard readiness gate

`runtime/decision_engine/set_coach.py` adds PREP → WORKING → DONE_SET → next set,
with a 10-second "BEGIN REP" countdown (`--reps-per-set`, `--prep-seconds`,
`--total-sets`).

The countdown **freezes** while the athlete is out of position rather than expiring,
and mid-set pauses preserve the set's progress. `vision/readiness.py` is the single
verdict everything obeys: while it is False the countdown holds, no reps are counted,
the hold coach is inhibited and nothing is written to history.

That is a hard gate rather than a warning for the reason this ADR opened with: every
session ever logged contained reps scored from impossible geometry. A rep never
recorded is recoverable; a rep recorded from nonsense corrupts the history and every
report built on it.

### A process failure worth recording

A syntax error in `vision/coach_app.py` passed a 282-test suite, because **nothing
imported it** — the app entry point was the only module with no coverage at all. It
was found by running the app, which is the one place it could still be found.
`tests/test_imports.py` now imports every module, checks `--help` parses, and asserts
`run()` still accepts every CLI keyword. Its completeness check immediately found two
further modules that had never been imported by any test.

### Human presence, and a silent prep window

Two further changes, both prompted by the same observation: the app was willing to
work on things that were not a person.

**`vision/presence.py` -- is that actually a human?** MediaPipe always returns
something once its detector fires. Pointed at an empty room, a chair or a coat on a
door it emits 33 landmarks with respectable `visibility`, and every consumer treats
them as an athlete. `Keypoint.ok` cannot catch this: it asks whether the MODEL is
confident, and the model is confident about its nonsense.

So presence is decided on geometry instead -- proportions as ratios (so distance
doesn't matter), arrangement along the calibrated gravity axis, and frame-to-frame
rigidity of the torso, since a hallucinated skeleton flickers while a real one does
not. With hysteresis: several consecutive plausible frames to enter, more to leave, so
a single noisy frame can't start a set and a brief occlusion can't abandon one.

It is checked FIRST, ahead of calibration, because with nobody in frame "calibrate"
is the wrong instruction.

**One design error, caught by testing against the recommended setup.** The first
version bounded apparent shoulder width from below at 0.10 of torso length. Side-on,
the two shoulder landmarks separate almost entirely along the optical axis, so that
ratio collapses -- measured 0.098 at azimuth 90 against 0.825 square-on. The check
therefore rejected precisely the placement this ADR recommends. Shoulder width is an
excellent AZIMUTH signal (that is what `view_angle.py` uses it for) and carries no
information about whether a body is present. The lower bound is gone; the upper bound
stays, because nothing human is three torso-lengths wide.

**The prep window runs in the background.** `draw_prep_overlay` no longer shows a
countdown digit or a progress ring, only what to do: `GET IN POSITION` (with the one
thing to fix), `GET READY`, `BEGIN REP`, `SET n DONE`. The athlete is walking to their
mark and turning side-on during those ten seconds, not reading a screen, and a ticking
number is noise at the moment they cannot act on it. `SetState.seconds_left` is still
published for anything that wants it -- the renderer deliberately doesn't. Same
principle as the status strip: show what to change, not the machine's internal state.

### Session controls and the summary

`restart set` / `stop` / `resume` / `finish`, all on `SetCoach` so phase changes for
athlete-driven reasons live next to the ones driven by time and reps. Each is
idempotent, because they are bound to keypresses and a held key repeats.

Two decisions worth recording. **`restart_set` rebases the set against the session
total** rather than resetting a counter: reps already logged did happen, so only
"reps in this set" moves, and the rep counter needs to know nothing about sets.
**`stop` during prep resumes into a FULL window** rather than the remainder -- the
athlete stopped for a reason and is probably no longer on their mark.

`finish` is terminal and `resume` cannot revive it, because a summary that could be
un-shown would leave the history log ambiguous: finish closes the log so `session_end`
carries the totals the summary displays. `HistoryLogger._write` now ignores writes
after close, so a rep event arriving late cannot crash the session on a closed file.
