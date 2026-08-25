# Muscle-map GUI — sources and honest limits

## The one thing to understand

**This view infers activation from joint geometry. It does not measure it.**

Real muscle activation is measured with electromyography (electrodes on or in the
muscle). A camera gives joint positions. Everything in `activation.py` is a
heuristic curve mapping angles to a plausible activation level, chosen to be
biomechanically defensible — not a physiological reading. The on-screen legend
says so, and so does every docstring in this package.

If a future version gains real EMG hardware, `Activation.level` is the field to
swap; nothing else in the render path needs to change.

## Anatomy sources

Attachment points in `anatomy.py` are anatomy translated into fractions along
tracked bone segments.

- **Biceps brachii** — origins on the scapula (short head: coracoid process; long
  head: supraglenoid tubercle), insertion at the radial tuberosity and bicipital
  aponeurosis. Crosses three joints: glenohumeral, humeroulnar, and proximal
  radioulnar. Actions: elbow flexion (strongest supinated), forearm supination,
  weak shoulder flexion.
  <https://en.wikipedia.org/wiki/Biceps>

  Modelled as `shoulder → 20% along elbow→wrist`, because the insertion is distal
  to the elbow. The shoulder-flexion term in `elbow_flexor_level()` exists
  because the long head crosses the shoulder.

## Why the activation curves are shaped the way they are

**Elbow flexors peak mid-range, not at peak curl.** In a curl the torque the
elbow flexors resist is (load × horizontal distance from elbow to hand), largest
when the forearm is horizontal near 90°, smaller at both full extension and full
flexion. So `elbow_flexor_level()` is `0.30·f + 0.70·sin(πf)` — a monotonic
tension term plus a mid-range moment peak. This looks like a bug and is not.

**Knee extensors are monotonic.** Unlike the curl, the extensor moment demanded in
a squat keeps growing as the knee bends deeper, so `knee_extensor_level()` rises
without a mid-range peak.

**Eccentric < concentric.** Eccentric (lowering) contractions produce force at
lower activation than concentric ones, hence `ECCENTRIC_COEFF = 0.78` applied to
the lowering phase.

**Isometric stabilizers track lean, not excursion.** Erector spinae and abdominals
brace rather than move, so they have no joint angle to key off. Trunk lean from
vertical is the available proxy for the spinal moment they resist.

### On %MVIC numbers

Published EMG percentages were deliberately *not* baked into these curves. They
vary widely between studies with load, tempo, grip, training status, and
normalisation method, and a single quoted percentage would imply a precision this
approach does not have. The curves encode *relative emphasis and shape*, which is
what a camera can support. Muscle **roles** (primary / synergist / stabilizer) do
come from the sources above, since those are well established and far less
contested than the numbers.

## What this deliberately does not model

| Not modelled | Reason |
|---|---|
| Individual muscle heads (4 quads, 2 biceps heads) | 13 keypoints cannot separate them; vastus intermedius is invisible without dissecting rectus femoris |
| Gluteus medius / minimus | Coronal-plane stabilizers, invisible from the sagittal view the metrics assume |
| Adductor magnus (drawn, low confidence) | A real squat agonist, but medial — occluded by the near leg from a side view. Rendered faintly and flagged |
| Intramuscular pressure | Not obtainable from any sensor in this project. The word "pressure" is reserved for the glove's palm sensor; everything else is "load" |

### Previously excluded, now modelled

Expanding `_MP_MAP` from 13 to 23 landmarks unlocked one of the original exclusions:

- **Forearm supination**. Needs hand landmarks -- MediaPipe 17-22 (`PINKY`,
  `INDEX`, `THUMB` per side). The hand's transverse axis (pinky→index) compared
  against the forearm's perpendicular gives a rotation proxy. It matters because
  the source above lists supination among the biceps' actions and notes elbow
  flexion is "strongest when the forearm is supinated" — so a pronated forearm
  shifts demand to brachialis/brachioradialis, which this model folds into the
  forearm flexor group.

  **This is a coarse proxy**, in the same class as other geometric approximations
  in this file. It is a 2D projection of a 3D rotation: it degrades when the
  forearm points at or away from the camera, cannot separate rotation from wrist
  deviation, and its absolute sense (which end is "supinated") is approximate.
  `supination_factor()` therefore maps it through a cosine rather than treating
  the degrees as precise — cosine being periodic also avoids two bugs the first
  clamped-linear version had: values past 90° all collapsing to "maximally
  supinated", and a discontinuity where ±180° meet.

MoveNet's 17 COCO keypoints stop at wrist, so this feature is MediaPipe-only and
degrades to `None` rather than guessing.

## The body chart

`body_chart.py` holds a schematic front/back figure whose muscle regions are
filled by the same `Activation` list that drives the video overlay, so the two can
never disagree. It exists because the two views answer different questions:

| View | Strength | Weakness |
|---|---|---|
| Live overlay | Muscles sit on the user's actual moving body | Generated procedurally, must deform to any pose, so the outline is necessarily crude |
| Body chart | Properly proportioned and anatomically legible | Fixed figure; does not follow the user |

Both are shown rather than offering a toggle: the arm workout's primaries split
across the two views (biceps, forearm flexors, deltoid and abs anterior; triceps,
forearm flexors and upper back posterior), and a glanceable panel beats one the
user must interact with mid-rep.

### Provenance and the upgrade path

The polygons are **hand-authored and schematic, not artistic**. The intended
source was
[`react-native-body-highlighter`](https://github.com/HichamELBSI/react-native-body-highlighter)
— MIT licensed, 19 muscle groups, four views (male/female × front/back), with
coordinates in `dist/assets/bodyFront.js` and `bodyBack.js`. Those coordinates
could not be retrieved in this environment, so the data structure here
deliberately mirrors that package's schema — a list of
`{slug, path: {left, right, common}}` over a tall viewBox — making a later swap a
pure data change with no code change:

```bash
npm pack react-native-body-highlighter    # MIT; attribution required if used
```

Rejected alternatives:

- **[Z-Anatomy](https://github.com/LluisV/Z-Anatomy)** — CC BY-SA 4.0 Blender/FBX
  models. The share-alike term is viral and would constrain this project's own
  licensing; it is also a Unity project whose 3D meshes need a renderer this
  pipeline does not have.
- **[OpenSim](https://en.wikipedia.org/wiki/OpenSim_(simulation_toolkit))** —
  Apache 2.0 software (model data licensed separately) with muscles defined as
  paths through via-points on bone segments, i.e. the rigorous version of
  `anatomy.py`. But the models are 3D in their own coordinate frame; registering
  and scaling them onto 2D image keypoints is a research project, not a GUI fix.

### Side convention

`left`/`right` are anatomical, matching `Activation.side`. In the FRONT view the
subject faces the viewer, so anatomical left is drawn right of the midline; in the
BACK view the sides are as drawn. Getting this backwards would silently mirror any
left/right asymmetry, so the mapping lives only in `regions_for()` and is covered
by a test.

## Silhouettes

Each muscle carries its own `profile` — a sequence of half-width multipliers
sampled along its length — instead of every muscle sharing one `sin(πt)` curve.
That shared curve was why the first version rendered every muscle as the same lens
shape at different sizes. A deltoid is widest at its origin and tapers to a narrow
insertion (`P_TAPER_DOWN`); the forearm flexors run long and even with tapered
ends (`P_STRAP`); the abdominal wall is a near-parallel slab (`P_SLAB`); the upper
trapezius narrows sharply toward the neck (`P_TRIANGLE`).

Girth scales off torso length, never the muscle's own projected length: when a limb
rotates toward the camera its projection foreshortens — at squat depth a thigh can
project to a fraction of its true length — and length-scaled bellies shrank to
slivers even though real girth is unchanged.

## Three grades of data, rendered distinguishably

| Grade | Source | Rendering |
|---|---|---|
| **measured** | Glove FSR406 palm sensor, 12-bit ADC | solid filled ring, `MEAS` tag |
| **estimated** | Physics proxy from geometry (lumbar moment, elbow moment) | hollow dashed ring, `EST` tag |
| **inferred** | Heuristic activation curve | muscle fill colour + panel bar |

## The plausibility gate

`~/.aigym-history/2026-08-22_102050.jsonl` — a real session from this project —
contains `min_elbow_deg` values of 0.9°, 3.3° and 7.0°, and `rom_deg` up to
173.7°. These are anatomically impossible. The cause is a front-facing camera:
`angle_at()` measures angles in the image plane, so a curl that swings the forearm
toward the lens foreshortens its projection until the wrist lands almost on top of
the shoulder, collapsing the measured angle toward zero.

A skeleton overlay makes such data look merely odd. A muscle heatmap would render
it as 100% biceps activation and look authoritative. So `activation.py` gates:

- elbow outside `[25°, 185°]` → `level=None`, reason names camera placement
- any required keypoint below `Keypoint.ok` (confidence 0.3) → geometry returns
  `None`, muscle drawn grey

**Camera placement remains a prerequisite.** This view surfaces bad geometry
rather than correcting it. Stand side-on to the camera, per `vision/metrics.py`
and ADR-0009.

## Both arms during a hold

An isometric hold (`runtime/decision_engine/hold_coach.py`) is compulsory
two-arm viewing: the athlete is meant to see both sides lit up, not one side
grey because the far arm's elbow wasn't confidently tracked in a side-on view.
While a hold is COUNTING/RELEASE, `activation.py::_mirror_for_hold` copies a
gated side's missing level from its tracked mirror rather than leaving it
grey — the same already-inferred number, reused, not an independent
measurement of the untracked side. If neither side is tracked there is
nothing to mirror and both stay grey as usual.

