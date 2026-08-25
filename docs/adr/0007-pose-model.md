# ADR-0007 — Pose model: MoveNet Lightning (INT8 TFLite) on the UNO Q

- **Status:** Accepted (2026-08-05) · **revisit pending SP-1** — benchmark **MediaPipe Pose
  Lite** head-to-head (PRIOR_ART.md: it's the field default, 33 landmarks aid angle quality,
  and mono latency (ADR-0009) is now relaxed enough to reconsider it). Pick on measured
  latency + landmark quality.
- **Context tag:** Hackathon / demo phase
- **Related:** ADR-0001 (compute topology), ADR-0003 (runtime format), ADR-0004 (latency),
  ADR-0006 (two viewpoints)

## Context

The UNO Q's SoC is a **Qualcomm QRB2210** (Dragonwing): **quad-core Cortex-A53 @ 2.0 GHz +
Adreno GPU**, 4 GB RAM, Debian Linux. There is **no marketed dedicated NPU / TOPS figure**;
a Hexagon DSP exists but the QNN/SNPE tooling to use it from Arduino's Debian stack is
uncertain. (The demo camera is a single USB webcam — ADR-0009 — so pose runs one inference
per frame; the two-inference numbers below apply only to the deferred stereo upgrade, ADR-0008.)

Net constraint: pose inference runs on **CPU (4× A53) or the Adreno GPU via TFLite GPU
delegate** — no NPU shortcut. And the stereo-camera decision (ADR-0008) means **two pose
inferences per frame** (left + right images, triangulated to 3D).

## Decision

Use **MoveNet Lightning, INT8-quantized, via TFLite** as the pose estimator, one instance per
view.

## Rationale

- **Single-person, single-shot** — no separate person-detector stage (unlike top-down
  YOLO-pose / RTMPose / ViTPose). We have exactly one lifter in frame, so this is ideal and
  saves the detector's cost.
- **Fastest credible option** on a quad-A53; purpose-built for real-time mobile pose.
- 17 COCO keypoints give shoulders / hips / knees / ankles — everything the squat metrics
  need. **Spine curvature is derived** from the shoulder–hip–vertical line regardless of model
  (no pose model outputs actual vertebrae), so we lose nothing vs. richer models here.
- INT8 + TFLite matches the edge-runtime direction and runs on both CPU and the Adreno GPU
  delegate.

## Alternatives considered

- **BlazePose Lite (MediaPipe Pose):** single-person, 33 keypoints (finer torso). Viable
  fallback if we later want more landmarks; slightly heavier. Keep as plan B.
- **MoveNet Thunder:** same family, more accurate, ~2–3× slower. Use only if Lightning's
  accuracy is insufficient and latency headroom exists.
- **YOLOv8-pose / RTMPose / ViTPose:** top-down (need a detector) and/or too heavy for 4× A53
  running two views. Rejected for the demo.

## Latency plan (two inferences/frame vs. ADR-0004 ≤80 ms pose budget)

Stereo 3D pose runs MoveNet on **both L + R images per frame** (needed to triangulate), so
≈30–50 ms/inference → ~60–100 ms per stereo frame, which strains the budget. Levers, in
preference order (note: you **cannot** alternate L/R — triangulation needs both eyes in the
same frame):

1. **Adreno GPU delegate** (TFLite OpenCL) — offload both inferences off the A53s.
2. **Run full stereo 3D every other frame**, interpolate the skeleton between — halves pose
   load; 3D refreshes ~every 66 ms at 30 fps capture, fine for squat faults.
3. Drop capture to 15 fps.
4. (Fallback path only) single-camera 2D pose = one inference/frame — used if we fall back off
   stereo per ADR-0008.

Validate actual numbers in the **Phase-0 benchmark** (this is the #1 spike) and record them
back here.

## Consequences

- `vision/` loads MoveNet Lightning TFLite; `ml/export/` targets TFLite (informs ADR-0003).
- Adds a Phase-0 task: benchmark MoveNet Lightning on the UNO Q, CPU vs. Adreno GPU delegate,
  one vs. two views, to pick the latency lever.
- If Phase-0 shows even Lightning can't hit budget for the stereo L+R pair on this SoC,
  escalate to the every-other-frame scheme, drop FPS, or fall back to single-camera 2D
  (ADR-0008) / move pose to the phone (revisit ADR-0001).
