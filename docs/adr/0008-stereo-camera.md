# ADR-0008 — Stereo camera module (single CSI), not two-viewpoint

- **Status:** ⚠️ SUPERSEDED by [ADR-0009](0009-usb-webcam-mono.md) (2026-08-08) — the CSI
  socket is on the media carrier (ASX00083), which is out of stock, so **no CSI/MIPI camera
  (stereo module included) can attach** in time. We move to a single USB webcam (mono 2D).
  This stereo design is preserved for a post-demo upgrade if the carrier restocks or a USB
  stereo cam is sourced.
- **Original status:** Accepted (2026-08-08)
- **Context tag:** Hackathon / demo phase; **supersedes ADR-0006**
- **Related:** ADR-0001 (compute), ADR-0007 (pose model), SPRINT.md (12-day deadline)

## Context

ADR-0006 planned to use the two OV5640s as **two viewpoints** (one side, one front). That
requires two independent cameras at two physical locations. **The Arduino UNO Q exposes a
single MIPI-CSI connector and it cannot be extended or split** to reach two separate
positions. The QRB2210 chip supports dual ISP, but the board's connector does not expose it
usefully for two spatially-separated cameras. So two-viewpoint is not physically achievable
on this hardware.

## Decision

Use a **stereo camera module**: two image sensors on a **single board**, sharing **one FPC
into the UNO Q's single CSI socket**. Both sensors view the lifter from **one direction**
with a fixed known baseline, giving **stereo depth → 3D pose**.

**Placement:** position the stereo rig on the **side (sagittal) plane**, favoring the
injury-critical metrics — spine rounding, squat depth, torso lean, hip/knee ROM. Knee valgus
becomes best-effort from the 3D reconstruction rather than a dedicated front view.

## Rationale

- **Solves the physical constraint** — one board, one FPC, one connector.
- **Revives the strongest differentiator.** Monocular spine curvature was our top risk;
  stereo depth gives real 3D geometry, making spine-curvature estimation far more defensible
  than either mono or two loosely-fused 2D views.
- **Same inference budget.** 3D pose = run 2D pose on left + right images, then triangulate.
  That is the same **two inferences per frame** SP-1 already benchmarks (ADR-0007) — no new
  compute risk. Triangulation is cheap arithmetic.

## Consequences

- **New requirement: stereo calibration.** Intrinsics + extrinsics via a checkerboard, once
  per physical rig. Adds a calibration step (and a saved calibration file) before metrics are
  valid. This is the main new cost vs. ADR-0006.
- **One viewing direction.** We can no longer see spine (side) and knee valgus (front) each
  from their ideal plane. Mitigation: side placement keeps the safety-critical metrics strong;
  valgus is derived from depth (accept lower confidence for the demo).
- **Rectification step** added to the vision pipeline (undistort + align L/R) before pose.
- **Hardware:** confirm the stereo module is UNO Q-compatible on the Arduino Debian image
  (driver for the sensor, single-FPC pinout). If the two loose OV5640s can't be used as a
  stereo pair (no shared board / no genlock), a **commercial stereo module** (e.g. an
  OV5640/OV9281-based dual-sensor board, or an Arducam-style stereo unit) is the fallback.
- **Metrics update:** all squat metrics now come from one 3D-capable view (see `vision/`),
  removing the per-view `"view": "side"/"front"` tagging from ADR-0006.

## Open questions (Phase-0 / Day-1 items)

- Is there a stereo module on hand, or do we need to source one that the UNO Q CSI driver
  supports? **This is a Day-1 hardware-triage blocker (SPRINT.md).**
- Baseline (sensor spacing) and working distance vs. depth accuracy at squat range (~2–3 m).
- Frame sync between the two stereo sensors — most stereo modules genlock on-board; confirm.

## Fallback (for the 12-day sprint)

If a working stereo module isn't available in time, fall back to **a single OV5640, side
placement, 2D-only metrics** (mono depth/spine proxy from the shoulder–hip line — the
original monocular approach, accepted as lower-fidelity). The demo's always-green slice
(SPRINT.md Day 6) does **not** depend on stereo — it works with a single camera. Stereo depth
is an upgrade layered on top, not a demo dependency.
