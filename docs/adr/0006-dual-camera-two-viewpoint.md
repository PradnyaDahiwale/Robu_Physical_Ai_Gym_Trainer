# ADR-0006 — Dual OV5640: two-viewpoint (side + front), not stereo

- **Status:** ⚠️ SUPERSEDED by [ADR-0008](0008-stereo-camera.md) (2026-08-08) — the UNO Q
  exposes a single MIPI-CSI connector that cannot be extended/split to two separate camera
  locations, so a side+front two-viewpoint arrangement is not physically achievable. We move
  to a stereo camera module (two sensors on one board → one FPC → the single CSI socket).
- **Original status:** Accepted (2026-08-05)
- **Context tag:** Hackathon / demo phase; supersedes the single-IMX519 assumption

## Context

Hardware on hand is a **pair of OV5640** sensors (5MP, MIPI CSI-2 2-lane or DVP), replacing
the originally spec'd single Sony IMX519. Two cameras can be used as either:

1. **Stereo pair** — side-by-side, same view, known baseline → depth → 3D pose and strong
   spine curvature. Requires hardware frame-sync (FSIN genlock) between the two OV5640s,
   two CSI lanes, and stereo calibration.
2. **Two viewpoints** — cameras at different angles (side + front) → no depth, but each
   fault observed from its best plane.

## Decision

Use the pair as **two viewpoints: one side (sagittal) + one front (coronal)**.

- **Side** camera owns the sagittal-plane, safety-critical metrics: spine rounding, squat
  depth, hip/knee ROM, torso lean.
- **Front** camera owns the coronal-plane metric: knee valgus (knees caving) and lateral
  symmetry.

## Rationale

- For **squats specifically**, the dangerous faults live in different planes — measuring each
  from the plane it occurs in beats one noisy depth estimate.
- A side-on view largely removes the out-of-plane projection error that made **monocular
  spine curvature** risky, without stereo's cost.
- **No hardware genlock or stereo calibration** needed — the two OV5640s run independently and
  are fused loosely on the runtime timeline (ADR-0002), not pixel-aligned. Big simplification
  for a hackathon timeline.

## Consequences

- **Positive:** simpler bring-up; better per-fault coverage for squats; directly mitigates the
  monocular-spine-curvature risk in the plan.
- **Negative / risk:** now **two pose inferences per frame** on the UNO Q — raises the compute
  question in ADR-0001. Mitigation if too heavy: alternate views frame-to-frame, or a lighter
  pose model.
- Requires **repeatable camera placement** (marked side + front positions/heights) so metric
  thresholds stay valid across sessions.
- Loses true 3D depth. Acceptable for squat coaching; revisit if a future exercise needs it.

## Fallback

If two-viewpoint proves insufficient for a target metric, the same pair can be re-arranged as
a **stereo** rig (accept the genlock + calibration cost) — supersede this ADR at that point.
