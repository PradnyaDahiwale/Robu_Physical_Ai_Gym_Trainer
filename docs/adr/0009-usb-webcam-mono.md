# ADR-0009 — Single USB (UVC) webcam, mono 2D pose — no CSI, no carrier

- **Status:** Accepted (2026-08-08)
- **Context tag:** Hackathon / demo phase; **supersedes ADR-0008** (and by extension the
  stereo/two-viewpoint lineage in ADR-0006)
- **Related:** ADR-0001 (compute), ADR-0007 (pose model), SPRINT.md (12-day deadline)

## Context

The UNO Q's CSI camera FPC socket is **not on the UNO Q itself** — it lives on the **media
carrier board (ASX00083)**, which breaks out the UNO Q's bottom board-to-board high-speed
connectors. **ASX00083 is out of stock.** Without it, **no CSI/MIPI camera (including our
OV5640s or any stereo module) can physically attach.** Only the ASX00083 schematic PDF is
available.

Fabricating the carrier from the schematic before Aug 20 is not realistic — it routes
controlled-impedance MIPI-CSI differential pairs, needing PCB fab + assembly + bring-up debug
(multi-week, and MIPI is unforgiving on hand-built boards). Post-deadline path only.

## Decision

Use a **single USB (UVC) webcam** connected to the UNO Q over USB (the UNO Q supports a USB
camera when run as a single-board computer). Standard Linux `uvcvideo` driver — **no media
carrier, no CSI, no FPC**. **Mono 2D pose** (one MoveNet inference per frame). Camera placed
on the **side (sagittal) plane**.

## Rationale

- **Removes the hard blocker.** USB bypasses the missing carrier entirely; a UVC webcam is
  plug-and-play on Linux with no extra driver work.
- **Zero procurement risk.** Uses a webcam on hand today — no dependency on a part arriving in
  time (a real risk with 12 days left).
- **Lower compute risk.** Mono = **one** pose inference/frame (vs. two for stereo), which
  *relaxes* the SP-1 latency budget rather than straining it.
- **Side placement** keeps the injury-critical sagittal metrics (spine rounding, squat depth,
  torso lean) as strong as a single view allows.

## Consequences

- **No depth → 2D-only metrics.** Spine curvature reverts to the **2D shoulder–hip–vertical
  angle proxy** (the original monocular approach) — lower fidelity than stereo 3D, but honest
  and sufficient for a squat demo. This re-opens the "monocular spine curvature is a proxy,
  not true curvature" caveat — frame it that way in the demo.
- **Knee valgus is weak from the side** (it's a coronal-plane fault). De-scope it or report it
  low-confidence; the side view can't see it well. This is the metric we lose most.
- **No calibration / rectification / triangulation** — the stereo pipeline steps from ADR-0008
  are dropped. Simpler vision code (good for the timeline).
- **OV5640s + stereo shelved**, not gone — if ASX00083 restocks (or a USB stereo cam is
  sourced later), stereo depth returns as a post-demo upgrade; ADR-0008's design is preserved
  for that.
- Confirm the specific webcam's UVC modes/FPS on the UNO Q (`v4l2-ctl --list-formats-ext`).

## Verify on Day 1

- `probe_cameras.py --list` shows the USB cam as `/dev/video*`; measure FPS at pose input size.
- `bench_pose.py` single-image config (`--no-gpu` first) confirms mono pose latency ≤ budget —
  should pass comfortably since it's one inference.

## Fallback

If the UVC webcam misbehaves on the UNO Q image, run the **vision pipeline on a laptop**
(its webcam) and stream only cue events to the UNO Q — the "edge on UNO Q" story becomes a
stretch goal, but the demo is guaranteed (SPRINT.md fallback ladder).
