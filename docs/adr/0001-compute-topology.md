# ADR-0001 — Compute topology: camera + pose + fusion on the UNO Q

- **Status:** Accepted (2026-08-05)
- **Context tag:** Hackathon / demo phase

## Context

GymMind AI's core promise is edge-first, low-latency coaching with no cloud dependency. The
heavy compute is (a) camera pose estimation and (b) multi-sensor fusion. It could run on the
Arduino UNO Q, on the Android phone, or split. This choice drives the camera interface, the
data flow, and the latency budget, so it must be settled first.

## Decision

The **cameras connect to the Arduino UNO Q**, and **pose estimation + sensor fusion + the
decision engine run on the UNO Q** (Linux/MPU side). The camera hardware is a **single USB (UVC) webcam** (mono 2D pose) — the media carrier
(ASX00083) that would expose a CSI socket is out of stock, so USB is the attach path
(ADR-0009, superseding the stereo plan in ADR-0008). The gloves stream to the UNO Q over BLE.
The phone is a thin client: it plays voice cues and shows rep count / summary.

## Consequences

- **Positive:** strongest "edge, no cloud" story; single fusion timeline on one device;
  phone stays simple; works even without a phone present for core coaching.
- **Negative / risk:** UNO Q compute headroom for pose + fusion is unproven — still the #1
  Phase-0 benchmark, but **mono 2D pose = one inference/frame**, which *relaxes* the load
  (ADR-0009) vs. the earlier two-inference stereo plan. Fallback if still too heavy: lighter
  model, drop FPS, or move pose to the phone.
- Camera now attaches over **USB**, not CSI — no carrier dependency. Confirm the webcam
  enumerates on the Arduino Debian image.

## Fallback trigger

If Phase-0 benchmarks show the UNO Q can't hit the FPS/latency budget for pose + fusion,
supersede this ADR with a split-topology decision.
