# Documentation

- [`SPRINT.md`](SPRINT.md) — **⏱ 12-day demo sprint (Aug 8→20, 2026)**: day-by-day plan,
  the always-green fallback strategy, and standing fallback triggers. Read this first.
- [`PRIOR_ART.md`](PRIOR_ART.md) — what others built (Pi/MCU/webcam form-correction + IMU
  exercise recognition); drives our posture-error model approach (angle-rules now, ML later).
- [`../DEVELOPMENT_PLAN.md`](../DEVELOPMENT_PLAN.md) — the master plan: workstreams, phases,
  risks, open decisions.
- [`PHASE_0.md`](PHASE_0.md) — **active phase**: de-risking spikes (SP-1…SP-7), targets, and
  the go/no-go review. Runnable harness lives in `tools/latency_bench/` and `tools/capture_rig/`.
- [`adr/`](adr/) — Architecture Decision Records. One file per significant, hard-to-reverse
  decision. Numbered, immutable once accepted (supersede rather than edit).

## ADR index

| ADR | Title | Status |
|---|---|---|
| [0001](adr/0001-compute-topology.md) | Compute topology: camera + pose + fusion on UNO Q | Accepted |
| [0002](adr/0002-time-sync.md) | Multi-sensor time synchronization | Proposed |
| [0003](adr/0003-edge-model-runtime.md) | Edge model runtime format | Accepted (TFLite) |
| [0004](adr/0004-latency-budget.md) | End-to-end coaching latency budget | Proposed |
| [0005](adr/0005-voice-agent-placement.md) | Voice agent: on-device vs cloud | Deferred |
| [0006](adr/0006-dual-camera-two-viewpoint.md) | Dual OV5640: two-viewpoint (side + front) | ⚠️ Superseded by 0008 |
| [0007](adr/0007-pose-model.md) | Pose model: MoveNet Lightning (INT8 TFLite) | Accepted |
| [0008](adr/0008-stereo-camera.md) | Stereo camera module (single CSI), not two-viewpoint | ⚠️ Superseded by 0009 |
| [0009](adr/0009-usb-webcam-mono.md) | Single USB webcam, mono 2D (no CSI/carrier) | Accepted (side-view requirement relaxed by 0014) |
| [0010](adr/0010-posture-error-approach.md) | Posture errors: angle-rules now, ML classifier later | Accepted |
| [0011](adr/0011-uvc-interface-contract.md) | UVC as camera interface contract; source swappable (webcam ↔ ESP32-P4/OV5647) | Accepted |
| [0012](adr/0012-rpi5-csi-host-swap.md) | Compute host swap to Raspberry Pi 5; CSI capture path for OV5647 | Accepted |
| [0013](adr/0013-metric-3d-angles-filtering-virtual-imu.md) | Angle accuracy: filtering + gravity reference adopted; metric 3D tried and reverted | Accepted |
| [0014](adr/0014-camera-placement-azimuth-foreshortening.md) | Camera placement: azimuth is what matters; recover angles from foreshortening | Accepted |
