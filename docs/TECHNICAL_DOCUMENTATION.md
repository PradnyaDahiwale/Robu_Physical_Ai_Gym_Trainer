# 1. Title Page

# AI-Gym-Trainer

**Interactive Physical AI Platform for Intelligent Strength Training**

*An edge-first AI strength-training coach that fuses camera pose analysis, smart-glove
IMU sensing, and derived biomechanics into real-time on-screen technique cues — with
spoken/audio delivery and a conversational Android companion planned as future work.*

---

# 2. Abstract

AI-Gym-Trainer is an edge-first Physical AI coach for strength training that fuses three
sensing modalities — camera-based pose analysis, smart-glove IMU sensing, and derived
biomechanics — into real-time technique coaching delivered as on-screen text cues;
spoken/audio delivery and a conversational Android companion with persistent workout
memory are planned future work (see §12).
A single mono camera (Hy-Usb2.0*MIC) tracks upper-body
pose; a wrist-worn glove streams 6-axis IMU data over BLE. These streams are
time-aligned and fused into a per-frame movement state that a rule-based decision
engine turns into rep counts and corrective flags (`shallow_rom`, `swinging`,
`too_fast`, `too_slow`), shown on screen in real time with a target end-to-end
latency of ≤300 ms. The platform's differentiators are dual-sensor fusion (vision +
wearable), edge inference (no cloud dependency for coaching), a gravity-calibrated
trunk-lean proxy driving the muscle-activation visualization, and a planned voice
coach designed to carry conversational memory across sessions. This document covers
the arms (bicep-curl) workout, the platform's current and only supported exercise.

---

# 3. Introduction / Problem Statement

Free-weight training is largely unsupervised: most lifters get no real-time feedback
on form, and small technique errors (spinal rounding, uncontrolled swing, grip
instability) compound into injury risk or wasted training stimulus over time. Human
coaching solves this but doesn't scale, and generic wearables (a wristband, a rep
counter) don't observe the two things that actually reveal bad form — body posture and
grip/force at the point of contact.

AI-Gym-Trainer's premise is that **coaching-grade form feedback needs more than one
sensing modality**, delivered with low enough latency to be corrective rather than
retrospective, and running at the edge so the athlete isn't waiting on a network round
trip. Four differentiators anchor the design (`DEVELOPMENT_PLAN.md` §2):

1. **Smart gym glove** — a 6-axis IMU (MPU6050) on a wrist-worn unit, not a generic
   wristband — motion signal (rep tempo, swing, orientation) from the same hand doing
   the work. Palm-pressure/grip sensing is planned but not yet built (see §12).
2. **Edge inference** — pose estimation, sensor fusion, and the decision engine run
   locally (originally targeted at the Arduino UNO Q), so coaching has no cloud
   round-trip in the loop.
3. **Posture/spine proxy beyond raw keypoints** — a shoulder–hip–vertical angle proxy,
   calibrated against gravity and corrected for camera placement, standing in for true
   3D spinal curvature that a single mono camera cannot measure directly. Today this
   feeds the muscle-activation visualization's isometric trunk/lumbar-load estimate
   (`vision/muscle_gui`) — `ArmMetrics` carries no trunk field, so it does not yet
   drive a decision-engine coaching cue.
4. **Multi-sensor fusion** — vision and glove streams are time-aligned onto one
   timeline rather than treated as independent signals, so a cue can be corroborated
   by an independent sensor rather than asserted from pose alone.

The current build covers the **arms (bicep-curl)** workout end to end — pose,
glove fusion, decision engine, and cue delivery are all implemented and validated
against this one exercise.

---

# 4. System Architecture

## 4.1 Overview

Two overview diagrams cover the same system at different levels of detail:

- **`presentation/ai_gym_trainer_flow_diagram.html`** — pictorial walkthrough of the
  end-to-end flow, intended for a demo audience.
- **`docs/arduino_block_diagram.html`** — hub-and-spoke block diagram, publication
  style, showing the glove, camera, compute host, and phone as blocks around the
  runtime core.

Both are titled `AI-Gym-Trainer` per this repo's diagram-title convention.

## 4.2 Hardware interfacing

**`docs/hardware_interfacing_diagram.html`** (paired with `hardware/README.md`) covers
how the glove's sensors, MCU, and battery interconnect, and how the camera attaches to
the compute host. See §5 for the details it depicts.

> **Note (resolved 2026-08-23):** this file's `<title>`/`<h1>` previously read
> "GymMind AI — Hardware Interfacing Flow" instead of `AI-Gym-Trainer`; it now
> follows the same convention as the other four diagram HTML files in the repo.

## 4.3 Data / software flow

**`docs/data_io_flow_diagram.html`** traces data from sensor to cue:

```
UVC webcam / RPi5 CSI (OV5647) ──┐
                                  ├─> pose (BlazePose, mono 2D) ─> metrics ─> Kalman filter ─┐
Glove BLE (real/virtual/fake) ───┘                                                            ├─> fusion ─> decision engine ─> cue ─> on-screen display
                                                                                                ┘
```

This is the same pipeline detailed module-by-module in §7.

---

# 5. Hardware Design

## 5.1 Glove (WS-1, `hardware/`)

Budget build: a single 6-axis IMU on an ESP32-C3-MINI-1 — no pressure sensor, no
per-finger array, no haptic motor (`hardware/README.md`).

| Sensor / part | Component | Location | Rationale |
|---|---|---|---|
| 6-axis IMU | MPU6050 (GY-521 breakout) | Back of hand, over the metacarpals | Rigid mount minimizes soft-tissue wobble; carries motion/rep/tempo — the primary glove signal. 100 Hz over I2C. No magnetometer (gyms are magnetically noisy; coaching needs relative motion, not heading). |
| MCU + BLE + battery | ESP32-C3-MINI-1 + LiPo (150–300 mAh) + TP4056 USB-C charge module | Wrist cuff | Heaviest parts at the wrist minimize interference with hand motion; samples the IMU (I2C) and packs the timestamped BLE packet. |

**Wiring** (`hardware/glove_schematic.svg`): MPU6050 on I2C (GPIO4/5, address `0x68`,
AD0 low); LiPo + TP4056 for charge.

Two gloves are mirrored (`glove_id`: 0 = left, 1 = right); each requires its own
flashed binary (see §6).

## 5.2 Camera / compute host

- **Capture backend in use:** a plain UVC (USB Video Class) webcam
  (Hy-Usb2.0*MIC) over USB, pinned to MJPEG negotiation. An ESP32-P4 + OV5647
  bridge (`firmware/esp32p4/`) is interface-compatible on the same UVC path, so
  swapping cameras is a zero-code-change operation (ADR-0011).
- **CSI backend (also in the codebase, not the current setup):** `picamera2`/
  `libcamera` support for a Raspberry Pi 5 + OV5647 module over CSI-2 (ADR-0012)
  exists as an alternate capture path, selected with `--source csi`.
- **Placement:** a single mono camera; azimuth (rotation relative to the athlete)
  matters far more than height (ADR-0014) — see §9.

---

# 6. Firmware (`firmware/glove/`, WS-2)

Runs on the ESP32-C3-MINI-1 (RISC-V, BLE 5.0), using the Arduino-ESP32 core (`Wire` for
I2C, `analogRead` for ADC — no RTOS needed for this sampling loop).

**Sampling loop:** MPU6050 accel + gyro over I2C at a target 100 Hz, packed into a
binary BLE notification with a monotonic timestamp for fusion time-sync (ADR-0002).

**BLE GATT:** advertises as `GymMind-Glove-<GLOVE_ID>` (e.g. `GymMind-Glove-0` /
`GymMind-Glove-1`), exposing a custom GATT service with a notify-only sensor-stream
characteristic. The advertised name is a *pre-connection hint only* —
`runtime/sensor_manager`'s `GloveRegistry` pins each physical glove to a role by its
stable BLE MAC address, persists that mapping, and cross-checks it against the
in-packet `glove_id` byte on every connection, raising `GloveRoleConflict` rather than
silently swapping which hand gets coached.

**Wire format** — `GlovePacket`, defined in `firmware/glove/src/glove_packet.h` and
enforced at compile time (`static_assert(sizeof(GlovePacket) == 18, ...)`):

```c
struct GlovePacket {
  uint32_t timestamp_us;  // glove monotonic clock (micros() since boot)
  int16_t  accel[3];      // MPU6050 raw LSB, ±2g range
  int16_t  gyro[3];       // MPU6050 raw LSB, ±250 dps range
  uint8_t  glove_id;      // 0 = left, 1 = right
  uint8_t  seq;           // rolling sequence number, wraps at 256
};                        // 18 bytes, packed
```

`seq` supports drop detection on the receive side; `timestamp_us` is the input to the
one-way min-filter clock-offset estimate `runtime/sensor_manager` uses to map glove
samples onto the host clock (a lighter-weight stand-in for the full ADR-0002 handshake,
since the firmware characteristic is notify-only with no write-back).

Deferred to Phase 2+: palm-pressure sensing (single-taxel FSR406, see §12), OTA
updates, custom PCB, power optimization.

---

# 7. Software Pipeline (`vision/`, `runtime/`)

```
UVC webcam/bridge ──USB──> uvcvideo, /dev/video*  ─┐
OV5647 (RPi5)     ──CSI──> picamera2/libcamera     ─┴─> grab frame
        │
        ▼
  downscale to pose input size (full-res kept for display)
        │
        ▼
  MediaPipe BlazePose x1 (mono 2D, upper-body only — ADR-0015)  ──> 2D normalized landmarks
        │
        ▼
  metrics: image-plane joint angles, sagittal_flexion (torso-frame
           decomposition — ADR-0014)
        │
        ▼
  2-state Kalman filter per angle channel (angle, angular velocity) — ADR-0013
        │
        ├──> runtime/decision_engine  (arm_form_rules, arm_rep_counter, hold_coach, set_coach)
        ├──> runtime/fusion           (timestamped, + real/virtual/fake glove data)
        └──> vision/gui | vision/muscle_gui (gravity-corrected trunk lean computed
             here, for the isometric muscle-activation view only)
```

**Pose model:** MediaPipe BlazePose, one inference per frame, mapping 15 of its 33
landmarks — nose, shoulders, elbows, wrists, hand triplets, and hips (kept as a torso
anchor). Knees, ankles, heels, and foot landmarks are never mapped by any backend —
there is no lower-body path (ADR-0015).

**Metrics and correction:** because a single 2D projection degenerates when a joint's
plane of motion doesn't face the camera, the pipeline layers three corrections rather
than switching to 3D (which was tried and reverted — ADR-0013, see §9):
- a gravity reference calibrated from a 1-second standing pose, fixing "vertical" to
  true vertical instead of image-up;
- automatic azimuth estimation (`vision/view_angle.py`) with an on-screen `VIEW` chip
  telling the athlete how far to turn;
- foreshortening recovery (`vision/foreshorten.py`) reconstructing joint angles in
  2.5D from calibrated limb lengths, blended in only as much as the view needs.

**Filtering:** a 2-state Kalman filter (angle, angular velocity) per channel
(`runtime/fusion/angle_filter.py`) smooths landmark jitter, de-biases ROM, and coasts
up to 300 ms through pose dropouts. `--no-smoothing` disables it for comparison.

**Fusion / glove sources:** `--gloves {real,virtual,fake,off}` selects the IMU source,
all interface-compatible so downstream code never branches on it. `real` is BLE data
from the physical gloves and is the only source that can independently corroborate a
rep; `virtual` derives synthetic IMU samples from the camera-measured forearm
orientation (through the real 20-byte `GlovePacket` codec) for hardware-free testing,
and is explicitly marked non-independent (`SIM` in the UI, `imu_source` in history) so
it can never be miscounted as sensor confirmation.

**Decision engine** (`runtime/decision_engine/`): rule-based, no trained model —
`arm_form_rules.py` (form thresholds), `arm_rep_counter.py` (rep detection),
`hold_coach.py` (isometric hold coaching), `set_coach.py` (PREP → WORKING → DONE_SET
set structure with a readiness-gated countdown). A `readiness.py` verdict — calibrated,
usable view, at least one arm trackable — gates every stage: while it is false, no reps
are counted and nothing is logged, because a rep scored from impossible geometry
corrupts history in a way a missing rep does not (ADR-0014).

**Output:** cue events — `shallow_rom`, `swinging`, `too_fast`, `too_slow`
(`arm_form_rules.py`) — are rendered as on-screen banners/overlays by the GUI
(`vision/gui.py`, `vision/muscle_gui.py`); the engine emits the flag list itself, not
scripted natural-language phrasing. Spoken/audio delivery is planned future work —
see §8.

---

# 8. Android Companion App (`android/`, WS-6/WS-7)

**Current state: no app code committed yet (design stage — README/spec only).** Cues
today are on-screen text only, shown by the desktop app (`vision/coach_app.py` +
`vision/gui.py` / `vision/muscle_gui.py`) — no phone, no audio, no Bluetooth.

**Planned scope (future work, all phases beyond the current build):**
- Receive cue events from the compute host (link — BLE vs. Wi-Fi socket — still an open
  question).
- On-device text-to-speech cue playback routed to Bluetooth headphones, tuned for low
  latency.
- Live screen: current exercise, rep count, last cue.
- Post-set summary: reps, good/flagged reps, key faults.

**Stack (planned):** Kotlin + Jetpack Compose; on-device TTS for cues, ASR + a larger
language model for open-ended conversation later.

**Deferred to Phase 2+ (ADR-0005):** the conversational voice agent ("What did I train
yesterday?"), workout history, a planner, progress dashboards, and cloud sync. The
real-time cue path, once built, is meant to be on-device and rule-generated by design —
the latency-critical half of the voice story, not allowed to depend on an LLM; the
conversational half is a separate concern with its own on-device-vs-cloud placement
decision.

---

# 9. Design Decisions / Trade-offs

The project's ADRs (`docs/adr/`) record the hard-to-reverse calls. The throughline is a
series of scope cuts made under a hard deadline, each one trading fidelity or breadth
for something that ships and is honestly framed:

| ADR | Decision | Why |
|---|---|---|
| **0001** | Camera + pose + fusion run on the Arduino UNO Q | Strongest "edge, no cloud" story; single fusion timeline on one device |
| **0009** | Single USB (UVC) webcam, mono 2D pose — no CSI | The CSI carrier board (ASX00083) needed for any CSI/stereo camera was out of stock; USB bypasses that blocker entirely with zero procurement risk |
| **0011** | UVC pinned as the camera *interface contract* (MJPEG 640×480), source swappable | A plain webcam and a custom ESP32-P4/OV5647 bridge present identically to Linux, so either can be swapped in with no code change — de-risks the demo against either one failing |
| **0012** | Compute host swapped **Arduino UNO Q → Raspberry Pi 5**; CSI added as a second capture backend | The UNO Q board was on order and unavailable before the deadline; the RPi5 + OV5647 was on hand. `sensor_manager`'s BLE central had no UNO-Q-specific code, so the swap cost nothing there — only the camera capture layer needed a CSI wrapper alongside the existing UVC path |
| **0013** | Adopted: Kalman filtering + gravity-referenced "vertical". **Reverted:** switching joint-angle computation to MediaPipe's metric 3D landmarks | 3D landmarks are strictly more accurate geometry, but every decision-engine threshold was calibrated against the 2D projection; changing the basis reclassified correct reps as faults (a 16.9°-baseline "resting arm" angle would trip a 25° swing threshold at just 20° of real drift under 3D). Adopting 3D properly requires re-deriving the metric and every threshold from real angles first — not a flag flip |
| **0014** | Camera azimuth (not height) is what determines accuracy; recovered via one calibration pose + foreshortening correction | Measured error on a true 70° curl showed a front-facing camera at any height loses ~70°, while a side-on camera loses ~2° regardless of height — the original "stand side-on" guidance was unachievable in practice and silently accepted bad geometry when ignored. Fixed with automatic azimuth estimation, a hard readiness gate, and 2.5D angle recovery, bringing worst-case error from ~47° to ≤9° from any viewpoint |

Two decisions remain open/deferred: **ADR-0002** (multi-sensor time-sync handshake —
currently a simpler one-way min-filter offset estimate, not the full proposed scheme)
and **ADR-0004** (the ≤300 ms end-to-end latency budget — proposed and sub-budgeted,
not yet confirmed against real bench measurements; see §10).

---

# 10. Results / Demo

## 10.1 Session walkthrough

```
python -m vision.coach_app --workout arms --gui muscles --gloves real --camera-height below
```

1. **Setup calibration** — athlete stands upright, facing the camera, arms hanging,
   holds for ~1 s. This single pose captures the gravity vector, the square-on
   shoulder width (azimuth zero point), and every limb length (foreshortening
   reference). The app refuses to calibrate from a side-on or arms-raised pose.
2. **Placement feedback** — a `VIEW` chip and on-screen banner report azimuth quality
   (GOOD/MARGINAL/POOR) and tell the athlete how far to turn if needed; any azimuth is
   now usable (not just side-on) thanks to the ADR-0014 correction.
3. **Prep window** — a 10-second, athlete-driven "IN POSITION" → "STARTING SET n"
   sequence, which freezes rather than expiring while the readiness gate is false.
4. **Working set** — reps are counted only for arms the readiness gate certifies as
   trackable; rule-based cues fire on vision-derived rep thresholds (ROM, swing angle,
   tempo — `arm_form_rules.py`); glove data is fused for timeline/corroboration, not
   as a form-rule input.
5. **Post-set summary** — drawn from the same session state shown live: duration,
   sets, total and per-side reps, good-form percentage, average/best ROM per side, and
   form flags ranked by frequency.

Session controls: `r` restart set, `space`/`s` stop/resume, `e` finish (terminal), `c`
recalibrate, `f` fullscreen, `q` quit.

## 10.2 Latency

ADR-0004 proposes an end-to-end (event → cue-displayed) budget of **≤300 ms** for the
current text-cue pipeline, split into sub-budgets: capture ≤40 ms, pose + metrics
≤80 ms, glove BLE ≤60 ms, fusion + decision ≤20 ms, on-screen render ≤100 ms. **These
are design targets, not measured results** — `tools/latency_bench/bench_pose.py`
exists to benchmark the pose sub-budget (SP-1) but no results table has been recorded
back into an ADR yet. Reporting real numbers here would overstate what's been
validated; treat §10.2 as an open item, not a result. A future phone/TTS/Bluetooth leg
(cue → phone → TTS-start over Bluetooth) will need its own sub-budget once voice
delivery is built (see §12) — not measured or scoped yet.

## 10.3 Screenshots

Not captured as part of this document. To produce them, run the command above (or
`--gui panel` for the data-panel view instead of the muscle map) and screenshot the
live window and the finish-triggered summary overlay.

---

# 11. Challenges & Learnings

- **Hardware unavailability drove a compute-host swap mid-build.** The Arduino UNO Q
  was the architecturally-committed host (ADR-0001) but never arrived before the
  deadline; the Raspberry Pi 5 + OV5647 swap (ADR-0012) worked cleanly only because the
  BLE glove-ingest code had never actually depended on UNO-Q-specific behavior — the
  coupling had been conceptual (docstrings), not real.
- **A missing CSI carrier board reshaped the camera story twice.** The ASX00083
  carrier's unavailability first forced mono USB webcam over stereo CSI (ADR-0009),
  then the UVC-as-contract decision (ADR-0011) that made the camera itself a swappable
  detail rather than a fixed dependency.
- **2D pose geometry silently produced impossible numbers before anyone measured it.**
  Session logs showed elbow minima near 0° and shoulder-swing values above 150° across
  most recorded sessions — geometrically impossible for a real curl — because a
  front-ish camera azimuth degenerates the projection and nothing was checking whether
  the numbers made sense before scoring a rep on them. ADR-0014's readiness gate and
  azimuth correction exist directly because of this.
- **A trained-vs-honest tradeoff on 3D pose.** Metric 3D landmarks were free (already
  in MediaPipe's output) and strictly more accurate, but adopting them broke every
  calibrated threshold in the decision engine — a reminder that "more accurate
  geometry" and "correct system behavior" aren't the same claim when downstream logic
  was tuned against the old geometry's biases.
- **A process gap let a syntax error ship undetected.** `vision/coach_app.py`, the
  actual app entry point, had zero test coverage because nothing else imported it,
  letting a broken build pass a 282-test suite. It was only caught by running the app.
  `tests/test_imports.py` now imports every module and asserts the CLI parses.

---

# 12. Future Work

Pulled from `DEVELOPMENT_PLAN.md` §5 (Phases 2–4), read against the current arms-only,
RPi5-hosted state:

**Phase 2 — Multi-exercise + hardened gloves (~3–4 months)**
- Voice/audio cue delivery: on-device TTS for real-time cues, routed to Bluetooth
  headphones via the Android app (WS-7). The current build ships text-only,
  on-screen cues (see §8).
- Add multi-exercise coaching beyond arms (e.g. deadlift, bench press, overhead
  press), each requiring the azimuth/foreshortening/readiness accuracy work validated
  for arms to be redone for a new joint set, not just re-adding old metrics.
- Exercise-recognition classifier (auto-detect which lift is being performed).
- Palm-pressure sensing: add a single-taxel FSR406 to the IMU-only Phase 0/1 glove for
  grip-force/fatigue signal (not present in the current build; see §5.1, §6). Glove v2:
  once added, harden it into a manufacturable form factor, multi-taxel pressure matrix,
  longer battery life, OTA firmware.
- Fatigue prediction from rep velocity, grip-pressure drift, and quality degradation.
- Android: workout history, planner, progress dashboards, exercise tutorials.
- Trained posture-error classifier (Tier 2, ADR-0010) — Random Forest/GBM on
  pose+IMU features, graduating to LSTM/1D-CNN, layered on top of (not replacing) the
  Tier-1 rule-based safety fallback.

**Phase 3 — Extended sensing + cloud (~4–6 months)**
- Optional pluggable sensors (EMG, smart barbell, foot-pressure insoles).
- Cloud sync: accounts, cross-device history, model-update delivery, opt-in telemetry.
- Injury-risk model maturation with longitudinal data.

**Phase 4 — Human Movement Foundation Model (parallel research track)**
- Aggregate multimodal movement data into a foundation model for coaching across
  fitness, rehab, and sports contexts, feeding improved models back into Phases 2–3.

**Also open, independent of phase:** the full ADR-0002 time-sync handshake (current
implementation is a lighter one-way estimate), and closing out ADR-0004's latency
budget with actual bench measurements rather than proposed targets.

---

# 13. Conclusion

AI-Gym-Trainer demonstrates that coaching-grade technique feedback can be built from
commodity, edge-hosted hardware — a mono camera and a BLE glove — without a cloud
round-trip, by leaning on rule-based reasoning where trained models would need data the
project doesn't yet have. The build's real story is a sequence of disciplined,
well-documented scope cuts under a hard deadline: camera hardware that couldn't ship
(CSI stereo) was replaced by hardware that could (mono USB/UVC), a compute host that
didn't arrive (UNO Q) was swapped for one that did (Raspberry Pi 5), and a promising but
threshold-breaking accuracy upgrade (metric 3D pose) was reverted rather than shipped
half-validated. What remains is an arms-focused technique coach with a validated
accuracy story — and a clearly scoped path to breadth (multi-exercise, trained models,
a conversational companion) once that foundation is extended.

---

# 14. References / Appendix

## 14.1 ADR index

| ADR | Title | Status |
|---|---|---|
| [0001](adr/0001-compute-topology.md) | Compute topology: camera + pose + fusion on UNO Q | Accepted (host since amended by 0012) |
| [0002](adr/0002-time-sync.md) | Multi-sensor time synchronization | Proposed |
| [0003](adr/0003-edge-model-runtime.md) | Edge model runtime format | Accepted (TFLite) |
| [0004](adr/0004-latency-budget.md) | End-to-end coaching latency budget | Proposed |
| [0005](adr/0005-voice-agent-placement.md) | Voice agent: on-device vs cloud | Deferred |
| [0006](adr/0006-dual-camera-two-viewpoint.md) | Dual OV5640: two-viewpoint (side + front) | Superseded by 0008 |
| [0007](adr/0007-pose-model.md) | Pose model: MoveNet Lightning (INT8 TFLite) | Accepted |
| [0008](adr/0008-stereo-camera.md) | Stereo camera module (single CSI) | Superseded by 0009 |
| [0009](adr/0009-usb-webcam-mono.md) | Single USB webcam, mono 2D (no CSI/carrier) | Accepted (side-view requirement relaxed by 0014) |
| [0010](adr/0010-posture-error-approach.md) | Posture errors: angle-rules now, ML classifier later | Accepted |
| [0011](adr/0011-uvc-interface-contract.md) | UVC as camera interface contract; source swappable | Accepted |
| [0012](adr/0012-rpi5-csi-host-swap.md) | Compute host swap to Raspberry Pi 5; CSI capture path | Accepted |
| [0013](adr/0013-metric-3d-angles-filtering-virtual-imu.md) | Filtering + gravity reference adopted; metric 3D reverted | Accepted |
| [0014](adr/0014-camera-placement-azimuth-foreshortening.md) | Camera placement: azimuth over height; foreshortening recovery | Accepted |
| [0015](adr/0015-upper-body-only.md) | Upper body (arms) only scope | Accepted |

## 14.2 Repository layout

| Path | Workstream | Contents |
|---|---|---|
| `docs/` | — | Plan, ADRs, latency budget, this document |
| `hardware/` | WS-1 | Glove schematics, sensor layout |
| `firmware/glove/` | WS-2 | Glove firmware: sampling, BLE GATT |
| `firmware/esp32p4/` | WS-2/3 | ESP32-P4 UVC camera bridge firmware (primary + backup) |
| `vision/` | WS-3 | Capture, pose, metrics, decision-engine UI |
| `runtime/` | WS-4 | Sensor manager, fusion, decision engine |
| `ml/` | WS-5 | Datasets, training, model export (Tier 2, not yet on critical path) |
| `android/` | WS-6/7 | Companion app + voice coaching (design stage) |
| `tools/` | WS-9 | Capture rig, time-sync harness, latency bench |
| `data/` | — | Synchronized capture bundles (gitignored) |

## 14.3 Glove bill of materials

| Part | Role | Interface |
|---|---|---|
| ESP32-C3-MINI-1 | MCU + BLE 5.0 | — |
| MPU6050 (GY-521 breakout) | 6-axis IMU | I2C, GPIO4/5, addr `0x68` |
| LiPo battery, 150–300 mAh | Power | — |
| TP4056 | USB-C charge module | — |

## 14.4 Diagrams

| File | Purpose | Title convention |
|---|---|---|
| `presentation/ai_gym_trainer_flow_diagram.html` | Pictorial end-to-end flow | `AI-Gym-Trainer` ✓ |
| `docs/arduino_block_diagram.html` | Hub-and-spoke architecture, publication style | `AI-Gym-Trainer` ✓ |
| `docs/ai_gym_trainer_flow_diagram.html` | Flow diagram (docs copy) | `AI-Gym-Trainer` ✓ |
| `docs/data_io_flow_diagram.html` | Data/software flow | `AI-Gym-Trainer` ✓ |
| `docs/hardware_interfacing_diagram.html` | Sensor/MCU/camera interconnect | `AI-Gym-Trainer` ✓ |
