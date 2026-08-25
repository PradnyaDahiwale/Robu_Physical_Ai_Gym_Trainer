# AI-Gym-Trainer

> **Your personal strength coach — on the edge, in real time, no cloud required.**

An **edge-first physical AI platform** built on the **Arduino UNO Q (Qualcomm Dragonwing)** that fuses camera-based pose analysis with custom smart-glove IMU + grip sensing to deliver sub-300 ms corrective coaching during every rep — spoken aloud, right as you lift.

The entire AI pipeline — pose inference, sensor fusion, rep counting, form scoring, and voice coaching — runs locally on the UNO Q. No cloud. No server. No latency cliff. Just a board the size of your hand, coaching you rep by rep.

---

## The Problem

Most people who strength-train alone develop bad form silently. A personal trainer costs $80–$150/hour. Cloud-based AI apps introduce latency too high for in-rep correction and require a data connection at the gym. Wearable-only solutions miss posture. Camera-only solutions miss grip and force.

**We built all three in one device — powered by an Arduino UNO Q, running entirely on the edge.**

---

## Live Demo

![AI-Gym-Trainer UI in action](docs/images/ui_flow.gif)

```
[Rep 4] Elbow: 68° | Shoulder lean: 12°  ROM: FULL
  COACH: "Shallow — go lower next rep."

[Rep 5] Elbow: 42° | Shoulder lean: 31°  ROM: FULL  SWING: DETECTED
  COACH: "You're swinging. Control the lift."

[Rep 6] Tempo: 0.9 s — too fast
  COACH: "Slow down. 2 seconds up, 2 down."
```

---

## Key Features

| Feature | Detail |
|---|---|
| **Real-time pose estimation** | MediaPipe BlazePose (33 keypoints) @ 30 fps from any USB webcam |
| **Smart-glove IMU streaming** | Dual ESP32-C3 gloves — 100 Hz accel/gyro + palm pressure over BLE 5.0 |
| **Multi-sensor time fusion** | Vision frames and glove packets time-aligned onto a common timeline |
| **Rep counting state machine** | Per-side elbow-angle FSM; ROM/tempo/duration gated for accuracy |
| **Form error detection** | Shallow ROM, swinging (shoulder compensation), too fast/slow — all flagged mid-rep |
| **Sub-300 ms end-to-end latency** | Pose inference + fusion + decision + voice cue pipeline stays under 300 ms |
| **Voice coaching** | Non-blocking TTS over Bluetooth headphones; never delays the next rep |
| **Foreshortening recovery** | Calibrated 2.5D angle estimation — accurate even when camera is off-axis |
| **Kalman-filtered joint angles** | 2-state Kalman per channel; coasts through up to 300 ms of keypoint dropout |
| **Android companion app** | Live rep counter + set summary + cue playback (Kotlin / Jetpack Compose) |
| **Fully offline** | No cloud, no subscription, no latency cliff — runs on any laptop or edge device |

---

## Powered by Arduino UNO Q (Qualcomm Dragonwing)

The **Arduino UNO Q** is the central brain of AI-Gym-Trainer. This Qualcomm-silicon dev board in a familiar Arduino form factor brings serious edge-AI compute to a device you can hold in your palm.

| Capability | What AI-Gym-Trainer uses it for |
|---|---|
| **Edge AI inference** | Runs TFLite INT8 MediaPipe BlazePose at 30 fps — no GPU server required |
| **BLE 5.0 host** | Receives 100 Hz IMU + grip packets from both smart gloves simultaneously |
| **USB host (UVC)** | Ingests 1280×720 MJPEG stream directly from the webcam |
| **Real-time fusion** | Runs the full sensor-fusion + decision-engine pipeline in Python on-board |
| **WiFi** | Streams cue events to the Android companion app over local network |
| **Voice output** | Drives Bluetooth TTS speaker — sub-300 ms from rep-error detection to spoken cue |

> The UNO Q is what makes "edge AI personal trainer" possible — it replaces a laptop, a cloud subscription, and a gym membership in one compact board.

---

## Architecture

```
  USB Webcam                BLE Smart Gloves (×2)
  1280×720 MJPEG            ESP32-C3 + MPU6050 + FSR
       │                         │
       │         ┌───────────────────────────────────┐
       │         │      Arduino UNO Q                │
       │         │      (Qualcomm Dragonwing)         │
       ▼         │                   ▼               │
  ┌─────────────────┐    ┌───────────────────┐       │
  │  MediaPipe      │    │  sensor_manager/  │       │
  │  BlazePose      │    │  BLE central +    │       │
  │  33 keypoints   │    │  packet decoder   │       │
  └────────┬────────┘    └────────┬──────────┘       │
           │                      │                   │
           ▼                      ▼                   │
  ┌──────────────────────────────────────────┐        │
  │              runtime / fusion            │        │
  │  Kalman filter ─▶ time-align ─▶ FusedFrame        │
  │  (vision metrics + glove state per frame)│        │
  └──────────────────────┬───────────────────┘        │
                         │                            │
                         ▼                            │
  ┌──────────────────────────────────────────┐        │
  │           decision_engine /              │        │
  │  arm_rep_counter  │  arm_form_rules      │        │
  │  hold_coach       │  set_coach           │        │
  └──────────┬───────────────────┬───────────┘        │
             │                   │          └─────────┘
             ▼                   ▼
       Voice cue (TTS)     Android app (WiFi)
       Bluetooth speaker   Live rep display
```

---

## Hardware Stack

| Component | Role |
|---|---|
| **Arduino UNO Q (Qualcomm Dragonwing)** | **Central edge compute — AI inference, BLE host, USB host, WiFi, voice output** |
| USB UVC webcam (1280×720) | Camera input — no proprietary driver required |
| Smart Glove ×2 (left/right) | Custom PCB: ESP32-C3-MINI-1 + MPU6050 IMU + FSR406 palm pressure |
| ESP32-P4 UVC Bridge | OV5647 5MP CSI camera → USB UVC (high-res mode) |
| Bluetooth headphones / speaker | Real-time voice cue output |
| Android phone | Companion app — rep count, set summary, cue log |

### Smart Glove — Bill of Materials

| Part | Spec |
|---|---|
| MCU | ESP32-C3-MINI-1 (RISC-V, BLE 5.0) |
| IMU | MPU6050 — 6-axis accel/gyro, I2C @ 100 Hz |
| Pressure | FSR406 — palm-center force-sensitive resistor |
| BLE packet | 20-byte wire format: timestamp · accel[3] · gyro[3] · pressure · glove_id · seq |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Edge compute** | **Arduino UNO Q (Qualcomm Dragonwing) — runs the full AI pipeline** |
| Pose estimation | MediaPipe BlazePose (TFLite INT8) |
| Vision capture | OpenCV 4.11 — UVC MJPEG |
| Sensor fusion | Custom time-alignment + Kalman filter (Python) |
| BLE host | Bleak async BLE central |
| Voice | pyttsx3 (espeak fallback) — non-blocking background thread |
| Glove firmware | Arduino-ESP32 / ESP-IDF on ESP32-C3 |
| Camera bridge | ESP32-P4 — OV5647 MIPI CSI → USB UVC / H.264 RTSP |
| Android app | Kotlin + Jetpack Compose |
| ML pipeline | TFLite export stub — Random Forest / LSTM Tier 2 (post-demo) |

---

## Repository Layout

| Path | Workstream | Contents |
|---|---|---|
| `vision/` | WS-3 | Webcam capture, BlazePose, metrics, Kalman, GUI, muscle map |
| `runtime/` | WS-4 | BLE sensor manager, time-sync fusion, rep counter, form rules, voice, logger |
| `firmware/glove/` | WS-2 | ESP32-C3 GATT firmware — sampling loop + 20-byte wire codec |
| `firmware/esp32p4/` | WS-2b | ESP32-P4 UVC bridge — OV5647 ISP + H.264 encoder |
| `android/` | WS-6/7 | Companion app (Kotlin/Compose) — rep display + TTS playback |
| `ml/` | WS-5 | Dataset scripts, training stubs, TFLite export |
| `tools/` | WS-9 | Synchronized capture rig, time-sync validator, latency bench |
| `hardware/` | WS-1 | Glove schematics, BOM, enclosure drawings |
| `tests/` | — | Unit tests: sensor manager, rep counter, fusion, form rules |
| `docs/` | — | Development plan, sprint log, ADRs 0001–0014, prior-art survey |
| `presentation/` | — | Architecture diagrams, slide assets |

---

## Quick Start

### 1 — Camera-only mode (no gloves required)

```bash
cd vision
pip install -r requirements.txt
python coach_app.py
```

Stand in front of the camera, perform bicep curls.  
Voice cues begin automatically after calibration (stand upright, press **C**).

### 2 — Full multi-sensor mode (gloves + camera)

```bash
# Flash each glove (PlatformIO)
cd firmware/glove
pio run --target upload

# Start the runtime (BLE + vision + fusion + voice)
cd runtime
pip install -r requirements.txt
python -m runtime.main
```

Gloves advertise as `GymMind-Glove-0` and `GymMind-Glove-1`.  
BLE auto-discovery pairs both sides; identity is pinned by MAC address.

### 3 — Keyboard controls during session

| Key | Action |
|---|---|
| `C` | Calibrate — stand upright, facing camera |
| `M` | Toggle muscle-map / video overlay view |
| `R` | Reset rep counter |
| `Q` | Quit + save session log |

---

## Latency Budget

| Stage | Budget | Typical |
|---|---|---|
| Webcam capture (MJPEG decode) | 10 ms | 5 ms |
| MediaPipe BlazePose inference | 80 ms | 65 ms |
| Metrics + Kalman filter | 5 ms | 2 ms |
| BLE glove packet arrival | 10 ms | 8 ms |
| Sensor fusion (time-align) | 5 ms | 3 ms |
| Decision engine + cue generation | 5 ms | 2 ms |
| TTS dispatch (non-blocking) | async | async |
| **End-to-end** | **≤ 300 ms** | **~85 ms** |

---

## Form Detection Rules

| Rule | Trigger | Cue |
|---|---|---|
| Shallow ROM | Elbow flexion < 70° at peak | "Go lower — full range" |
| Swinging | Shoulder flexion > 25° during curl | "You're swinging. Control the lift." |
| Too fast | Concentric phase < 1.2 s | "Slow down. 2 seconds up." |
| Too slow | Rep duration > 5.0 s | "Keep moving — don't pause." |
| Back rounding | Spine-angle proxy > threshold | "Chest up. Shoulders back." |
| Weak grip | Palm pressure drop during hold | "Tighten your grip." |

---

## Roadmap

- [x] Real-time 2D pose estimation (MediaPipe BlazePose)
- [x] Arm rep counter with ROM/tempo gating
- [x] Form rules engine (shallow ROM, swinging, tempo)
- [x] Kalman-filtered joint angles + dropout coasting
- [x] BLE glove firmware (ESP32-C3, MPU6050, FSR)
- [x] Multi-sensor time-sync fusion
- [x] Voice coaching (TTS, non-blocking)
- [x] Session JSON logging
- [x] Foreshortening recovery (calibrated 2.5D)
- [x] ESP32-P4 UVC camera bridge
- [ ] Android companion app (Kotlin/Compose) — in progress
- [ ] Trained ML classifier (Random Forest on pose + IMU features)
- [ ] LSTM rep segmentation
- [ ] Multi-exercise support (squat, deadlift, OHP)
- [ ] Fatigue / injury-risk model
- [ ] Custom glove PCB + multi-taxel pressure array

## Future Add-ons

### Biometric Sensing on the Gloves

The smart-glove platform is designed to be extensible. Planned sensor upgrades that will be integrated directly into the glove hardware:

| Sensor | Metric | Coaching Use |
|---|---|---|
| **Pulse oximeter (MAX30102)** | Heart rate (BPM) | Detect cardio fatigue mid-set; warn when HR exceeds safe zone for the user's age/fitness profile |
| **SpO2 sensor (MAX30102)** | Blood oxygen saturation (%) | Monitor oxygen recovery between sets; flag inadequate rest before the next set begins |

**Why on the glove?**  
The wrist / palm is one of the best peripheral sites for photoplethysmography (PPG) — high skin perfusion, minimal motion artifact during the grip phase, and no extra wearable required. The MAX30102 is I2C-compatible and slots directly onto the existing ESP32-C3 I2C bus alongside the MPU6050.

**What it unlocks:**
- Personalised rest-period coaching ("Your HR is still at 148 — wait 30 more seconds")
- Fatigue-aware rep targets ("You've hit 90% max HR — consider dropping weight")
- Post-workout recovery scoring combining HR, SpO2, and rep-quality degradation trends

---

## Architecture Decision Records

All major design decisions are documented in `docs/`:

| ADR | Decision |
|---|---|
| ADR-0001 | Arduino UNO Q as edge compute host — AI inference + BLE + USB + WiFi on one board |
| ADR-0004 | ≤300 ms end-to-end latency budget |
| ADR-0007 | MediaPipe BlazePose over MoveNet Lightning |
| ADR-0009 | Single USB webcam, mono 2D |
| ADR-0010 | Angle-rules for Tier 1; ML classifier for Tier 2 |
| ADR-0012 | Edge compute host + OV5647 CSI as primary capture path |
| ADR-0013 | Kalman filtering + gravity reference (3D approach tried and reverted) |
| ADR-0014 | Camera azimuth critical; height nearly free; foreshortening recovery |

---

## Why This Is Different

| Approach | Latency | Offline | Multi-sensor | Form Detail |
|---|---|---|---|---|
| Personal trainer | Human | Yes | Eyes only | High |
| Cloud AI app | 500 ms+ | No | Camera only | Medium |
| Fitness wearable | 50 ms | Yes | IMU only | Low |
| **AI-Gym-Trainer on UNO Q** | **< 300 ms** | **Yes** | **Camera + IMU + grip** | **High** |

---

## Authors

| Name | Role |
|---|---|
| **Suyog Buradkar** | Hardware, firmware, edge runtime, sensor fusion |
| **Pradnya Dahiwale** | Vision pipeline, ML, Android companion app |

---

## License

MIT
