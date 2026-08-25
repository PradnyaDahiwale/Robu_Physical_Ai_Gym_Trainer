# Phase 0 — Foundations & De-risking

Status: Active · Context: Hackathon/demo · Target: ≈3–4 weeks · Owner: TBD

Goal: **prove the riskiest assumptions cheaply, on the real UNO Q, before committing to
custom hardware or the full Phase-1 build.** Every spike below ends in a number or a
yes/no, and feeds the go/no-go review (§7).

The spikes are ordered by risk. **SP-1 (pose latency) is the one that can kill the
architecture** — do it first.

---

## Spike index

| ID | Spike | Answers | Blocks | Est. |
|---|---|---|---|---|
| SP-1 | Pose latency benchmark on UNO Q | Can we run MoveNet Lightning on 2 views within budget? | whole vision pipeline, ADR-0001/0007 | 3–4 d |
| SP-2 | USB webcam bring-up | Does a USB webcam enumerate + stream on the UNO Q? | SP-1 (real frames), capture rig | 1–2 d |
| SP-3 | Glove sensor + BLE bench | IMU/pressure sample rate, BLE throughput/jitter to UNO Q | fusion, firmware | 3 d |
| SP-4 | Time-sync proof | Can we align camera + glove clocks to ≤10 ms? | fusion (ADR-0002) | 2 d |
| SP-5 | Voice cue latency | Real BLE-audio TTS latency; does it fit the ≤100 ms sub-budget? | ADR-0004 budget | 2 d |
| SP-6 | Synchronized capture rig | Record dual-view + glove bundles for labeling | all of Phase 1 ML | 2–3 d |
| SP-7 | Pilot dataset | 3–5 subjects, good + bad squats, synchronized | ML baselines | 2 d |

SP-1 and SP-3 are independent — run them in parallel if two people are available.
SP-2 feeds real frames into SP-1 but SP-1 can start on canned video.

---

## SP-1 — Pose latency benchmark on the UNO Q  ⭐ #1 risk

**Question:** On the QRB2210 (4× A53 + Adreno, no NPU), what is MoveNet Lightning INT8
latency? The demo path is **mono (one inference/frame)** — ADR-0009 — so this should pass
comfortably; the 2-inference config is measured too, for the deferred stereo upgrade
(ADR-0008).

**Method:** run `tools/latency_bench/bench_pose.py` (in this repo) on the UNO Q itself.
It measures per-inference latency (p50/p90/p99) across four configs. **Run it for BOTH
MoveNet Lightning and MediaPipe Pose Lite** (PRIOR_ART.md / ADR-0007) and pick on measured
latency + landmark quality — don't assume MoveNet.

1. CPU, 1 img (← the demo path, mono)
2. CPU, stereo L+R (deferred stereo upgrade)
3. Adreno GPU delegate, 1 img
4. Adreno GPU delegate, stereo L+R

**Deliverable:** a results table pasted into ADR-0007, and a picked latency lever:
- If CPU 1-img p90 ≤ 80 ms → ship simplest (CPU, mono, every frame). Expected outcome.
- Else → GPU delegate, or drop to 15 fps, or a lighter model.
- (Stereo columns only matter if/when the ADR-0008 upgrade is revived.)

**Exit criteria:** a chosen config with measured p90 ≤ 80 ms for the mono pose path.

---

## SP-2 — USB webcam bring-up on the UNO Q

**Question:** Does a USB (UVC) webcam (ADR-0009) enumerate on the UNO Q over USB and stream at
a usable FPS at pose input size? (No CSI/carrier — the ASX00083 carrier is out of stock.)

**Method:**
- Plug the webcam into the UNO Q's USB; confirm `uvcvideo` binds and `/dev/video*` appears.
- `v4l2-ctl --list-formats-ext` to see supported modes/FPS.
- Run `tools/capture_rig/probe_cameras.py` to measure sustained FPS at pose input size
  (~192–256 px). Sanity-check the image is usable for pose (lighting, framing).

**Exit criteria:** webcam stream sustained ≥15 fps (goal 30) at pose resolution, usable image
quality for pose. **Fallback:** if the webcam won't run on the UNO Q image, run vision on a
laptop and stream cue events to the UNO Q (ADR-0009) — still passes the sprint's always-green
slice.

---

## SP-3 — Glove sensor + BLE bench

**Question:** What IMU + pressure sample rate can we sustain, and what BLE throughput/jitter
do we get streaming to the UNO Q?

**Method:**
- Wire an MPU6050 (6-axis IMU) + one FSR406 pressure sensor to the ESP32-C3-MINI-1.
- Firmware: sample at 100 Hz, pack the draft packet (`firmware/glove/README.md`), notify over
  a custom GATT characteristic with a monotonic `timestamp_us` + rolling `seq`.
- On the UNO Q, subscribe and log arrival time, `seq` gaps (drops), and inter-packet jitter.

**Exit criteria:** ≥100 Hz effective IMU stream to the UNO Q with <5% packet loss and bounded
jitter; numbers recorded for the latency budget (ADR-0004 BLE term).

---

## SP-4 — Time-sync proof

**Question:** Can we align the glove clock and the UNO Q camera timeline to **≤10 ms**
(ADR-0002)?

**Method:**
- Implement the clock-offset handshake from ADR-0002 (exchange timestamps on connect, estimate
  offset + drift).
- Ground truth: a shared physical event visible to both modalities — e.g. **tap the glove
  hard in front of the cameras**; the accel spike and the visual motion should land in the
  same time bin after alignment.
- `tools/time_sync/` reports residual offset on a recorded bundle.

**Exit criteria:** residual sync error ≤10 ms on the tap test.

---

## SP-5 — Voice cue latency

**Question:** What is the real event→voice-cue latency over Bluetooth audio, and is the
≤100 ms TTS-start sub-budget (ADR-0004) achievable? Voice is the only cue channel (no
haptic) — this number is load-bearing, not a fallback measurement.

**Method:**
- Minimal path: runtime emits a cue → phone → on-device TTS → Bluetooth headphones. Measure
  wall-clock from cue emit to audible onset (mic + scope, or timestamped audio capture).
- Keep the safety-critical cue (e.g. back rounding) first in the queue so it's spoken before
  lower-priority cues, minimizing its effective latency even if the channel is shared.

**Exit criteria:** measured event→voice-cue latency; confirms whether the ≤100 ms sub-budget
holds or the end-to-end ≤300 ms budget (ADR-0004) needs a different sub-budget split.

---

## SP-6 — Synchronized capture rig

**Question:** Can we record synchronized **dual-view video + both gloves** into the bundle
format (`tools/README.md`) for labeling?

**Method:** build `tools/capture_rig/` on top of SP-2 (cameras) + SP-3 (gloves) + SP-4 (sync).
Writes `video_side.mp4`, `video_front.mp4`, per-frame timestamps, `glove_*.jsonl`, `meta.json`.

**Exit criteria:** one clean recorded bundle that `tools/time_sync/` validates.

---

## SP-7 — Pilot dataset

**Question:** Do we have enough real data to seed rep-segmentation + a first squat-quality
signal, and is our labeling schema workable?

**Method:** record **3–5 subjects** (varied height/build) doing squats — both good form and
**intentionally bad** (rounded back, shallow depth, knees caving). Label per `ml/README.md`
taxonomy.

**Exit criteria:** ≥3 subjects captured + labeled; labeling schema confirmed or revised.

---

## Cross-cutting: what "usable" means (numbers to hit)

| Quantity | Phase-0 target | Source |
|---|---|---|
| Pose latency (effective path, p90) | ≤80 ms | ADR-0004 |
| Camera FPS | ≥15 (goal 30) | SP-2 |
| IMU stream rate to UNO Q | ≥100 Hz | SP-3 |
| BLE packet loss | <5% | SP-3 |
| Time-sync residual | ≤10 ms | ADR-0002 |
| End-to-end event→cue | ≤300 ms | ADR-0004 |

---

## Go / No-Go review (end of Phase 0)

**GO into Phase 1** if all hold:
1. A pose config hits p90 ≤ 80 ms for the mono pose path (one inference/frame — ADR-0009).
2. The USB webcam streams ≥15 fps on the UNO Q (or on the laptop fallback).
3. Gloves stream ≥100 Hz over BLE with acceptable loss/jitter.
4. Time-sync ≤10 ms demonstrated.
5. End-to-end event→cue path measured and plausibly ≤300 ms (or a clear plan to get there —
   voice is the only cue channel, so this budget must hold on its own).
6. One synchronized capture bundle recorded + validated.

**Escalation paths if a criterion fails:**
- Pose too slow even alternating → move pose to the phone (revisit ADR-0001).
- Cameras can't co-attach → single side camera for the demo (front metrics deferred).
- BLE too lossy → lower rate + rely more on vision; glove becomes secondary.
- Voice latency too high → tighten the TTS/audio pipeline or re-split the ≤300 ms budget;
  voice remains the only cue channel (no haptic fallback).

Record the review outcome + all measured numbers back into the relevant ADRs.

---

## Deliverables checklist

- [ ] SP-1 results table in ADR-0007; chosen latency lever
- [ ] SP-2 attach method + FPS documented
- [ ] SP-3 BLE bench numbers
- [ ] SP-4 time-sync residual on tap test
- [ ] SP-5 voice latency numbers vs. the ≤100 ms sub-budget
- [ ] SP-6 one validated capture bundle
- [ ] SP-7 ≥3 labeled subjects
- [ ] Go/No-Go review held; outcome recorded
