# SPRINT — GymMind AI demo · Aug 8 → Aug 20, 2026

**12 days. Target: full multi-sensor squat coaching demo** (USB webcam + smart gloves +
fusion + voice) on the UNO Q. Chosen scope: **Full multi-sensor (risky)** — this doc exists
to make that choice survivable.

> **Reality check.** The original plan sized Phase 0 at 3–4 weeks and Phase 1 at 8–12 weeks.
> We are compressing ~4 months into 12 days by: cutting to squats-only, rule-based (no trained
> models), off-the-shelf glove hardware, minimal firmware, and running the two hardware tracks
> **in parallel**. This only works with the discipline below.

---

## The one rule that saves the demo: the always-green fallback

By **end of Day 6 (Aug 13)** we must have a **demo-safe slice** that works end to end:
**cameras → pose → rule cues → voice**, gloves NOT required. Tag it, freeze it, keep a copy
that always runs.

Everything glove/fusion related is layered *on top* after that. If the glove track slips, we
demo the always-green slice + show gloves as "in integration." **We never bet the whole demo
on the riskiest component landing on Day 12.**

This is how we take the risky scope without a shaky demo.

---

## Tracks (run in parallel — needs ≥2 people; ideally 3)

- **Track V (vision+voice)** — owns the always-green slice. Highest priority.
- **Track G (glove+BLE)** — owns the risky differentiator, developed alongside.
- **Track I (integration/fusion)** — joins the two once both stream to the UNO Q.

If solo: do Track V to green (Days 1–6) before touching Track G at all.

---

## Day-by-day

### Day 1 — Sat Aug 8 · Hardware triage (do NOT skip)
The single most likely way to lose this sprint is hardware bring-up eating all 12 days.
Front-load every unknown.
- **V (BLOCKER):** Get a **USB (UVC) webcam** streaming on the UNO Q (ADR-0009 — the CSI
  socket is on the ASX00083 carrier, which is out of stock; USB bypasses it). Run
  `tools/capture_rig/probe_cameras.py --list` and confirm `/dev/video*`. In parallel, set up
  the **laptop+webcam** dev environment so vision code progresses even if UNO Q bring-up stalls.
- **V:** Download MoveNet Lightning INT8; run `bench_pose.py --no-gpu` on the UNO Q (SP-1).
  Mono = one inference/frame, so this should pass comfortably. **Get the number today.**
- **G:** Inventory glove hardware. Get the BLE MCU dev board + IMU talking over serial. Order
  nothing that can't arrive by Day 3.
- **CHECKPOINT:** Does the USB webcam enumerate + stream on the UNO Q? Is SP-1 latency OK? →
  if the webcam misbehaves on the UNO Q image, **run vision on a laptop** and stream cue
  events to the UNO Q (ADR-0009 fallback; revisit ADR-0001).

### Day 2 — Sun Aug 9 · 2D pose plumbing
- **V:** Grab frames, downscale to pose input; run MoveNet Lightning per frame; live 2D
  keypoints overlay. No calibration/rectification needed (mono).
- **G:** IMU sampling at 100 Hz; add pressure sensor read. Start the BLE GATT stream skeleton.

### Day 3 — Mon Aug 10 · Squat metrics + BLE link
- **V:** 2D squat metrics from keypoints: depth (hip vs knee) + spine-angle proxy
  (shoulder–hip–vertical) + torso lean; knee valgus low-confidence from the side. Print live
  values; eyeball against real squats.
- **G:** Glove streaming packets to the UNO Q over BLE; log arrival/jitter/drops (SP-3).
- **HW cutoff:** any hardware not working by end of Day 3 gets a fallback decision — no more
  open-ended debugging.

### Day 4 — Tue Aug 11 · Rep detection + cue rules
- **V:** Squat rep state machine (standing → descent → bottom → ascent → rep++). Rule-based
  cue logic in `runtime/decision_engine` (thresholds → cue events).
- **G:** Grip-stability + wrist-orientation metric from IMU/pressure.

### Day 5 — Wed Aug 12 · Voice out
- **V:** Cue event → phone/UNO Q TTS → Bluetooth headphones (SP-5). Measure real latency; keep
  the top-priority safety cue first in the queue so it speaks first.
- **V:** Minimal live screen: rep count + last cue.
- **G:** Grip/symmetry metric streaming into the runtime end to end.

### Day 6 — Thu Aug 13 · 🟢 ALWAYS-GREEN MILESTONE
- **Integrate Track V end to end: cameras → pose → metrics → rep count → rule cues → voice.**
- **Do a real squat set and get correct, timely voice coaching without a screen.**
- **Tag `demo-safe-v1` and freeze a runnable copy.** This is the demo floor. Everything after
  is upside.
- If not green today: **stop adding features, spend Day 7 finishing this**, cut gloves.

### Day 7 — Fri Aug 14 · Time-sync + start fusion
- **I:** Time-sync handshake (SP-4); validate ≤10 ms with the glove-tap test.
- **I:** `sensor_manager` ingests both vision metrics + glove stream on one timeline.

### Day 8 — Sat Aug 15 · Fusion + glove-informed cues
- **I:** `fusion` produces unified per-frame state (vision + glove).
- **I:** Add glove-based cues (grip slip, wrist instability) to the decision engine.
- **CHECKPOINT:** is fused multi-sensor coaching working? If shaky → the demo leans on
  always-green + gloves shown as a live data readout, not driving cues.

### Day 9 — Sun Aug 16 · Harden the multi-sensor path
- Full pipeline reliability: reconnects, camera/glove dropout handling, no crashes over a
  10-minute session. Tune cue thresholds against real squats.

### Day 10 — Mon Aug 17 · 🟢 MULTI-SENSOR MILESTONE + demo script
- Target: full slice (cameras + gloves + fusion + voice) working for a squat set.
- Write the **demo script**: exact setup, camera placement, what to say, the 3–4 cues to
  trigger on purpose (good depth, back rounding, knees caving, grip slip).
- Tag `demo-multisensor-v1`.

### Day 11 — Tue Aug 18 · Dress rehearsal + failure drills
- Run the demo start-to-finish ≥3 times, cold. Time it. Fix whatever breaks.
- **Failure drills:** rehearse the fallback — if a glove won't connect mid-demo, how do you
  gracefully drop to the always-green slice on stage?
- Prepare a **backup recording** of a clean successful run (insurance against live failure).

### Day 12 — Wed Aug 19 · Freeze + buffer
- Code freeze morning. Only bug fixes. Final rehearsal.
- Charge everything, pack cables/spares, set up the physical rig, confirm the space.
- **Aug 20 = demo day.** (Slack built in: real work ends Day 12, demo is Day 13.)

---

## Ruthless cut list (already cut for 12 days)

Out of scope, no debate: multi-exercise (squat only), trained ML models (rules only),
conversational voice agent (one-way cues only), Android history/planner/dashboards, cloud
sync, custom glove PCB (dev-board/off-the-shelf only), OTA, fatigue/injury *models* (simple
rule heuristics at most).

## Standing fallback triggers

| If, by… | …this isn't working | Then |
|---|---|---|
| Day 1 | USB webcam won't stream on UNO Q | Run vision on laptop+webcam, stream cues to UNO Q (ADR-0009); UNO Q vision = stretch |
| Day 3 | Glove BLE not streaming | Gloves become a live sensor readout, not a cue driver |
| Day 6 | Always-green slice not done | Freeze scope, finish it Day 7, cut gloves entirely |
| Day 8 | Fusion shaky | Demo always-green + gloves shown separately |
| Day 11 | Live run unreliable | Lead with backup recording, narrate live as support |

## Daily discipline

- 15-min standup each morning: yesterday / today / blockers / fallback status.
- End each day by answering one question: **"Is the always-green slice still green?"**
- No new dependencies after Day 6. No new features after Day 10.

---

## What "done" looks like on Aug 20

A person walks up, does a set of squats in front of the webcam wearing the gloves, and
GymMind AI coaches them out loud in real time — "nice depth," "back rounding, chest up,"
"push your knees out," "tighten your grip" — with the safety-critical cue spoken first,
and a screen showing the rep count. If gloves misbehave, the same demo runs camera-only
without the audience knowing it was a fallback.
