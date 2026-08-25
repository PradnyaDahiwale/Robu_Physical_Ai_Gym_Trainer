# runtime — AI-Gym-Trainer edge runtime on the UNO Q (WS-4)

The real-time core. Ingests glove BLE streams and vision metrics, fuses them on a common
timeline, runs the arm form/rep decision engine, and emits coaching cues (voice).

## Modules

| Dir | Role |
|---|---|
| `sensor_manager/` | BLE glove ingest (built), packet decode, left/right registry, per-source buffering. Vision-metric ingest still TODO. |
| `fusion/` | Time-align sources onto one timeline; produce a unified per-frame movement state |
| `decision_engine/` | Arm form rules, rep counting, and hold coaching → cue events |

## `sensor_manager` (built)

BLE central for both gloves (`bleak`, background thread + asyncio, `pip install bleak`).
Scans for `GymMind-Glove-*`, connects, subscribes to the notify characteristic, decodes
`GlovePacket`s, and emits `GloveSample`s (role-tagged, host-clock-mapped) onto a plain
`queue.Queue` — no asyncio leaks into callers.

**Left/right identity:** the advertised BLE name (`GymMind-Glove-<GLOVE_ID>`) is only a
pre-connection *hint* — `GloveRegistry` (`registry.py`) pins each physical glove's BLE MAC
address to a role, persists it (`glove_registry.json`), and cross-checks the in-packet
`glove_id` byte once connected, raising `GloveRoleConflict` on disagreement rather than
silently swapping which hand gets coached.

**Clock sync:** the firmware characteristic is notify-only (no write-back), so
`ble_central.py` uses a one-way min-filter offset estimate per glove instead of the full
ADR-0002 handshake — good enough to map onto the host clock for fusion; revisit with
`tools/time_sync` if residual noise is too high.

Tests: `tests/test_sensor_manager.py` (codec + registry logic, no real BLE needed).

## Hackathon-phase design

- **Rule-based first.** No trained models required for the demo — explainable cues from
  thresholds on fused metrics (spine angle, swing, grip stability). Models slot
  in behind the same interface later.
- **Latency-critical hot path** kept simple and measured against the ≤300 ms budget
  (ADR-0004).
- **Time sync** is the make-or-break: see `sensor_manager` and ADR-0002.

## Cue examples (rule-driven)

| Condition | Cue |
|---|---|
| spine_angle_deg > threshold | "Back rounding detected — chest up." |
| max_shoulder_flexion_deg >= swing_threshold_deg | "Swinging — slow down and control the rep." |
| grip_stability < threshold | "Tighten your grip." |
| good rep | "Nice — solid form." |

## Next steps

1. Define the internal message schemas (glove packet ✅, vision metric, fused state, cue).
2. `sensor_manager` ingest ✅ — still need a fake-data replayer for offline dev without real
   gloves, and vision-metric ingest.
3. Implement `fusion` time alignment (consume `SensorManager.samples` + vision metrics).
4. Wire the arm form rules + rep counter (`decision_engine/arm_form_rules.py`,
   `arm_rep_counter.py`) into the fused stream and emit cue events.
