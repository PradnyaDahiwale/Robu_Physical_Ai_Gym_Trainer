# ADR-0004 — End-to-end coaching latency budget

- **Status:** Proposed (2026-08-05)

## Context

"Real-time coaching" is a latency claim. A corrective cue ("back rounding") is only useful if
it lands while the user is still in or near the faulty position. We need a hard budget, split
per layer, and measured (not estimated).

## Decision (proposed)

**End-to-end budget: ≤300 ms** from the physical event to the start of the voice cue, for
corrective cues.

Proposed per-layer sub-budgets (tune with `tools/latency_bench`):

| Layer | Budget |
|---|---|
| Camera capture + frame delivery | ≤40 ms |
| Pose inference + metric derivation | ≤80 ms |
| Glove BLE (sample → runtime) | ≤60 ms |
| Fusion + decision engine | ≤20 ms |
| Cue → phone → TTS start over Bluetooth | ≤100 ms |

Sum ≈ 300 ms; the BLE-audio TTS path is the biggest and least controllable term.

## Consequences

- Each workstream owns its sub-budget and must measure it.
- Bluetooth audio latency may dominate and is the biggest unmitigated risk in this budget —
  no haptic fallback channel (decision: no haptic motor on the glove). If TTS-start latency
  blows the budget, the fix is tightening the audio/TTS pipeline or re-splitting the budget,
  not adding a second cue channel.
- `tools/latency_bench` is required to validate the whole chain once the cue path exists.

## Open

Confirm the number against real Bluetooth audio latency measured in Phase 0/1; adjust if TTS
start alone blows the budget.
