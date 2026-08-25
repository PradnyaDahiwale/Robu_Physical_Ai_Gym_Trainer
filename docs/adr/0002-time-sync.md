# ADR-0002 — Multi-sensor time synchronization

- **Status:** Proposed (2026-08-05)

## Context

Fusion combines vision metrics (from the UNO Q camera pipeline) with two gloves' BLE streams.
Each source has its own clock; BLE adds variable latency. Without a shared timeline, fused
state is wrong and coaching cues fire at the wrong moment. Retrofitting sync is expensive, so
design it now.

## Decision (proposed)

- Every sensor packet and vision metric carries a **source-local monotonic timestamp**
  (`timestamp_us`).
- On connect, the runtime performs a **clock-offset handshake** with each glove (exchange
  timestamps, estimate offset + a simple drift term), mapping every source onto the UNO Q
  reference clock.
- The `fusion` module aligns sources into fixed time bins on the reference clock; late/dropped
  packets are detected via the rolling `seq` field and interpolated or skipped.
- `tools/time_sync` validates alignment on recorded bundles and reports residual offset/drift.

## Consequences

- Adds a handshake + per-source offset tracking to `sensor_manager`.
- Requires the glove firmware to expose its monotonic clock (already in the packet sketch).
- Enables trustworthy fusion and correct cue timing; testable offline via captured bundles.

## Open

- Acceptable residual sync error (propose ≤10 ms for the demo) — validate against the latency
  budget in ADR-0004.
