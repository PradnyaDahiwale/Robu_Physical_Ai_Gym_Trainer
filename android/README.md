# android — Companion app + voice coaching (WS-6 / WS-7)

The user-facing companion. In the hackathon phase its job is small but essential: **play
real-time voice cues over Bluetooth** and show a live rep count + post-set summary.

## Hackathon-phase scope

- Receive cue events from the UNO Q runtime (BLE or WiFi/socket — confirm link).
- **Text-to-speech** cue playback routed to Bluetooth headphones, low latency.
- Live screen: current exercise, rep count, last cue.
- Post-set summary: reps, good/flagged reps, key faults.

## Deferred to Phase 2+

Conversational voice agent ("what did I train yesterday?"), workout history, planner,
progress dashboards, tutorials, cloud sync.

## Stack

- Kotlin + Jetpack Compose.
- On-device TTS for cues (latency); ASR + larger LLM for conversation come later (ADR-0005).

## Open questions

- Runtime → phone link (BLE vs socket over WiFi).
- Voice-agent model placement: on-device vs cloud (ADR-0005, deferred).

## Next steps

1. Decide the runtime→phone transport.
2. Minimal Compose app: connect, receive cue events, TTS to Bluetooth.
3. Live rep-count screen + set summary.
