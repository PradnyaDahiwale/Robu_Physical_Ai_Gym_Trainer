# ADR-0005 — Voice agent: on-device vs cloud

- **Status:** Deferred (2026-08-05)

## Context

The conversational companion ("What did I train yesterday?", "Teach me Romanian Deadlift.")
needs ASR + an LLM + TTS. Placement (on-device vs cloud) affects privacy, latency, and cost.

## Decision

**Deferred to Phase 2.** The hackathon demo does **not** need the conversational agent — only
one-way real-time voice **cues**, which use on-device TTS with rule-generated text (no LLM).

## Direction when revisited

- **Real-time cues:** always on-device (rules → TTS). Non-negotiable for latency (ADR-0004).
- **Conversational Q&A:** likely a larger model. On-device preserves the privacy/edge story;
  cloud is easier and more capable. Decide with real requirements in Phase 2.

## Consequences

Keeps Phase-1 scope small: `android/` ships TTS-only for cues; no ASR/LLM dependency yet.
