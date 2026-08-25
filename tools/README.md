# tools — Integration & systems tooling (WS-9)

Cross-cutting tooling that makes the rest buildable and measurable.

| Dir | Role |
|---|---|
| `capture_rig/` | Record **synchronized** camera + glove(s) bundles for labeling/training |
| `time_sync/` | Verify camera / glove / derived-metric timelines align (ADR-0002) |
| `latency_bench/` | Measure end-to-end event→cue latency against the budget (ADR-0004) |

## Why these exist early

- **capture_rig** — no labeled data, no models. This is the ground-truth tool, reused
  through every phase.
- **time_sync** — fusion is garbage without aligned clocks; catch drift with a harness, not
  by feel.
- **latency_bench** — "real-time coaching" is a latency claim; measure it in a bench, not by
  vibes.

## Capture bundle format (draft)

A bundle = one recording session, written under `/data/<session_id>/`:

```
<session_id>/
├── video.mp4              # USB webcam frames (mono — ADR-0009)
├── frames_ts.csv          # frame_index, timestamp_us
├── glove_left.jsonl       # decoded glove packets w/ timestamps
├── glove_right.jsonl
├── labels.jsonl           # per-rep segmentation + fault flags (added in labeling)
└── meta.json              # subject id (anonymized), exercise, camera placement, notes
```

## Next steps

1. Build `capture_rig` to record synchronized **webcam** video + glove streams.
2. Build `time_sync` to report cross-source offset/drift for a bundle.
3. Build `latency_bench` once the runtime cue path exists.
