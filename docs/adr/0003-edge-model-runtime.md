# ADR-0003 — Edge model runtime format

- **Status:** Accepted — **TFLite** (2026-08-05; leaning decided by ADR-0007)

## Context

Vision (pose) and, later, fusion/quality models must run on the UNO Q. Standardizing on one
edge inference format avoids maintaining two toolchains. Candidates: **TFLite** and **ONNX
Runtime**. The choice depends on what the UNO Q's accelerator/NPU supports best and what the
chosen pose model exports to cleanly.

## Decision

**TFLite.** Driven by the pose-model choice (ADR-0007: MoveNet Lightning ships as INT8
TFLite) and the QRB2210's Adreno GPU, which has a mature TFLite GPU (OpenCL) delegate. No
NPU/Hexagon offload is assumed for the demo. `ml/export/` targets TFLite; `vision/` and
`runtime/` load only TFLite.

Revisit only if the UNO Q backend or a future model forces ONNX Runtime.

## Options

- **TFLite** — strong mobile/edge tooling, common NPU delegates, MoveNet exports natively.
- **ONNX Runtime** — broad model coverage, good PyTorch export path, execution-provider model.

## Consequences

Whatever we pick, `ml/export/` targets it and `vision/` + `runtime/` load only that format.
Revisit only if the UNO Q backend forces a change.
