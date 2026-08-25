# tools/latency_bench — Phase-0 benchmark harness (WS-9)

Runnable measurement tools for Phase 0. See [`../../docs/PHASE_0.md`](../../docs/PHASE_0.md).

## `bench_pose.py` — SP-1, the #1 de-risking spike

Measures MoveNet Lightning (INT8 TFLite) latency on the UNO Q across CPU/GPU × 1/2 views,
and prints a verdict against the ≤80 ms pose sub-budget (ADR-0004) with the recommended
latency lever.

### One-time setup (on the UNO Q)

```bash
pip3 install numpy tflite-runtime      # or: pip3 install tensorflow
pip3 install pillow                    # only if timing real frames with --frame
```

Download the model — **MoveNet SinglePose Lightning, INT8, TFLite** — from
<https://www.kaggle.com/models/google/movenet> (SinglePose → Lightning → INT8). Input tensor
is uint8 192×192×3.

### Run

```bash
# random-input latency (works before cameras are up):
python3 bench_pose.py --model movenet_lightning_int8.tflite

# with real frames captured from the stereo pair (left + right):
python3 bench_pose.py --model movenet_lightning_int8.tflite --frame left.png,right.png

# CPU only (if the GPU delegate isn't on the image):
python3 bench_pose.py --model movenet_lightning_int8.tflite --no-gpu
```

Paste the printed table into `docs/adr/0007-pose-model.md` and record the chosen lever.

### What the verdict means

Demo path is **mono, one inference/frame** (ADR-0009), so the `1-img` config is what matters:

- **CPU 1-img p90 ≤ 80 ms** → ship simplest: mono pose every frame on CPU. Expected outcome.
- else **GPU 1-img p90 ≤ 80 ms** → use the Adreno TFLite GPU delegate.
- else → escalate: 15 fps, lighter model, or pose on the phone (revisit ADR-0001).

The `stereo L+R` (2-inference) columns are measured only for the **deferred stereo upgrade**
(ADR-0008); ignore them for the demo. Note you can't alternate L/R there — triangulation needs
both eyes per frame.

A GPU-delegate load failure is itself a valid result — the script reports it and continues on
CPU. "No usable GPU delegate on this image" is a finding, not a crash.

## Notes

- Timed quantity is pure `invoke()` time (set_tensor → invoke → get_tensor) — the number the
  pose sub-budget refers to. It excludes capture (SP-2) and cue delivery (SP-5), measured
  separately.
- `--threads 4` matches the QRB2210's 4× Cortex-A53.
