#!/usr/bin/env python3
"""
SP-1 pose latency benchmark for GymMind AI.

Measures MoveNet Lightning (INT8 TFLite) inference latency on the UNO Q
(Qualcomm QRB2210: 4x Cortex-A53 + Adreno GPU, no NPU) across the configs
that decide the vision architecture (see docs/PHASE_0.md, ADR-0007):

  1. CPU,          1 view
  2. CPU,          2 views (sequential)   <- worst case
  3. Adreno GPU,   1 view                 (TFLite GPU/OpenCL delegate)
  4. Adreno GPU,   2 views (sequential)

For each config it reports p50/p90/p99 latency and effective FPS, then
prints a verdict against the >=80 ms pose sub-budget (ADR-0004) and the
recommended latency lever.

Run ON THE UNO Q:

    python3 bench_pose.py --model movenet_lightning_int8.tflite

Get the model (SinglePose Lightning INT8) from Kaggle/TF Hub:
    https://www.kaggle.com/models/google/movenet   (SinglePose > Lightning > INT8, TFLite)
Input tensor is uint8 192x192x3.

Design notes:
  - Uses random input by default so the benchmark runs even before cameras
    are up (SP-2). Pass --frame side.png,front.png to time real frames.
  - Latency measured is pure invoke() time (set_tensor -> invoke ->
    get_tensor), which is the number the pose sub-budget refers to.
  - Falls back gracefully: if tflite_runtime / tensorflow is missing it says
    exactly what to install; if the GPU delegate can't load it reports that
    (a real result -- "no usable GPU delegate on this image" is itself a
    finding) and continues with CPU.
"""

import argparse
import statistics
import sys
import time

POSE_BUDGET_MS = 80.0  # ADR-0004 pose sub-budget


def eprint(*a):
    print(*a, file=sys.stderr)


def load_interpreter(model_path, use_gpu, num_threads):
    """Return (Interpreter, backend_label) or raise with an actionable message."""
    # Prefer the lightweight tflite_runtime (what you'd install on the UNO Q),
    # fall back to full tensorflow if that's what's present.
    Interpreter = None
    load_delegate = None
    try:
        from tflite_runtime.interpreter import Interpreter, load_delegate  # type: ignore
    except ImportError:
        try:
            from tensorflow.lite.python.interpreter import Interpreter, load_delegate  # type: ignore
        except ImportError:
            raise RuntimeError(
                "No TFLite runtime found. On the UNO Q install one of:\n"
                "    pip3 install tflite-runtime\n"
                "  or\n"
                "    pip3 install tensorflow\n"
            )

    delegates = []
    backend = f"CPU ({num_threads} threads)"
    if use_gpu:
        # TFLite GPU delegate on the Adreno is the OpenCL delegate
        # (libtensorflowlite_gpu_delegate.so / libdelegate.so). Name varies by
        # build; try the common ones. A failure here is a legitimate finding.
        gpu_ok = False
        for so in ("libtensorflowlite_gpu_delegate.so", "libdelegate.so"):
            try:
                delegates = [load_delegate(so)]
                backend = f"Adreno GPU delegate ({so})"
                gpu_ok = True
                break
            except Exception as e:  # noqa: BLE001 - want the reason
                eprint(f"  [gpu] could not load {so}: {e}")
        if not gpu_ok:
            raise RuntimeError(
                "GPU delegate unavailable on this image. That is a real SP-1 result:\n"
                "  record it in ADR-0007 and rely on the CPU numbers + alternate-frames lever."
            )

    interp = Interpreter(
        model_path=model_path,
        experimental_delegates=delegates if delegates else None,
        num_threads=num_threads,
    )
    interp.allocate_tensors()
    return interp, backend


def make_input(interp, frame_path):
    """Build an input tensor matching the model, from a real frame or random noise."""
    import numpy as np

    inp = interp.get_input_details()[0]
    shape = inp["shape"]  # e.g. [1, 192, 192, 3]
    dtype = inp["dtype"]

    if frame_path:
        try:
            from PIL import Image
        except ImportError:
            raise RuntimeError("Pillow needed for --frame: pip3 install pillow")
        h, w = int(shape[1]), int(shape[2])
        img = Image.open(frame_path).convert("RGB").resize((w, h))
        arr = np.asarray(img)
        if dtype != np.uint8:
            arr = (arr.astype(dtype) / 255.0)
        arr = arr.reshape(shape).astype(dtype)
        return inp["index"], arr

    # Random input of the right dtype/shape -- fine for pure latency timing.
    if dtype == np.uint8:
        arr = np.random.randint(0, 256, size=shape, dtype=np.uint8)
    else:
        arr = np.random.random_sample(shape).astype(dtype)
    return inp["index"], arr


def time_config(model_path, views, use_gpu, threads, iters, warmup, frames):
    """Time `views` sequential inferences per 'frame' for `iters` iterations."""
    import numpy as np  # noqa: F401 (ensures numpy present before timing)

    interp, backend = load_interpreter(model_path, use_gpu, threads)
    out_idx = interp.get_output_details()[0]["index"]

    # Prepare one input tensor per view (real frames if given, else random).
    inputs = []
    for v in range(views):
        fp = frames[v] if frames and v < len(frames) else None
        idx, arr = make_input(interp, fp)
        inputs.append((idx, arr))

    def one_frame():
        for idx, arr in inputs:
            interp.set_tensor(idx, arr)
            interp.invoke()
            interp.get_tensor(out_idx)

    for _ in range(warmup):
        one_frame()

    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        one_frame()
        samples.append((time.perf_counter() - t0) * 1000.0)  # ms per frame (all views)

    samples.sort()

    def pct(p):
        k = min(len(samples) - 1, int(round((p / 100.0) * (len(samples) - 1))))
        return samples[k]

    return {
        "backend": backend,
        "views": views,
        "p50": statistics.median(samples),
        "p90": pct(90),
        "p99": pct(99),
        "mean": statistics.fmean(samples),
        "fps": 1000.0 / statistics.fmean(samples),
    }


def run_all(args):
    configs = [
        ("CPU, 1 img", 1, False),
        ("CPU, stereo L+R", 2, False),
    ]
    if not args.no_gpu:
        configs += [
            ("GPU, 1 img", 1, True),
            ("GPU, stereo L+R", 2, True),
        ]

    frames = args.frame.split(",") if args.frame else None
    results = []
    for label, views, use_gpu in configs:
        eprint(f"\n=== {label} ===")
        try:
            r = time_config(
                args.model, views, use_gpu, args.threads,
                args.iters, args.warmup, frames,
            )
            r["label"] = label
            results.append(r)
        except RuntimeError as e:
            eprint(f"  SKIPPED: {e}")
            results.append({"label": label, "views": views, "error": str(e)})
    return results


def print_report(results):
    print("\n" + "=" * 74)
    print("SP-1 POSE LATENCY RESULTS  (per-frame = all views; ms)")
    print("=" * 74)
    print(f"{'config':<22}{'backend':<28}{'p50':>7}{'p90':>7}{'p99':>7}{'fps':>7}")
    print("-" * 74)
    ok_two_view = None
    for r in results:
        if "error" in r:
            print(f"{r['label']:<22}{'(skipped)':<28}{'--':>7}{'--':>7}{'--':>7}{'--':>7}")
            continue
        print(f"{r['label']:<22}{r['backend'][:27]:<28}"
              f"{r['p50']:>7.1f}{r['p90']:>7.1f}{r['p99']:>7.1f}{r['fps']:>7.1f}")
        if r["views"] == 2 and r["p90"] <= POSE_BUDGET_MS and ok_two_view is None:
            ok_two_view = r

    print("-" * 74)
    print(f"Pose sub-budget (ADR-0004): p90 <= {POSE_BUDGET_MS:.0f} ms for the two-view path\n")

    # Verdict + recommended lever (matches docs/PHASE_0.md SP-1).
    two_view = [r for r in results if r.get("views") == 2 and "error" not in r]
    cpu2 = next((r for r in two_view if "CPU" in r["backend"]), None)
    gpu2 = next((r for r in two_view if "GPU" in r["backend"]), None)

    if cpu2 and cpu2["p90"] <= POSE_BUDGET_MS:
        print("VERDICT: CPU handles the stereo L+R pair every frame within budget.")
        print("  -> Ship the simplest path (CPU, both eyes per frame). No lever needed.")
    elif gpu2 and gpu2["p90"] <= POSE_BUDGET_MS:
        print("VERDICT: Adreno GPU delegate handles the stereo L+R pair within budget.")
        print("  -> Use the GPU delegate for pose.")
    else:
        one_view = [r for r in results if r.get("views") == 1 and "error" not in r]
        best1 = min(one_view, key=lambda r: r["p90"]) if one_view else None
        print("VERDICT: stereo L+R (2 inferences/frame) exceeds the pose budget.")
        print("  NOTE: you cannot alternate L/R -- triangulation needs both eyes per frame.")
        if best1 and best1["p90"] <= POSE_BUDGET_MS:
            print(f"  -> Option A: run full stereo 3D EVERY OTHER frame + interpolate "
                  f"(~2x the 2-view time, but 3D at ~15 Hz).")
            print(f"  -> Option B (fallback, ADR-0008): single-camera 2D pose = 1 inference "
                  f"('{best1['label']}', p90 {best1['p90']:.1f} ms).")
        else:
            print("  -> Even a single inference exceeds budget. ESCALATE:")
            print("     drop to 15 fps, use a lighter model, or move pose to the phone")
            print("     (revisit ADR-0001).")
    print("\nPaste this table into docs/adr/0007-pose-model.md.\n")


def main():
    ap = argparse.ArgumentParser(description="SP-1 MoveNet pose latency benchmark (UNO Q).")
    ap.add_argument("--model", required=True, help="path to movenet lightning .tflite")
    ap.add_argument("--iters", type=int, default=200, help="timed iterations per config")
    ap.add_argument("--warmup", type=int, default=20, help="warmup iterations")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (QRB2210 = 4x A53)")
    ap.add_argument("--frame", default=None,
                    help="optional real frame(s): 'side.png' or 'side.png,front.png'")
    ap.add_argument("--no-gpu", action="store_true", help="skip GPU-delegate configs")
    args = ap.parse_args()

    try:
        import numpy  # noqa: F401
    except ImportError:
        eprint("numpy required: pip3 install numpy")
        return 2

    results = run_all(args)
    print_report(results)
    # Non-zero exit if nothing ran (model missing / runtime missing everywhere).
    return 0 if any("error" not in r for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
