#!/usr/bin/env python3
"""
SP-2 camera probe for GymMind AI.

Enumerates video capture devices on the UNO Q and measures sustained FPS at
the pose input resolution. The demo uses a single USB (UVC) webcam (ADR-0009 --
the CSI media carrier ASX00083 is out of stock, so USB is the attach path).
Also works for a stereo module (one side-by-side stream, or two nodes) if the
deferred stereo upgrade (ADR-0008) is ever revived -- just pass the device(s)
the board presents.

Run ON THE UNO Q with the webcam attached:

    # list what the board exposes (expect the USB cam as /dev/video*)
    python3 probe_cameras.py --list

    # measure the webcam at pose resolution
    python3 probe_cameras.py --devices /dev/video0 --width 256 --height 256 --secs 10

    # (deferred stereo) two nodes measured together:
    python3 probe_cameras.py --devices /dev/video0,/dev/video2 --width 256 --height 256

Uses OpenCV (V4L2 backend). Install:  pip3 install opencv-python-headless
If OpenCV isn't available, --list still works via v4l2-ctl if present.

Exit criteria (SP-2): webcam stream sustained >=15 fps (goal 30) at pose input
size, usable image quality for pose.
"""

import argparse
import subprocess
import sys
import threading
import time


def eprint(*a):
    print(*a, file=sys.stderr)


def list_devices():
    """Best-effort device listing: prefer v4l2-ctl, else scan /dev/video*."""
    print("=== video devices ===")
    try:
        out = subprocess.run(
            ["v4l2-ctl", "--list-devices"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            print(out.stdout)
            return
        eprint("(v4l2-ctl returned nothing useful)")
    except (FileNotFoundError, subprocess.SubprocessError) as e:
        eprint(f"(v4l2-ctl unavailable: {e})")

    import glob
    devs = sorted(glob.glob("/dev/video*"))
    if devs:
        print("Found:", ", ".join(devs))
        print("Install v4l2-utils for details:  sudo apt install v4l-utils")
    else:
        print("No /dev/video* devices found. Check camera attach + kernel driver "
              "(ov5640 module, CSI/UVC).")


def measure_one(device, width, height, secs, results, idx):
    """Grab frames for `secs` seconds; store achieved FPS + frame count."""
    import cv2

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        results[idx] = {"device": device, "error": "could not open"}
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Warm up a few frames (auto-exposure/format negotiation).
    for _ in range(5):
        cap.read()

    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        ok, _ = cap.read()
        if ok:
            n += 1
    dt = time.perf_counter() - t0
    cap.release()

    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
    results[idx] = {
        "device": device, "frames": n, "secs": dt,
        "fps": n / dt if dt else 0.0, "res": f"{aw}x{ah}",
    }


def measure(devices, width, height, secs, simultaneous):
    try:
        import cv2  # noqa: F401
    except ImportError:
        eprint("OpenCV required: pip3 install opencv-python-headless")
        return None

    results = [None] * len(devices)
    if simultaneous:
        eprint(f"Measuring {len(devices)} cameras SIMULTANEOUSLY for {secs}s "
               f"@ {width}x{height} ...")
        threads = [
            threading.Thread(target=measure_one,
                             args=(d, width, height, secs, results, i))
            for i, d in enumerate(devices)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        for i, d in enumerate(devices):
            eprint(f"Measuring {d} alone for {secs}s @ {width}x{height} ...")
            measure_one(d, width, height, secs, results, i)
    return results


def report(results, simultaneous):
    print("\n" + "=" * 60)
    print(f"SP-2 CAMERA FPS  ({'simultaneous' if simultaneous else 'sequential'})")
    print("=" * 60)
    print(f"{'device':<18}{'res':<12}{'frames':>8}{'secs':>7}{'fps':>8}")
    print("-" * 60)
    all_ok = True
    for r in results:
        if r is None or "error" in (r or {}):
            print(f"{(r or {}).get('device','?'):<18}{'ERROR':<12}"
                  f"{'--':>8}{'--':>7}{'--':>8}  {(r or {}).get('error','')}")
            all_ok = False
            continue
        flag = "" if r["fps"] >= 15 else "  <-- BELOW 15 fps"
        if r["fps"] < 15:
            all_ok = False
        print(f"{r['device']:<18}{r['res']:<12}{r['frames']:>8}"
              f"{r['secs']:>7.1f}{r['fps']:>8.1f}{flag}")
    print("-" * 60)
    if simultaneous:
        print("SP-2 exit criteria: BOTH >= 15 fps (goal 30) at pose resolution.")
        print("RESULT:", "PASS" if all_ok else "FAIL -- see escalation in docs/PHASE_0.md")
    print()


def main():
    ap = argparse.ArgumentParser(description="SP-2 dual OV5640 capture probe (UNO Q).")
    ap.add_argument("--list", action="store_true", help="list video devices and exit")
    ap.add_argument("--devices", default="/dev/video0,/dev/video1",
                    help="comma-separated capture devices")
    ap.add_argument("--width", type=int, default=256, help="capture width (pose input size)")
    ap.add_argument("--height", type=int, default=256, help="capture height")
    ap.add_argument("--secs", type=float, default=10.0, help="measurement duration per run")
    ap.add_argument("--sequential", action="store_true",
                    help="measure one at a time instead of simultaneously")
    args = ap.parse_args()

    if args.list:
        list_devices()
        return 0

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    results = measure(devices, args.width, args.height, args.secs,
                      simultaneous=not args.sequential)
    if results is None:
        return 2
    report(results, simultaneous=not args.sequential)
    return 0


if __name__ == "__main__":
    sys.exit(main())
