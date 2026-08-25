"""GymMind AI — upper-body coach app.

Camera -> pose backend -> arm metrics -> angle filter -> rep counter -> form rules
-> voice, with a live UI. Camera source is UVC by default (ADR-0011: plain webcam
or ESP32-P4 bridge, zero code change) or CSI (ADR-0012: RPi5 + OV5647 via
picamera2) with --source csi.

UPPER BODY ONLY (ADR-0015). The squat workout, its rep counter and its cue engine
were removed: every accuracy mechanism this project has -- azimuth estimation,
foreshortening recovery, torso-frame flexion, the readiness gate -- is built around
the arms, and the squat path was contributing bad data rather than coverage.

Usage:
    python3 -m vision.coach_app [--camera 0] [--source uvc|csi] [--camera-height below|mid|up]

Controls: r restart set | space stop/resume | e finish | c recalibrate |
f fullscreen | q quit.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict

from runtime.decision_engine.arm_form_rules import score_rep
from runtime.decision_engine.arm_rep_counter import ArmRepCounter
from runtime.decision_engine.hold_coach import HoldCoach, in_hold_zone
from runtime.decision_engine.set_coach import SetCoach, SetConfig
from runtime.fusion import Fuser, MetricsFilter
from runtime.history_logger import HistoryLogger
from runtime.sensor_manager import (FakeSensorManager, SensorManager,
                                    VirtualImuManager)
from runtime.voice import VoiceCoach
from vision.camera_pose import CameraHeight, SetupCalibration, profile_for
from vision.gui import SessionState, render_app_frame
from vision.keypoints import KP
from vision.foreshorten import SegmentTracker
from vision.presence import HumanPresence
from vision.readiness import assess as assess_readiness
from vision.metrics import compute_arm_metrics, forearm_angle_from_vertical
from vision.view_angle import estimate as estimate_view
from vision.muscle_gui import PhaseTracker, render_muscle_frame
from vision.pose_backend import make_backend

# Default UVC capture mode. MJPEG, and 1280x720 rather than ADR-0011's original
# 640x480 pin.
#
# ADR-0011 pinned 640x480 so every UVC source -- plain webcam or the ESP32-P4 /
# OV5647 bridge -- would negotiate one identical mode, making the pipeline
# source-agnostic. That reasoning still holds for the bridge, so the mode is now a
# runtime choice (--resolution) with 640x480 still available, rather than a
# different hard-coded constant.
#
# Why raising it is safe for the metrics: all metrics work in normalized [0,1]
# coordinates, so nothing downstream changes. What improves is (a) the displayed
# image, which was being upscaled from 480p to fill a 960px-wide pane, and (b)
# keypoint quality on a subject at gym distance, where 480p leaves few pixels on
# the limbs.
#
# Cost, measured rather than assumed: naively feeding a 720p frame to MediaPipe took
# 83.5ms per estimate versus 65.5ms at 480p, because the full-frame BGR->RGB convert
# is O(pixels) -- that breaches ADR-0004's 80ms pose budget. So capture resolution
# and pose input are now DECOUPLED: MediaPipeBackend.POSE_MAX_WIDTH downscales the
# frame for inference while the display keeps the full-resolution image. Raising
# capture therefore costs only the MJPEG decode (~1.5ms more at 720p).
CAP_WIDTH = 1280
CAP_HEIGHT = 720
CAP_FPS = 30
CAP_FOURCC = "MJPG"

# Modes worth offering. 1280x960 is deliberately absent: it is a 4:3 mode most
# UVC webcams do not implement, and silently falls back to 1280x720.
RESOLUTION_CHOICES = ("640x480", "1280x720", "1920x1080")

# MediaPipe model_complexity tiers. Measured at 720p capture on this machine:
#   lite  (0)  34ms pose -> ~25 fps end-to-end, 13/23 confident keypoints
#   full  (1)  65ms pose -> ~14 fps,              9/23
#   heavy (2) 258ms pose -> ~4 fps,               5/23   (unusable here)
# Lite being both faster AND higher-confidence is not a typo: it keeps tracking
# locked frame-to-frame where Full drops frames. `full` remains the default so the
# model choice does not change silently, but lite is the better operating point on
# this hardware -- see --pose-quality.
POSE_QUALITY = {"lite": 0, "full": 1, "heavy": 2}


def parse_resolution(text: str) -> tuple[int, int]:
    """Parse a 'WxH' string into (width, height)."""
    w, _, h = text.lower().partition("x")
    return int(w), int(h)

WINDOW_NAME = "AI Gym Trainer"

def _configure_capture(cap, width: int = CAP_WIDTH, height: int = CAP_HEIGHT):
    """Pin MJPEG at the requested size and report what the device actually granted.

    UVC devices can silently ignore a request and fall back to another mode, so
    we set then read back, and warn on mismatch rather than assuming success.
    Returns the granted (fourcc, width, height, fps).
    """
    import cv2
    # Order matters: set FOURCC before size so MJPEG frame sizes are offered.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAP_FOURCC))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, CAP_FPS)

    got_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    got_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    got_fps = cap.get(cv2.CAP_PROP_FPS)
    raw_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    got_fourcc = "".join(chr((raw_fourcc >> (8 * i)) & 0xFF) for i in range(4))

    print(f"[coach_app] capture granted: {got_fourcc} {got_w}x{got_h} @{got_fps:.0f}fps "
          f"(requested {CAP_FOURCC} {width}x{height} @{CAP_FPS})")
    if (got_w, got_h) != (width, height):
        print(f"WARN: device did not grant {width}x{height}; running at "
              f"{got_w}x{got_h}. Metrics are normalized, so this still works, "
              f"but the image will be softer than requested. Try another "
              f"--resolution.", file=sys.stderr)
    if got_fourcc.strip("\x00").upper() not in (CAP_FOURCC, "MJPG"):
        print(f"WARN: device did not grant MJPEG (got '{got_fourcc}'); USB "
              f"bandwidth may be higher than expected.", file=sys.stderr)
    return got_fourcc, got_w, got_h, got_fps


def _setup_window(fullscreen: bool) -> None:
    """Create the display window as resizable, optionally borderless fullscreen.

    Without this, cv2.imshow defaults to WINDOW_AUTOSIZE and paints the frame at
    its native pixel size (1280x720 for the arms UI) in a
    window the user can't resize. WINDOW_NORMAL lets the OS scale the composed
    frame to any window size, so the tuned layout in vision/gui.py is preserved
    -- just drawn larger -- instead of needing a per-resolution re-layout.
    """
    import cv2
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    _set_fullscreen(fullscreen)


def _set_fullscreen(on: bool) -> None:
    import cv2
    cv2.setWindowProperty(
        WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)


def run(camera: int, backend_name: str, voice_enabled: bool, show_window: bool,
        source: str = "uvc", workout: str = "arms",
        model: str | None = None, gloves: str = "real",
        fullscreen: bool = False, gui: str = "panel",
        resolution: tuple[int, int] = (CAP_WIDTH, CAP_HEIGHT),
        pose_quality: str = "full", holds: bool = True,
        hold_seconds: float | None = None, smoothing: bool = True,
        camera_height: str = "mid", reps_per_set: int = 5,
        prep_seconds: float = 10.0, total_sets: int = 0) -> int:
    try:
        import cv2
    except ImportError:
        print("ERROR: opencv-python is required (`pip install opencv-python`).",
              file=sys.stderr)
        return 1

    try:
        backend_kwargs = {"model_path": model} if backend_name == "movenet" and model else {}
        if backend_name == "mediapipe":
            backend_kwargs["model_complexity"] = POSE_QUALITY[pose_quality]
        backend = make_backend(backend_name, **backend_kwargs)
    except ImportError as e:
        print(f"ERROR: pose backend '{backend_name}' unavailable: {e}\n"
              f"  mediapipe -> pip install mediapipe\n"
              f"  movenet   -> pip install tflite-runtime (or tensorflow) "
              f"and pass model_path", file=sys.stderr)
        return 1

    cap_w, cap_h = resolution
    if source == "csi":
        # ADR-0012: RPi5 + OV5647 over CSI-2, via picamera2/libcamera. Not a
        # UVC device, so it bypasses _configure_capture (no FOURCC/V4L2 knobs
        # to set -- format/size/fps are fixed at Picamera2Capture construction).
        from vision.csi_capture import Picamera2Capture
        cap = Picamera2Capture(cap_w, cap_h, CAP_FPS, camera_num=camera)
        if not cap.isOpened():
            print(f"ERROR: could not open CSI camera {camera}.", file=sys.stderr)
            return 1
    else:
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            print(f"ERROR: could not open camera index {camera}.", file=sys.stderr)
            return 1
        _configure_capture(cap, cap_w, cap_h)

    voice = VoiceCoach(enabled=voice_enabled)
    arm_counter = ArmRepCounter()
    session_state = SessionState(workout=workout)
    # Carries concentric/eccentric state across frames for the muscle view.
    muscle_tracker = PhaseTracker() if gui == "muscles" else None
    # Isometric hold coach: watches for the athlete locking at the target angle
    # and runs a spoken countdown. Works in every view and both workouts.
    hold_coach = HoldCoach() if holds else None
    if hold_coach is not None and hold_seconds:
        hold_coach.cfg.hold_s = hold_seconds

    # Angle de-noising. Sits between the raw metrics and EVERYTHING downstream --
    # rep counter, hold coach, cue engine, activation model, UI -- so all of them
    # see one consistent, filtered view of the joint angles rather than each
    # coping with landmark jitter its own way.
    metrics_filter = MetricsFilter() if smoothing else None

    # One setup pose calibrates everything that depends on where the camera is:
    # the gravity up-vector (trunk lean), the square-on shoulder width (view
    # azimuth) and every limb length (foreshortening recovery). Stand upright
    # FACING the camera with arms hanging; 'c' recalibrates. See ADR-0014.
    placement = profile_for(camera_height)
    gravity = SetupCalibration(placement=placement)
    # Carries the depth SIGN of each limb segment across frames for the
    # foreshortening recovery; one per session.
    segments = SegmentTracker()
    warned_stalled = False
    # Set structure: a prep window, then a fixed number of reps, then the next
    # set. The prep window runs regardless of posture (vision/readiness.py) --
    # HumanPresence below exists only to protect gravity calibration, not to
    # gate the set.
    # Is there actually a person there? MediaPipe emits confident
    # landmarks for an empty room or a coat on a door, so calibration doesn't
    # run against a hallucinated skeleton.
    presence = HumanPresence()
    set_coach = SetCoach(cfg=SetConfig(reps_per_set=reps_per_set,
                                      prep_s=prep_seconds,
                                      total_sets=total_sets))

    # Optional glove ingest. Everything downstream tolerates zero connected
    # gloves -- fuser just returns disconnected state and rep events get
    # imu_confirmed=None.
    sensor_manager = None
    fuser = None
    if gloves != "off":
        try:
            if gloves == "fake":
                sensor_manager = FakeSensorManager()
            elif gloves == "virtual":
                sensor_manager = VirtualImuManager()
            else:
                sensor_manager = SensorManager()
            sensor_manager.start()
            fuser = Fuser(sensor_manager)
        except Exception as e:
            print(f"WARN: glove ingest unavailable ({e}); running without gloves.",
                  file=sys.stderr)
            sensor_manager = None
            fuser = None
    # The virtual source has no signal of its own -- it must be fed the forearm
    # geometry this loop measures. Held separately from `sensor_manager` so the
    # per-frame code doesn't have to type-check a manager it otherwise ignores.
    virtual_imu = sensor_manager if isinstance(sensor_manager,
                                              VirtualImuManager) else None

    history = HistoryLogger(workout=workout, backend=backend.name,
                            source=source, camera=camera,
                            camera_height=camera_height)
    set_desc = f"{reps_per_set}reps" + (f"x{total_sets}sets" if total_sets else "")
    print(f"[coach_app] backend={backend.name} voice_backend={voice.backend} "
          f"source={source} camera={camera} workout={workout} gui={gui}"
          f" pose_quality={pose_quality}"
          f" smoothing={'on' if metrics_filter else 'off'}"
          f" camera_height={camera_height}"
          f" set={set_desc}"
          f" gloves={'on' if fuser else 'off'}"
          + (f" history={history.path}" if history else ""))
    print(f"[coach_app] {placement.hint}")
    print("[coach_app] calibrate: stand upright FACING the camera, arms hanging, "
          "hold ~1s. Then turn to lift.")
    print("[coach_app] controls: r restart set | space stop/resume | "
          "e finish (summary) | c recalibrate | f fullscreen | q quit")
    if gui == "muscles":
        print("[coach_app] muscle map: activation is INFERRED from joint angles, "
              "not measured (see vision/muscle_gui/REFERENCES.md). Stand side-on "
              "to the camera or angles will be wrong.")

    if show_window:
        _setup_window(fullscreen)

    t_start = time.monotonic()
    frame_count = 0
    fps = 0.0
    last_print_t = 0.0
    is_fullscreen = fullscreen
    if session_state is not None:
        session_state.t0 = t_start

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("WARN: camera frame read failed; stopping.", file=sys.stderr)
                break

            # Use absolute monotonic time so rep event timestamps line up with
            # glove sample host_recv_time (both time.monotonic()). Session
            # display elapsed is computed by the GUI from t_now - session.t0.
            t_now = time.monotonic()
            pose = backend.estimate(frame) or {}
            fused = None

            # Presence first: everything below, including calibration,
            # must not run against a hallucinated skeleton.
            presence.update(pose, gravity.up)

            # Learn which way is up while the athlete holds still. Done before
            # metrics so the reference is available on the frame it completes.
            if presence.present and gravity.stalled and not warned_stalled:
                warned_stalled = True
                print(f"WARN: calibration hasn't completed ({gravity.diagnosis()}). "
                      f"Running UNCALIBRATED: angles are raw 2D projections, so "
                      f"stand side-on. Press 'c' and hold the setup pose to retry.",
                      file=sys.stderr, flush=True)
            if presence.present and gravity.observe(pose):
                print(f"[coach_app] gravity calibrated: camera tilt "
                      f"{gravity.tilt_deg:.1f}deg from level"
                      + ("  -- steep; expect foreshortening" if gravity.steep
                         else ""), flush=True)

            # Metrics first, then filtering, then every consumer -- so the rep
            # counter, hold coach, cue engine and UI all agree on one filtered
            # value per joint instead of each seeing raw jitter.
            #
            # No `rates=` argument: a rate observation must come from an
            # independent sensor, and a real glove's wrist gyro measures the
            # FOREARM's rate in 3D, not the elbow's interior-angle rate -- turning
            # one into the other needs the sensor's mounting orientation, which
            # nothing here knows yet. See runtime/fusion/angle_filter.py.
            view = estimate_view(pose, gravity.body)
            metrics = compute_arm_metrics(pose, body=gravity.body, view=view,
                                          tracker=segments)
            filtered = None
            if metrics_filter is not None:
                filtered = metrics_filter.update(t_now, metrics, workout)
                metrics = filtered.metrics

            # ONE readiness verdict per frame, and everything downstream obeys
            # it: while not ready no reps are counted and nothing is logged --
            # see vision/readiness.py for why this is a hard gate rather than a
            # warning. Deliberately does not depend on presence/posture; see
            # vision/readiness.py's module docstring.
            ready = assess_readiness(gravity, view, metrics)
            set_state = set_coach.update(
                t_now,
                total_reps=arm_counter.total_reps,
                ready=bool(ready),
                block_reason=ready.detail or ready.reason)
            if set_state.speak:
                voice.say(set_state.speak)

            # Feed the virtual glove BEFORE fusing, so this frame's derived
            # samples are in the queue for this frame's snapshot rather than
            # showing up one frame late.
            if virtual_imu is not None:
                virtual_imu.observe(t_now, {
                    side: forearm_angle_from_vertical(pose, side,
                                                      up=gravity.up)
                    for side in ("left", "right")
                })
            fused = fuser.update(t_now, metrics) if fuser else None
            # Only feed a side the viewpoint can actually support. Without
            # this the counter logged reps built on impossible geometry --
            # 0-15 deg minimum elbow angles, where a real curl bottoms at
            # 30-40 (ADR-0014).
            counting = set_state.counting
            gated = {
                side: (getattr(metrics, f"{side[0]}_elbow_angle_deg")
                       if counting and metrics.usable(side) else None)
                for side in ("left", "right")
            }
            gated_flex = {
                side: (getattr(metrics, f"{side[0]}_shoulder_flexion_deg")
                       if counting and metrics.usable(side) else None)
                for side in ("left", "right")
            }
            for ev in arm_counter.update(
                    elbow_deg=gated, flexion_deg=gated_flex, t=t_now):
                if ev.kind == "rep_completed":
                    verdict = score_rep(ev)
                    imu_l = (fuser.imu_rep_confirmed("left",
                                                    ev.rep_start_t,
                                                    ev.rep_end_t)
                             if fuser else None)
                    imu_r = (fuser.imu_rep_confirmed("right",
                                                    ev.rep_start_t,
                                                    ev.rep_end_t)
                             if fuser else None)
                    history.log_rep(ev, verdict,
                                    set_index=set_state.set_index,
                                    imu_confirmed_left=imu_l,
                                    imu_confirmed_right=imu_r,
                                    imu_source=fuser.source if fuser else None)
                    session_state.record_rep(ev, verdict, t_now,
                                             imu_left=imu_l,
                                             imu_right=imu_r,
                                             imu_source=(fuser.source
                                                         if fuser else None))
                    # Print a compact verdict line in both windowed and headless modes.
                    # A virtual glove is marked SIM, not IMU: it cannot
                    # corroborate a rep it was itself derived from.
                    tag = "SIM" if (fuser and not fuser.is_independent) else "IMU"
                    imu_note = ""
                    if imu_l is True or imu_r is True:
                        imu_note = f" [{tag} +]"
                    elif imu_l is False and imu_r is False:
                        imu_note = f" [{tag} -]"
                    print(verdict.text + imu_note, flush=True)
            frame_count += 1
            if frame_count % 10 == 0:
                fps = frame_count / (time.monotonic() - t_start)

            # Isometric hold: detect the locked position, run the countdown, and
            # speak each tick. Runs after metrics so it sees this frame's angles.
            hold_state = None
            if hold_coach is not None:
                hold_state = hold_coach.update(
                    in_hold_zone(metrics) and set_state.counting, t_now)
                if hold_state.speak:
                    voice.say(hold_state.speak)
                    print(f"[hold] {hold_state.speak}", flush=True)

            if not show_window and (t_now - last_print_t) >= 0.5:
                print(json.dumps({"t": round(t_now, 3), "workout": workout,
                                  **asdict(metrics)}), flush=True)
                last_print_t = t_now

            if show_window:
                # Whether any angle this frame was coasted through a dropout
                # rather than measured -- surfaced in the status strip.
                stale = bool(filtered.stale_channels()) if filtered else False
                # Calibration prompt outranks the view hint: nothing can be
                # graded until the reference exists.
                setup_hint = "" if ready else (ready.detail or ready.reason)
                if gui == "muscles":
                    out_frame = render_muscle_frame(
                        frame, pose, metrics, session_state, t_now,
                        fused=fused, workout=workout, tracker=muscle_tracker,
                        fps=fps, hold=hold_state,
                        stale=stale, up=gravity.up, gravity=gravity,
                        setup_hint=setup_hint, readiness=ready,
                        set_state=set_state)
                else:
                    # Arms mode: full app composition (video + data panel).
                    out_frame = render_app_frame(frame, pose, metrics,
                                                 session_state, t_now,
                                                 fused=fused, hold=hold_state,
                                                 fps=fps, stale=stale,
                                                 gravity=gravity,
                                                 setup_hint=setup_hint,
                                                 readiness=ready,
                                                 set_state=set_state)
                cv2.imshow(WINDOW_NAME, out_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("f"):
                    is_fullscreen = not is_fullscreen
                    _set_fullscreen(is_fullscreen)
                if key == ord("r"):
                    # Discard this set's reps and run its prep window again.
                    set_coach.restart_set(arm_counter.total_reps)
                    print("[coach_app] set restarted", flush=True)
                if key in (ord(" "), ord("s")):
                    set_coach.toggle_pause()
                    print("[coach_app] "
                          + ("stopped" if set_coach.paused else "resumed"),
                          flush=True)
                if key == ord("e") and not set_coach.finished:
                    set_coach.finish()
                    # Close the log now so session_end lands on disk with the
                    # totals the summary is showing. close() is idempotent, so
                    # the finally block below is still safe.
                    if history is not None:
                        history.close()
                    print("[coach_app] workout finished -- showing summary",
                          flush=True)
                if key == ord("c"):
                    # Recalibrate the gravity reference: stand upright and still.
                    gravity.reset()
                    segments.reset()
                    presence.reset()
                    warned_stalled = False
                    print("[coach_app] calibration cleared -- stand upright "
                          "FACING the camera, arms hanging, hold still",
                          flush=True)
    finally:
        cap.release()
        if show_window:
            cv2.destroyAllWindows()
        backend.close()
        voice.close()
        if sensor_manager is not None:
            sensor_manager.stop()
        if history is not None:
            history.close()

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="GymMind AI Tier-1 coach app")
    ap.add_argument("--camera", type=int, default=0, help="camera device index")
    ap.add_argument("--source", default="uvc", choices=["uvc", "csi"],
                     help="uvc (default, cv2.VideoCapture/V4L2 -- plain webcam "
                          "or ESP32-P4 bridge, ADR-0011) or csi (picamera2/"
                          "libcamera -- RPi5 + OV5647 CSI module, ADR-0012)")
    ap.add_argument("--backend", default="mediapipe",
                     choices=["mediapipe", "movenet"], help="pose backend")
    ap.add_argument("--model", default=None,
                     help="pose model file (.tflite path, required for movenet)")
    ap.add_argument("--workout", default="arms", choices=["arms"],
                     help="upper body only (ADR-0015). Retained so existing "
                          "`--workout arms` invocations keep working; the squat "
                          "path was removed.")
    ap.add_argument("--gloves", default="real",
                     choices=["real", "fake", "virtual", "off"],
                     help="real (BLE ESP32-C3 gloves), virtual (MPU6050 samples "
                          "DERIVED from the camera's view of your forearm -- no "
                          "hardware, and unlike 'fake' it tracks your actual arm; "
                          "shown as SIM because it cannot independently confirm a "
                          "rep it was derived from), fake (unrelated synthetic "
                          "samples on a fixed cadence, for demo), or off (skip "
                          "glove ingest entirely)")
    ap.add_argument("--no-voice", action="store_true", help="disable TTS output")
    ap.add_argument("--no-window", action="store_true",
                     help="run headless (no video preview). In headless mode, "
                          "metrics are printed to stdout as one JSON line every "
                          "~500 ms.")
    ap.add_argument("--fullscreen", action="store_true",
                     help="start the preview window borderless fullscreen. The "
                          "window is resizable either way; press 'f' to toggle.")
    ap.add_argument("--gui", default=None, choices=["panel", "muscles"],
                     help="muscles (DEFAULT: clean camera + front/back target-"
                          "muscle chart; activation is INFERRED from joint angles, "
                          "not measured -- see vision/muscle_gui/REFERENCES.md) or "
                          "panel (skeleton dots + numeric data panel)")
    ap.add_argument("--resolution", default=f"{CAP_WIDTH}x{CAP_HEIGHT}",
                     help=f"capture size WxH (default %(default)s). Common: "
                          f"{', '.join(RESOLUTION_CHOICES)}. Higher gives a sharper "
                          f"picture and more confident keypoints at gym distance. "
                          f"Pose input is capped separately by "
                          f"MediaPipeBackend.POSE_MAX_WIDTH, so raising this costs "
                          f"only the MJPEG decode (~1.5ms more at 720p) rather than "
                          f"inference time. Use 640x480 for the ADR-0011 pinned "
                          f"mode (ESP32-P4 bridge compatibility).")
    ap.add_argument("--pose-quality", default="full",
                     choices=sorted(POSE_QUALITY),
                     help="MediaPipe model tier (default %(default)s). Measured at "
                          "720p on this machine: lite ~25fps, full ~14fps, heavy "
                          "~4fps. 'lite' is usually the better trade -- it is both "
                          "faster and keeps more keypoints confident, because it "
                          "does not drop frames. Ignored for --backend movenet.")
    ap.add_argument("--no-holds", action="store_true",
                     help="disable the isometric hold coach. By default, pausing at "
                          "the target angle (peak curl) triggers a "
                          "spoken 5-second countdown and a 'return' cue. Passing "
                          "through at normal tempo does not trigger it.")
    ap.add_argument("--hold-seconds", type=float, default=None,
                     help="length of the hold countdown in seconds (default 5).")
    ap.add_argument("--camera-height", default="mid",
                     choices=[h.value for h in CameraHeight],
                     help="where the camera sits: below (on the floor / at your "
                          "foot, framing foot-to-head), mid (torso to chest height, "
                          "default) or up (chest to head height). This is NOT a "
                          "convenience -- camera pitch is invisible in the image (a "
                          "vertical torso still projects vertically), so declaring "
                          "it is the only way the foreshortening correction knows "
                          "how much vertical squash to undo. Azimuth matters far "
                          "more than height and is measured automatically: keep the "
                          "camera BESIDE you, not in front.")
    ap.add_argument("--reps-per-set", type=int, default=5,
                     help="reps in a set before the next prep window "
                          "(default %(default)s).")
    ap.add_argument("--prep-seconds", type=float, default=10.0,
                     help="length of the get-ready countdown before each set "
                          "(default %(default)s). It FREEZES while you are out "
                          "of position, so it cannot expire before you are "
                          "ready.")
    ap.add_argument("--total-sets", type=int, default=0,
                     help="stop after this many sets (default 0 = keep going).")
    ap.add_argument("--no-smoothing", action="store_true",
                     help="disable temporal filtering of joint angles. By default "
                          "every angle passes through a 2-state Kalman filter "
                          "(runtime/fusion/angle_filter.py) before the rep counter, "
                          "hold coach, cue engine and UI see it, which roughly halves "
                          "landmark jitter, de-biases reported ROM, and bridges pose "
                          "dropouts up to 300 ms. Pass this to see the raw per-frame "
                          "angles instead -- useful for comparing the two.")
    args = ap.parse_args()

    try:
        resolution = parse_resolution(args.resolution)
    except ValueError:
        print(f"ERROR: --resolution must look like 1280x720, got "
              f"{args.resolution!r}", file=sys.stderr)
        return 2

    # `muscles` is the default view, but it needs a window. Resolving the default
    # AFTER parsing lets --no-window fall back to panel silently, while an explicit
    # `--gui muscles --no-window` still gets told it asked for something impossible.
    if args.gui is None:
        gui = "panel" if args.no_window else "muscles"
    else:
        gui = args.gui
        if gui == "muscles" and args.no_window:
            print("ERROR: --gui muscles needs a window; it renders nothing "
                  "headless.\n  Drop --no-window, or drop --gui muscles for JSON "
                  "metrics.", file=sys.stderr)
            return 2
    return run(args.camera, args.backend, not args.no_voice, not args.no_window,
               source=args.source, workout=args.workout, model=args.model,
               gloves=args.gloves, fullscreen=args.fullscreen, gui=gui,
               resolution=resolution, pose_quality=args.pose_quality,
               holds=not args.no_holds, hold_seconds=args.hold_seconds,
               smoothing=not args.no_smoothing,
               camera_height=args.camera_height,
               reps_per_set=args.reps_per_set,
               prep_seconds=args.prep_seconds,
               total_sets=args.total_sets)


if __name__ == "__main__":
    raise SystemExit(main())
