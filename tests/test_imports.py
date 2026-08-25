"""Import every module, and check the CLI parses.

This exists because a syntax error in vision/coach_app.py passed a 282-test suite:
nothing imported it. The app entry point is the one module guaranteed to run in
production and it was the only one with no test coverage at all.

Deliberately cheap and dumb -- it catches syntax errors, bad imports, circular
imports and a broken argument parser, which is the class of breakage that otherwise
only shows up when the user runs the thing.
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

MODULES = [
    "vision.camera_pose",
    "vision.coach_app",
    "vision.csi_capture",
    "vision.foreshorten",
    "vision.gui",
    "vision.hold_overlay",
    "vision.keypoints",
    "vision.metrics",
    "vision.pose_backend",
    "vision.presence",
    "vision.readiness",
    "vision.view_angle",
    "vision.muscle_gui",
    "vision.muscle_gui.activation",
    "vision.muscle_gui.anatomy",
    "vision.muscle_gui.body_chart",
    "vision.muscle_gui.load_points",
    "vision.muscle_gui.render",
    "runtime.fusion",
    "runtime.fusion.angle_filter",
    "runtime.fusion.fuser",
    "runtime.fusion.glove_features",
    "runtime.fusion.state",
    "runtime.history_logger",
    "runtime.sensor_manager",
    "runtime.sensor_manager.ble_central",
    "runtime.sensor_manager.fake_sensor",
    "runtime.sensor_manager.glove_packet",
    "runtime.sensor_manager.registry",
    "runtime.sensor_manager.virtual_imu",
    "runtime.decision_engine",
    "runtime.decision_engine.arm_form_rules",
    "runtime.decision_engine.arm_rep_counter",
    "runtime.decision_engine.hold_coach",
    "runtime.decision_engine.set_coach",
    "runtime.voice",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_no_module_is_missed():
    """Keep MODULES honest as the tree grows."""
    found = set()
    for pkg in ("vision", "runtime"):
        mod = importlib.import_module(pkg)
        for info in pkgutil.walk_packages(mod.__path__, prefix=f"{pkg}."):
            if "test" in info.name:
                continue
            found.add(info.name)
    missing = sorted(found - set(MODULES) - {"vision", "runtime"})
    assert not missing, f"add these to MODULES: {missing}"


def test_cli_parses_defaults_and_new_flags():
    """A broken parser is a crash on launch, which no other test would see."""
    import subprocess
    import sys
    out = subprocess.run(
        [sys.executable, "-m", "vision.coach_app", "--help"],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    for flag in ("--camera-height", "--reps-per-set", "--prep-seconds",
                 "--total-sets", "--gloves", "--no-smoothing"):
        assert flag in out.stdout, f"{flag} missing from --help"


def test_run_signature_accepts_every_cli_option():
    """main() passes these through by keyword; a rename would break launch only."""
    import inspect
    from vision.coach_app import run
    params = inspect.signature(run).parameters
    for name in ("camera_height", "reps_per_set", "prep_seconds", "total_sets",
                 "smoothing", "gloves", "workout", "gui"):
        assert name in params, f"run() lost the {name} parameter"
