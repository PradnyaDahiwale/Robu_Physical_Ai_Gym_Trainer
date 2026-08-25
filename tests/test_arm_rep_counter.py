"""Tests for arm rep counting -- pure logic, driven by synthetic angle sequences.

Runs with pytest OR standalone (`python3 tests/test_arm_rep_counter.py`).
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.decision_engine.arm_rep_counter import (ArmRepConfig, ArmRepCounter,
                                                     ArmRepEvent)


def _feed(counter: ArmRepCounter, angles: list[tuple[float | None, float | None]],
          flexion: list[tuple[float | None, float | None]] | None = None,
          dt: float = 0.1) -> list[ArmRepEvent]:
    """Feed synthetic (left, right) elbow angles at fixed dt. Return events."""
    events: list[ArmRepEvent] = []
    flexion = flexion or [(0.0, 0.0)] * len(angles)
    for i, ((le, re), (lf, rf)) in enumerate(zip(angles, flexion)):
        t = i * dt
        events.extend(counter.update(
            elbow_deg={"left": le, "right": re},
            flexion_deg={"left": lf, "right": rf},
            t=t,
        ))
    return events


def _full_rep(bottom: float = 40.0, top: float = 170.0, n: int = 12) -> list[float]:
    """A single elbow-angle sweep: top -> bottom -> top."""
    down = [top + (bottom - top) * i / n for i in range(n + 1)]
    up = [bottom + (top - bottom) * i / n for i in range(n + 1)]
    return down + up


# --------------------------------------------------------------- rep counter --

def test_single_full_rep_counts_right():
    c = ArmRepCounter()
    seq = _full_rep()
    # Feed on the right side only; left stays extended.
    angles = [(180.0, e) for e in seq]
    reps = [ev for ev in _feed(c, angles) if ev.kind == "rep_completed"]
    assert c.rep_count == {"left": 0, "right": 1}
    assert len(reps) == 1
    ev = reps[0]
    assert ev.side == "right"
    assert ev.rom_deg is not None and ev.rom_deg >= 100
    assert ev.min_elbow_deg is not None and ev.min_elbow_deg <= 45
    assert ev.max_elbow_deg is not None and ev.max_elbow_deg >= 145


def test_shallow_rep_does_not_count():
    """Elbow only dips to 100 -- above curl_enter=70, so no rep."""
    c = ArmRepCounter()
    seq = _full_rep(bottom=100.0)
    angles = [(180.0, e) for e in seq]
    _feed(c, angles)
    assert c.rep_count["right"] == 0


def test_bob_between_extend_and_curl_does_not_count():
    """Dips into rep territory (below extend_exit-hysteresis) but never reaches
    curl_enter=70. Should NOT count -- reached_curl gate."""
    c = ArmRepCounter()
    seq = _full_rep(bottom=90.0)   # never below curl_enter
    angles = [(180.0, e) for e in seq]
    _feed(c, angles)
    assert c.rep_count["right"] == 0


def test_three_reps_in_a_row():
    c = ArmRepCounter()
    seq = _full_rep() * 3
    angles = [(180.0, e) for e in seq]
    _feed(c, angles)
    assert c.rep_count["right"] == 3


def test_per_side_independence():
    """Only the left arm curls; right stays extended."""
    c = ArmRepCounter()
    seq = _full_rep()
    angles = [(e, 180.0) for e in seq]
    _feed(c, angles)
    assert c.rep_count == {"left": 1, "right": 0}


def test_none_frames_ignored():
    """Frames with elbow=None (side not visible) don't crash and don't advance."""
    c = ArmRepCounter()
    angles: list[tuple[float | None, float | None]] = [
        (180.0, 180.0), (None, None), (180.0, 100.0), (None, 60.0),
        (180.0, 40.0), (180.0, 100.0), (180.0, 170.0),
    ]
    events = _feed(c, angles, dt=0.2)   # dt=0.2 so the rep duration passes min_duration_s
    # Even with the None gaps, the accumulated min/max sees 40..170 and
    # duration is inside range -> should still count 1 rep.
    assert any(ev.kind == "rep_completed" for ev in events)


def test_too_fast_rep_dropped():
    """Full-ROM curl completed in 0.2 s -- min_duration_s=0.6, so drop it."""
    c = ArmRepCounter()
    seq = _full_rep()
    angles = [(180.0, e) for e in seq]
    _feed(c, angles, dt=0.005)  # ~0.13 s total, way under min_duration
    assert c.rep_count["right"] == 0


def test_max_shoulder_flexion_recorded():
    """The peak shoulder flexion seen during a rep is captured on the event."""
    c = ArmRepCounter()
    seq = _full_rep()
    angles = [(180.0, e) for e in seq]
    flex = [(0.0, 30.0 if 5 <= i <= 8 else 5.0) for i in range(len(seq))]
    events = _feed(c, angles, flexion=flex)
    reps = [ev for ev in events if ev.kind == "rep_completed"]
    assert reps and reps[0].max_shoulder_flexion_deg is not None
    assert reps[0].max_shoulder_flexion_deg >= 25


def test_stuck_state_dropped_after_timeout():
    """Elbow drops into rep territory but never returns -- eventually cleaned up."""
    c = ArmRepCounter()
    # Drop into "in rep" and hold at 40 forever. Feed 100 samples at dt=0.1 -> 10 s.
    angles: list[tuple[float | None, float | None]] = [(180.0, 40.0)] * 100
    _feed(c, angles)
    # Never returned to extended -> no rep counted, even after the max_duration_s
    # cleanup fires. (The state may cycle in/out of in_rep as the cleanup fires
    # and the next sample immediately re-enters, so we only assert the count.)
    assert c.rep_count["right"] == 0


# ------------------------------------------------------------- standalone ---
if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
