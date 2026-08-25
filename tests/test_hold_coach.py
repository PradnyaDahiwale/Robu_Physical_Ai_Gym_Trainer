"""Tests for the isometric hold coach -- pure state machine, synthetic clock.

No camera, no voice, no wall clock: every test drives `update(in_position, t)` with
explicit timestamps, so timing behaviour is deterministic.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.decision_engine.hold_coach import (HoldCoach, HoldConfig,
                                                HoldPhase, in_hold_zone)
from vision.keypoints import KP, Keypoint
from vision.metrics import compute_arm_metrics
from tests.synth import make_arm_pose


def _run(coach, steps):
    """Feed (in_position, t) pairs, return the list of states."""
    return [coach.update(inp, t) for inp, t in steps]


def _speaks(states):
    return [s.speak for s in states if s.speak]


# --- Zone detection ---------------------------------------------------------

def test_curl_zone_uses_the_rep_counter_threshold():
    """'Locked at the target angle' must mean the same as the rep counter's curl."""
    cfg = HoldConfig()
    curled = compute_arm_metrics(make_arm_pose(cfg.curl_enter_deg - 15,
                                               cfg.curl_enter_deg - 15))
    mid = compute_arm_metrics(make_arm_pose(110.0, 110.0))
    assert in_hold_zone(curled) is True
    assert in_hold_zone(mid) is False


def test_one_curled_arm_is_enough():
    """Single-arm curls must still register: the working arm counts."""
    m = compute_arm_metrics(make_arm_pose(45.0, 170.0))
    assert in_hold_zone(m) is True


def test_missing_metrics_are_not_in_zone():
    """A lost keypoint must read as 'not holding', never freeze a countdown."""
    assert in_hold_zone(compute_arm_metrics({})) is False


# --- Settling: normal reps must NOT trigger a countdown ---------------------

def test_passing_through_at_tempo_does_not_start_a_countdown():
    """A normal rep touches the target angle briefly; that is not a hold."""
    coach = HoldCoach(HoldConfig(settle_s=0.45))
    states = _run(coach, [(False, 0.0), (True, 0.10), (True, 0.25),
                          (False, 0.40), (False, 1.00)])
    assert all(s.phase is not HoldPhase.COUNTING for s in states)
    assert _speaks(states) == []


def test_deliberate_pause_starts_the_countdown():
    coach = HoldCoach(HoldConfig(settle_s=0.45))
    states = _run(coach, [(True, 0.0), (True, 0.2), (True, 0.5)])
    assert states[-1].phase is HoldPhase.COUNTING
    assert states[-1].message == "HOLD"
    # Voice starts straight at the first number; the screen carries the word HOLD.
    assert states[-1].speak == "5"


# --- The countdown ----------------------------------------------------------

def test_counts_down_five_to_one_then_says_return():
    cfg = HoldConfig(settle_s=0.0, hold_s=5.0)
    coach = HoldCoach(cfg)
    t = 0.0
    spoken = []
    # 0.0 enters SETTLING; with settle_s=0 the next frame starts COUNTING.
    for i in range(70):
        t = i * 0.1
        s = coach.update(True, t)
        if s.speak:
            spoken.append(s.speak)
    assert spoken[0] == "5", "voice should open on the first number, not 'Hold'"
    assert "4" in spoken and "3" in spoken
    assert "2" in spoken and "1" in spoken
    assert spoken[-1] == "Return"
    # Each number announced exactly once.
    for n in ("5", "4", "3", "2", "1"):
        assert spoken.count(n) == 1, f"{n} spoken {spoken.count(n)} times"


def test_seconds_left_decreases_monotonically():
    coach = HoldCoach(HoldConfig(settle_s=0.0, hold_s=5.0))
    seen = []
    for i in range(60):
        s = coach.update(True, i * 0.1)
        if s.phase is HoldPhase.COUNTING:
            seen.append(s.seconds_left)
    assert seen == sorted(seen, reverse=True)
    assert seen[0] == 5
    assert seen[-1] == 1


def test_progress_runs_zero_to_one():
    coach = HoldCoach(HoldConfig(settle_s=0.0, hold_s=5.0))
    progress = []
    for i in range(60):
        s = coach.update(True, i * 0.1)
        if s.phase is HoldPhase.COUNTING:
            progress.append(s.progress)
    assert progress[0] < 0.05
    assert progress[-1] > 0.95
    assert all(0.0 <= p <= 1.0 for p in progress)


def test_hold_seconds_is_configurable():
    coach = HoldCoach(HoldConfig(settle_s=0.0, hold_s=3.0))
    first = None
    for i in range(50):
        s = coach.update(True, i * 0.1)
        if s.phase is HoldPhase.COUNTING and first is None:
            first = s.seconds_left
    assert first == 3


# --- Aborting ---------------------------------------------------------------

def test_leaving_the_zone_early_aborts_and_says_reset():
    cfg = HoldConfig(settle_s=0.0, hold_s=5.0, exit_grace_s=0.3)
    coach = HoldCoach(cfg)
    coach.update(True, 0.0)
    coach.update(True, 0.1)          # counting
    coach.update(False, 1.0)         # out, inside grace
    s = coach.update(False, 1.5)     # out beyond grace -> abort
    assert s.speak == "Reset"
    assert coach.phase is HoldPhase.IDLE


def test_brief_dropout_does_not_abort_the_hold():
    """One lost frame must not cancel a real hold -- that is what grace is for."""
    cfg = HoldConfig(settle_s=0.0, hold_s=5.0, exit_grace_s=0.3)
    coach = HoldCoach(cfg)
    coach.update(True, 0.0)
    coach.update(True, 0.1)
    coach.update(False, 0.2)         # single dropped frame
    s = coach.update(True, 0.3)      # back in zone
    assert s.phase is HoldPhase.COUNTING
    assert coach.phase is HoldPhase.COUNTING


# --- Release and re-arming --------------------------------------------------

def test_release_shows_return_then_returns_to_idle():
    cfg = HoldConfig(settle_s=0.0, hold_s=1.0, release_s=1.0)
    coach = HoldCoach(cfg)
    coach.update(True, 0.0)
    coach.update(True, 0.1)
    s = coach.update(True, 1.2)                 # countdown done
    assert s.phase is HoldPhase.RELEASE
    assert s.message == "RETURN"
    assert coach.update(True, 1.6).phase is HoldPhase.RELEASE
    assert coach.update(True, 2.5).phase is HoldPhase.IDLE


def test_does_not_immediately_recount_while_still_held():
    """After RETURN, staying in position must not start a second countdown.

    Otherwise the athlete gets an endless loop of countdowns without ever being
    told something new.
    """
    cfg = HoldConfig(settle_s=0.0, hold_s=1.0, release_s=0.5)
    coach = HoldCoach(cfg)
    for i in range(60):
        coach.update(True, i * 0.1)             # held the whole time
    assert coach.phase is not HoldPhase.COUNTING


def test_leaving_the_zone_rearms_for_the_next_rep():
    cfg = HoldConfig(settle_s=0.0, hold_s=1.0, release_s=0.5, exit_grace_s=0.2)
    coach = HoldCoach(cfg)
    coach.update(True, 0.0)
    coach.update(True, 0.1)
    coach.update(True, 1.2)                     # RELEASE
    coach.update(True, 1.9)                     # back to IDLE, disarmed
    coach.update(False, 2.0)
    coach.update(False, 2.5)                    # left the zone -> re-armed
    coach.update(True, 3.0)
    s = coach.update(True, 3.1)
    assert s.phase is HoldPhase.COUNTING, "should count again on the next hold"


def test_two_consecutive_holds_each_announce_fully():
    cfg = HoldConfig(settle_s=0.0, hold_s=1.0, release_s=0.3, exit_grace_s=0.2)
    coach = HoldCoach(cfg)
    spoken = []
    t = 0.0
    for _cycle in range(2):
        for _ in range(16):                     # in the zone
            s = coach.update(True, t)
            if s.speak:
                spoken.append(s.speak)
            t += 0.1
        for _ in range(6):                      # out, to re-arm
            s = coach.update(False, t)
            if s.speak:
                spoken.append(s.speak)
            t += 0.1
    assert spoken.count("1") == 2, "each hold should count all the way down"
    assert spoken.count("Return") == 2


# --- State surface ----------------------------------------------------------

def test_active_only_during_countdown_and_release():
    """`active` gates the overlay, so it must be False while merely settling."""
    coach = HoldCoach(HoldConfig(settle_s=0.5))
    assert coach.update(False, 0.0).active is False
    assert coach.update(True, 0.1).active is False       # settling
    assert coach.update(True, 0.7).active is True        # counting


def test_reset_clears_state():
    coach = HoldCoach(HoldConfig(settle_s=0.0))
    coach.update(True, 0.0)
    coach.update(True, 0.1)
    assert coach.phase is HoldPhase.COUNTING
    coach.reset()
    assert coach.phase is HoldPhase.IDLE


def test_idle_state_speaks_nothing():
    coach = HoldCoach()
    for i in range(20):
        assert coach.update(False, i * 0.1).speak is None
