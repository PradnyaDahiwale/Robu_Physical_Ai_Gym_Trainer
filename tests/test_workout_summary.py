"""Tests for the athlete-facing workout summary -- pure, no filesystem/camera."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.workout_summary import (_demo_pair, _improvement_line,
                                   render_summary, summarize_session)


def _session(*reps):
    return {"meta": {"session_id": "s1", "workout": "arms",
                     "started_at": "2026-08-23T19:34:25"},
            "reps": list(reps)}


def _rep(verdict="good", flags=None, rom=140.0, duration=3.0):
    return {"verdict": verdict, "flags": flags or [], "rom_deg": rom,
            "duration_s": duration}


def test_summarize_counts_good_reps_and_success_rate():
    s = summarize_session(_session(_rep("good"), _rep("good"), _rep("needs_work")))
    assert s["total_reps"] == 3
    assert s["good_reps"] == 2
    assert abs(s["success_rate"] - (2 / 3 * 100)) < 1e-9


def test_summarize_empty_session_has_no_rate():
    s = summarize_session(_session())
    assert s["total_reps"] == 0
    assert s["success_rate"] is None


def test_summarize_picks_most_common_flag():
    s = summarize_session(_session(
        _rep("needs_work", ["swinging"]),
        _rep("needs_work", ["swinging"]),
        _rep("needs_work", ["too_fast"]),
    ))
    assert s["top_flag"] == "swinging"


def test_improvement_line_reports_relative_percentage():
    line = _improvement_line(60.0, 40.0)
    assert "50%" in line
    assert "up" in line.lower()


def test_improvement_line_flags_a_decline():
    line = _improvement_line(30.0, 60.0)
    assert "down" in line.lower()


def test_improvement_line_is_none_without_a_previous_session():
    assert _improvement_line(60.0, None) is None


def test_improvement_line_is_none_when_previous_had_zero_good_reps_and_still_zero():
    assert _improvement_line(0.0, 0.0) is None


def test_improvement_line_credits_progress_from_zero():
    line = _improvement_line(20.0, 0.0)
    assert line is not None
    assert "progress" in line.lower()


def test_render_summary_zero_reps_says_so_plainly():
    current = {"workout": "arms", "started_at": "2026-08-23T19:34:25",
              "total_reps": 0, "good_reps": 0, "success_rate": None,
              "top_flag": None}
    text = render_summary(current, None)
    assert "no reps" in text.lower()


def test_render_summary_demo_pair_reads_as_60_percent_and_50_percent_improvement():
    """The exact sample the feature request asked for: 60% success, 50% improvement."""
    current, previous = _demo_pair()
    assert current["success_rate"] == 60.0
    text = render_summary(current, previous)
    assert "3 of 5 reps (60%)" in text
    assert "50%" in text
    assert "improvement" in text.lower()


def test_render_summary_includes_a_flag_tip_when_present():
    current = {"workout": "arms", "started_at": "2026-08-23T19:34:25",
              "total_reps": 5, "good_reps": 5, "success_rate": 100.0,
              "top_flag": "swinging"}
    text = render_summary(current, None)
    assert "upper arm still" in text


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
