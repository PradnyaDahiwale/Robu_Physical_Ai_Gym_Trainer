"""Tests for arm form scoring rules -- pure, no camera/pose."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from runtime.decision_engine.arm_rep_counter import ArmRepEvent
from runtime.decision_engine.arm_form_rules import (ArmFormConfig,
                                                    ArmFormVerdict,
                                                    score_rep)


def _rep(rom=130.0, flexion=5.0, duration=2.5, side="right", n=1):
    return ArmRepEvent(
        kind="rep_completed", side=side, rep_count=n,
        min_elbow_deg=170.0 - rom, max_elbow_deg=170.0, rom_deg=rom,
        duration_s=duration, max_shoulder_flexion_deg=flexion,
    )


def test_good_rep_no_flags():
    v = score_rep(_rep())
    assert v.verdict == "good"
    assert v.flags == []
    assert "good" in v.text


def test_shallow_rom_flag():
    v = score_rep(_rep(rom=80.0))     # below full_rom_deg=120
    assert v.verdict == "needs_work"
    assert v.flags == ["shallow_rom"]


def test_swinging_flag():
    v = score_rep(_rep(flexion=ArmFormConfig().swing_threshold_deg + 5.0))
    assert v.verdict == "needs_work"
    assert v.flags == ["swinging"]


def test_too_fast_flag():
    v = score_rep(_rep(duration=0.8))
    assert v.verdict == "needs_work"
    assert v.flags == ["too_fast"]


def test_too_slow_flag():
    v = score_rep(_rep(duration=6.5))
    assert v.verdict == "needs_work"
    assert v.flags == ["too_slow"]


def test_multiple_flags_stack():
    v = score_rep(_rep(rom=70.0, flexion=ArmFormConfig().swing_threshold_deg + 5.0,
                       duration=0.7))
    assert v.verdict == "needs_work"
    assert set(v.flags) == {"shallow_rom", "swinging", "too_fast"}


def test_verdict_text_mentions_flags():
    v = score_rep(_rep(rom=60.0))
    assert "shallow_rom" in v.text
    assert "needs_work" in v.text


def test_none_rom_treated_as_shallow():
    """Defensive: if rom_deg is missing, we shouldn't call it a good rep."""
    ev = _rep(rom=130.0)
    ev.rom_deg = None
    v = score_rep(ev)
    assert "shallow_rom" in v.flags


def test_custom_config_thresholds():
    cfg = ArmFormConfig(full_rom_deg=100.0, tempo_max_s=10.0)
    v = score_rep(_rep(rom=110.0), cfg=cfg)   # would fail default 120°, passes 100°
    assert v.verdict == "good"
    v2 = score_rep(_rep(duration=8.0), cfg=cfg)  # tempo_max_s=10 -> still good
    assert v2.verdict == "good"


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
