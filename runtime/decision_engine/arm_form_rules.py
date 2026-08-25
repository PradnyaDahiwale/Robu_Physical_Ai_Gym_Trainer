"""GymMind AI -- rule-based arm-form scoring.

Consumes one ArmRepEvent (i.e. a completed rep) and returns a verdict with
zero or more form flags. Deliberately kept pure: no state, no time, no wall
clock -- so it's unit-testable and cheap to call from the coach loop.

Rules encoded (bicep curl):
  - shallow_rom   : rom_deg < full_rom_deg
  - swinging      : max_shoulder_flexion_deg >= swing_threshold_deg
  - too_fast      : duration_s < tempo_min_s
  - too_slow      : duration_s > tempo_max_s

Symmetry (left vs right ROM balance) is deliberately NOT scored here -- it
requires cross-rep history, so it lives in the history_report script.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .arm_rep_counter import ArmRepEvent


@dataclass
class ArmFormConfig:
    full_rom_deg: float = 120.0            # rom_deg below this -> shallow_rom
    # max_shoulder_flexion >= this -> swinging. Deliberately generous: a
    # resting/uncalibrated reading can already sit in the high-teens (see
    # vision/metrics.py::sagittal_flexion's azimuth-unknown fallback, which
    # over-reports swing as abduction/camera-angle unless the view is exactly
    # side-on and calibrated), so 25 deg left almost no headroom before the
    # limb turned red on ordinary upper-arm sway rather than real swinging.
    swing_threshold_deg: float = 35.0
    tempo_min_s: float = 1.2               # duration below this -> too_fast
    tempo_max_s: float = 5.0               # duration above this -> too_slow


@dataclass
class ArmFormVerdict:
    verdict: str                                 # "good" | "needs_work"
    flags: list[str] = field(default_factory=list)
    text: str = ""                               # one-line printable summary


def score_rep(rep: ArmRepEvent,
              cfg: ArmFormConfig | None = None) -> ArmFormVerdict:
    """Score a completed rep. Returns a verdict + list of form flags.

    A rep is "good" iff every rule passes. Any flag downgrades it to
    "needs_work"; multiple flags stack.
    """
    cfg = cfg or ArmFormConfig()
    flags: list[str] = []

    if rep.rom_deg is None or rep.rom_deg < cfg.full_rom_deg:
        flags.append("shallow_rom")

    if (rep.max_shoulder_flexion_deg is not None
            and rep.max_shoulder_flexion_deg >= cfg.swing_threshold_deg):
        flags.append("swinging")

    if rep.duration_s is not None:
        if rep.duration_s < cfg.tempo_min_s:
            flags.append("too_fast")
        elif rep.duration_s > cfg.tempo_max_s:
            flags.append("too_slow")

    verdict = "good" if not flags else "needs_work"
    text = f"{rep.side} rep {rep.rep_count}: {verdict}"
    if flags:
        text += f" ({', '.join(flags)})"
    return ArmFormVerdict(verdict=verdict, flags=flags, text=text)
