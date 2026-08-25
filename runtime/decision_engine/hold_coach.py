"""GymMind AI -- isometric hold coach (WS-4).

Real strength coaching uses paused reps: get to the hard position, hold it, then
return under control. This watches for the athlete *locking* at the target angle
-- peak curl -- and runs a spoken countdown, the way a coach would.

Pure and deterministic in the same sense as rep_counter.py: no wall clock, no I/O.
Time arrives as a parameter, so the whole state machine is testable with synthetic
timestamps.

State machine:

    IDLE      --(in zone)-----------------> SETTLING
    SETTLING  --(stayed settle_s)---------> COUNTING   [say "Hold"]
    SETTLING  --(left zone)---------------> IDLE
    COUNTING  --(each new second)---------> COUNTING   [say "5".."1"]
    COUNTING  --(reached 0)---------------> RELEASE    [say "Return"]
    COUNTING  --(left zone early)---------> IDLE       [say "Reset"]
    RELEASE   --(release_s elapsed)-------> IDLE, disarmed
    (disarmed) --(left zone)--------------> armed again

Two details that matter in practice:

  SETTLING exists so normal-tempo reps don't trigger a countdown every time they
  pass through the target angle. Only a deliberate pause -- staying in the zone for
  settle_s -- starts the count. That is what makes it a *hold* detector rather than
  a rep detector.

  Disarming after RELEASE stops the countdown from restarting the instant it
  finishes while the athlete is still in position. They must leave the zone first,
  which is exactly what "return" asks them to do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class HoldPhase(str, Enum):
    IDLE = "idle"
    SETTLING = "settling"
    COUNTING = "counting"
    RELEASE = "release"


@dataclass
class HoldConfig:
    settle_s: float = 0.45      # time in the zone before the countdown starts
    hold_s: float = 5.0         # countdown length
    release_s: float = 1.6      # how long "RETURN" stays up
    exit_grace_s: float = 0.30  # tolerate a brief keypoint dropout mid-hold
    # Zone thresholds. Defaults mirror the rep counters so "the target angle" means
    # the same thing to both: a hold at peak curl is a hold at the angle that would
    # satisfy ArmRepConfig.curl_enter.
    curl_enter_deg: float = 70.0


@dataclass(frozen=True)
class HoldState:
    """One frame's hold status. `speak` is non-None only on the frame it changes."""
    phase: HoldPhase = HoldPhase.IDLE
    seconds_left: int = 0        # 5..0, for the big countdown number
    remaining_s: float = 0.0
    progress: float = 0.0        # 0..1 through the hold, for a ring
    message: str = ""            # "HOLD", "RETURN", "" -- ready to display
    speak: str | None = None     # utterance for VoiceCoach.say, else None

    @property
    def active(self) -> bool:
        """True when the overlay should be drawn at all."""
        return self.phase in (HoldPhase.COUNTING, HoldPhase.RELEASE)


def in_hold_zone(metrics, cfg: HoldConfig | None = None) -> bool:
    """Is the athlete at the target angle right now?

    Either elbow at or below the "curled" threshold -- whichever arm is working
    counts, so single-arm curls behave.

    Returns False when the metric is missing, so a lost keypoint reads as "not
    holding" rather than freezing a countdown on stale data.
    """
    cfg = cfg or HoldConfig()
    angles = [getattr(metrics, "l_elbow_angle_deg", None),
              getattr(metrics, "r_elbow_angle_deg", None)]
    angles = [a for a in angles if a is not None]
    if not angles:
        return False
    return min(angles) <= cfg.curl_enter_deg


@dataclass
class HoldCoach:
    """Tracks one athlete's hold state across frames."""
    cfg: HoldConfig = field(default_factory=HoldConfig)
    _phase: HoldPhase = HoldPhase.IDLE
    _t_zone_enter: float = 0.0     # when the current zone stay began
    _t_count_start: float = 0.0    # when the countdown began
    _t_release: float = 0.0        # when RELEASE began
    _t_left_zone: float | None = None   # first frame out of zone, for the grace
    _armed: bool = True            # False between RELEASE and leaving the zone
    _last_spoken: int = -1

    @property
    def phase(self) -> HoldPhase:
        return self._phase

    def reset(self) -> None:
        self._phase = HoldPhase.IDLE
        self._t_left_zone = None
        self._armed = True
        self._last_spoken = -1

    def update(self, in_position: bool, t: float) -> HoldState:
        """Advance one frame. `in_position` from in_hold_zone(); `t` monotonic."""
        # Grace tracking: a single dropped frame must not abort a real hold.
        if in_position:
            self._t_left_zone = None
        elif self._t_left_zone is None:
            self._t_left_zone = t
        left_for = 0.0 if self._t_left_zone is None else t - self._t_left_zone
        truly_out = (not in_position) and left_for >= self.cfg.exit_grace_s

        if truly_out:
            self._armed = True          # leaving the zone always re-arms

        if self._phase is HoldPhase.IDLE:
            if in_position and self._armed:
                self._phase = HoldPhase.SETTLING
                self._t_zone_enter = t
            return HoldState()

        if self._phase is HoldPhase.SETTLING:
            if truly_out:
                self._phase = HoldPhase.IDLE
                return HoldState()
            if t - self._t_zone_enter >= self.cfg.settle_s:
                self._phase = HoldPhase.COUNTING
                self._t_count_start = t
                first = int(math.ceil(self.cfg.hold_s))
                # Speak the first NUMBER, not a separate "Hold" -- VoiceCoach has a
                # single-slot queue, so an utterance followed ~0.1s later by the
                # first tick would simply cut the first one off. The screen carries
                # the word "HOLD"; the voice carries the count.
                self._last_spoken = first
                return HoldState(
                    phase=HoldPhase.COUNTING,
                    seconds_left=first,
                    remaining_s=self.cfg.hold_s,
                    message="HOLD",
                    speak=str(first),
                )
            return HoldState(phase=HoldPhase.SETTLING)

        if self._phase is HoldPhase.COUNTING:
            if truly_out:
                self._phase = HoldPhase.IDLE
                self._last_spoken = -1
                return HoldState(speak="Reset")
            remaining = self.cfg.hold_s - (t - self._t_count_start)
            if remaining <= 0.0:
                self._phase = HoldPhase.RELEASE
                self._t_release = t
                self._armed = False
                return HoldState(
                    phase=HoldPhase.RELEASE, seconds_left=0, remaining_s=0.0,
                    progress=1.0, message="RETURN", speak="Return",
                )
            secs = int(math.ceil(remaining))
            speak = None
            if secs != self._last_spoken:
                self._last_spoken = secs
                speak = str(secs)
            return HoldState(
                phase=HoldPhase.COUNTING, seconds_left=secs,
                remaining_s=remaining,
                progress=1.0 - remaining / self.cfg.hold_s,
                message="HOLD", speak=speak,
            )

        # RELEASE
        if t - self._t_release >= self.cfg.release_s:
            self._phase = HoldPhase.IDLE
            self._last_spoken = -1
            return HoldState()
        return HoldState(phase=HoldPhase.RELEASE, seconds_left=0, progress=1.0,
                         message="RETURN")
