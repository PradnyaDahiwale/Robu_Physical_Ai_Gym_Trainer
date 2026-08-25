"""GymMind AI -- bicep-curl rep counter (per-side, pure + deterministic).

Mirror of runtime/decision_engine/rep_counter.py, but keyed on elbow angle
instead of squat depth ratio, and tracked independently for the left and right
side (the far arm often occludes from the camera's viewpoint, so per-side is
the right unit of state).

State machine per side (bicep curl, elbow angle in degrees):
    NOT-IN-REP  --(elbow drops below extend_exit-hysteresis)--> IN-REP
    IN-REP      --(elbow drops below curl_enter)-------------->   reached_curl = True
    IN-REP + reached_curl --(elbow rises back above extend_exit)--> NOT-IN-REP  [REP counted]
    IN-REP too long                                              -> NOT-IN-REP  [rep dropped]

A rep is only counted if (a) the arm actually reached the "curled" region
(rejecting slight bobs) and (b) the peak ROM meets `min_rom_deg` and (c) the
rep duration is inside `min_duration_s..max_duration_s` (rejecting jerks and
stuck states).

Sides are labelled as the pose model labels them (anatomical left / right) --
in a mirror-facing view, the user's anatomical left arm appears on the right
side of the frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ArmRepConfig:
    curl_enter: float = 70.0        # elbow deg to consider "curled"
    extend_exit: float = 150.0      # elbow deg to consider "extended"
    hysteresis_deg: float = 10.0    # dead zone at extend edge (start of rep)
    min_rom_deg: float = 80.0       # reject shallow bobs as non-reps
    min_duration_s: float = 0.6     # reject jerks
    max_duration_s: float = 8.0     # sanity cap for stuck states


@dataclass
class ArmRepEvent:
    """One arm-rep event. Populated fields depend on `kind`."""
    kind: str                                  # "rep_completed" for now
    side: str                                  # "left" | "right"
    rep_count: int
    min_elbow_deg: float | None = None
    max_elbow_deg: float | None = None
    rom_deg: float | None = None
    duration_s: float | None = None
    max_shoulder_flexion_deg: float | None = None
    rep_start_t: float | None = None           # host-clock t at rep start (for fusion window)
    rep_end_t: float | None = None             # host-clock t at rep completion


@dataclass
class _SideState:
    """Per-side rep-tracking scratch. Reset at the end of each rep."""
    in_rep: bool = False
    reached_curl: bool = False
    rep_count: int = 0
    rep_start_t: float | None = None
    min_elbow: float = 180.0
    max_elbow: float = 0.0
    max_flexion: float = 0.0
    _prev_elbow: float | None = None    # last seen angle, survives rep boundaries


@dataclass
class ArmRepCounter:
    cfg: ArmRepConfig = field(default_factory=ArmRepConfig)
    _sides: dict[str, _SideState] = field(default_factory=lambda: {
        "left": _SideState(),
        "right": _SideState(),
    })

    @property
    def rep_count(self) -> dict[str, int]:
        return {side: s.rep_count for side, s in self._sides.items()}

    @property
    def total_reps(self) -> int:
        return sum(s.rep_count for s in self._sides.values())

    def update(self,
               elbow_deg: dict[str, float | None],
               flexion_deg: dict[str, float | None],
               t: float) -> list[ArmRepEvent]:
        """Feed one frame's per-side angles. Returns events fired this frame.

        Keys of `elbow_deg` and `flexion_deg`: "left", "right". Values may be
        None when the side is not visible / low-confidence -- such frames are
        simply skipped for that side.
        """
        events: list[ArmRepEvent] = []
        for side in ("left", "right"):
            events.extend(self._update_side(
                side, elbow_deg.get(side), flexion_deg.get(side), t))
        return events

    def _update_side(self, side: str, elbow: float | None,
                     flexion: float | None, t: float) -> list[ArmRepEvent]:
        if elbow is None:
            return []
        s = self._sides[side]
        c = self.cfg
        events: list[ArmRepEvent] = []

        start_thr = c.extend_exit - c.hysteresis_deg   # e.g. 140 deg

        if not s.in_rep:
            if elbow < start_thr:
                # Started dropping from extended -> begin a rep. Seed max_elbow
                # with the just-prior "resting" reading (if any) so ROM isn't
                # under-counted by whatever fraction of a sample we lag the
                # transition by.
                s.in_rep = True
                s.reached_curl = False
                s.rep_start_t = t
                s.min_elbow = elbow
                s.max_elbow = max(elbow, s._prev_elbow or elbow)
                s.max_flexion = flexion or 0.0
        else:
            # Accumulate across the rep.
            if elbow < s.min_elbow:
                s.min_elbow = elbow
            if elbow > s.max_elbow:
                s.max_elbow = elbow
            if flexion is not None and flexion > s.max_flexion:
                s.max_flexion = flexion
            if elbow < c.curl_enter:
                s.reached_curl = True

            # Rep ends when we return to extended AND actually reached the curl.
            if s.reached_curl and elbow > c.extend_exit:
                dur = t - (s.rep_start_t or t)
                rom = s.max_elbow - s.min_elbow
                if (rom >= c.min_rom_deg
                        and c.min_duration_s <= dur <= c.max_duration_s):
                    s.rep_count += 1
                    events.append(ArmRepEvent(
                        kind="rep_completed",
                        side=side,
                        rep_count=s.rep_count,
                        min_elbow_deg=round(s.min_elbow, 2),
                        max_elbow_deg=round(s.max_elbow, 2),
                        rom_deg=round(rom, 2),
                        duration_s=round(dur, 3),
                        max_shoulder_flexion_deg=round(s.max_flexion, 2),
                        rep_start_t=s.rep_start_t,
                        rep_end_t=t,
                    ))
                self._reset_side(s)
            elif not s.reached_curl and elbow > c.extend_exit:
                # We dipped below extend_exit-hysteresis but never made it to
                # curl territory -- treat as a rejected bob and reset so the
                # NEXT real curl starts fresh.
                self._reset_side(s)
            elif s.rep_start_t is not None and (t - s.rep_start_t) > c.max_duration_s:
                # Stuck too long in a rep -- drop it, don't count.
                self._reset_side(s)

        s._prev_elbow = elbow
        return events

    @staticmethod
    def _reset_side(s: _SideState) -> None:
        s.in_rep = False
        s.reached_curl = False
        s.rep_start_t = None
        s.min_elbow = 180.0
        s.max_elbow = 0.0
        s.max_flexion = 0.0

    def reset(self) -> None:
        for s in self._sides.values():
            self._reset_side(s)
            s.rep_count = 0
