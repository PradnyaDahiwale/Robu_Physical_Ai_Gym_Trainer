"""GymMind AI -- set and rep structure with a prep window.

Real training is organised in sets, not an unbounded stream of reps. This drives
that structure:

    PREP     a countdown before the set, so the athlete can get into position.
             Shows "STARTING SET n" when it reaches zero.
    WORKING  reps are counted, up to reps_per_set.
    DONE_SET the set finished; a short beat, then PREP for the next set.

## The countdown only runs while the athlete is in position

`update(t, ready=...)` takes a readiness flag. When it is False the countdown
FREEZES rather than continuing, and `blocked` is True so the caller processes
nothing -- no reps counted, nothing logged.

That is deliberate and it is the whole point of the prep window. A countdown that
runs while the athlete is still walking to their mark would expire before they were
ready, and the alternative -- counting reps anyway -- is what filled this project's
history with reps recorded from impossible geometry. The prep window is where "are
we actually able to measure this person" gets answered, once, instead of being
re-litigated on every frame.

## Why reps are passed in rather than counted here

`ArmRepCounter` already owns rep detection and is per-side. This class only needs to
know how many reps the CURRENT SET has accumulated, so the caller passes that count
and this decides when the set is over. Keeping the two apart means neither has to
know the other's state machine, and this one stays pure.

Pure and deterministic in the same sense as hold_coach.py: time arrives as a
parameter, there is no wall clock and no I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class SetPhase(str, Enum):
    PREP = "prep"          # counting down to the start of a set
    WORKING = "working"    # reps are being counted
    DONE_SET = "done_set"  # set just finished, brief acknowledgement
    PAUSED = "paused"      # athlete stopped it deliberately
    COMPLETE = "complete"  # workout finished -- summary is shown


@dataclass
class SetConfig:
    reps_per_set: int = 5
    prep_s: float = 10.0
    # How long "SET COMPLETE" stays up before the next prep window.
    done_s: float = 3.0
    # 0 = keep going indefinitely, which is the sensible default for a training
    # tool: the athlete stops when they stop, not when a counter says so.
    total_sets: int = 0


@dataclass(frozen=True)
class SetState:
    """One frame's set status. `speak` is non-None only on the frame it changes."""
    phase: SetPhase = SetPhase.PREP
    set_index: int = 1               # 1-based
    reps_done: int = 0               # in the current set
    reps_target: int = 10
    seconds_left: int = 0            # prep countdown, for the big number
    remaining_s: float = 0.0
    progress: float = 0.0            # 0..1 through the prep window
    message: str = ""                # ready to display
    speak: str | None = None
    blocked: bool = False            # True => caller must not process this frame
    block_reason: str = ""

    @property
    def counting(self) -> bool:
        """Should rep detection run this frame?"""
        return self.phase is SetPhase.WORKING and not self.blocked

    @property
    def show_overlay(self) -> bool:
        return self.phase in (SetPhase.PREP, SetPhase.DONE_SET, SetPhase.PAUSED)

    @property
    def finished(self) -> bool:
        """Workout over -- the caller should show the summary and stop logging."""
        return self.phase is SetPhase.COMPLETE


@dataclass
class SetCoach:
    """Tracks set/rep structure across frames. Keep one per session."""
    cfg: SetConfig = field(default_factory=SetConfig)
    _phase: SetPhase = SetPhase.PREP
    _set_index: int = 1
    _reps_at_set_start: int = 0
    _t_prep_start: float | None = None
    _t_done: float = 0.0
    _last_spoken: int = -1
    _announced_set: int = 0
    _resume_phase: SetPhase | None = None

    @property
    def phase(self) -> SetPhase:
        return self._phase

    @property
    def set_index(self) -> int:
        return self._set_index

    def reset(self) -> None:
        self._phase = SetPhase.PREP
        self._set_index = 1
        self._reps_at_set_start = 0
        self._t_prep_start = None
        self._last_spoken = -1
        self._announced_set = 0
        self._resume_phase = None

    # -- athlete-driven controls -------------------------------------------
    # These are the only places phase changes for a reason other than time or reps,
    # so they are grouped and each records what it does to the CURRENT set. All are
    # idempotent, because they are driven by keypresses and a key can repeat.

    def restart_set(self, total_reps: int) -> None:
        """Throw away this set's reps and run its prep window again.

        `total_reps` is the session-wide count, which is what reps-in-this-set is
        measured against -- rebasing it here is what makes the set start from zero
        without the rep counter having to know anything about sets.
        """
        self._reps_at_set_start = total_reps
        self._phase = SetPhase.PREP
        self._t_prep_start = None
        self._last_spoken = -1
        # Re-announce, since this is a fresh attempt at the same set.
        self._announced_set = 0
        self._resume_phase = None

    def pause(self) -> None:
        """Stop. Remembers the phase so resume() puts us back where we were."""
        if self._phase in (SetPhase.PAUSED, SetPhase.COMPLETE):
            return
        self._resume_phase = self._phase
        self._phase = SetPhase.PAUSED

    def resume(self) -> None:
        """Carry on from wherever pause() was pressed."""
        if self._phase is not SetPhase.PAUSED:
            return
        self._phase = self._resume_phase or SetPhase.PREP
        self._resume_phase = None
        if self._phase is SetPhase.PREP:
            # Give the athlete the full window again rather than the remainder: they
            # stopped for a reason and are probably not on their mark any more.
            self._t_prep_start = None
            self._last_spoken = -1

    def toggle_pause(self) -> None:
        self.resume() if self._phase is SetPhase.PAUSED else self.pause()

    def finish(self) -> None:
        """End the workout. Terminal: the summary is shown from here on."""
        self._phase = SetPhase.COMPLETE
        self._resume_phase = None

    @property
    def paused(self) -> bool:
        return self._phase is SetPhase.PAUSED

    @property
    def finished(self) -> bool:
        return self._phase is SetPhase.COMPLETE

    def update(self, t: float, total_reps: int, ready: bool = True,
               block_reason: str = "") -> SetState:
        """Advance one frame.

        t           -- monotonic seconds.
        total_reps  -- reps counted since the session began (all sets, both sides).
        ready       -- is the athlete in a measurable position right now?
        block_reason-- why not, for display.
        """
        reps_done = max(0, total_reps - self._reps_at_set_start)
        target = self.cfg.reps_per_set

        if self._phase is SetPhase.COMPLETE:
            return SetState(phase=SetPhase.COMPLETE, set_index=self._set_index,
                            reps_done=reps_done, reps_target=target,
                            message="WORKOUT COMPLETE", blocked=True)

        if self._phase is SetPhase.PAUSED:
            # Deliberately stopped. Nothing is processed, and the set's progress is
            # held exactly as it was -- resume() picks up the same phase.
            return SetState(phase=SetPhase.PAUSED, set_index=self._set_index,
                            reps_done=reps_done, reps_target=target,
                            message="STOPPED", blocked=True,
                            block_reason="press resume to carry on")

        if self._phase is SetPhase.DONE_SET:
            if t - self._t_done >= self.cfg.done_s:
                self._begin_prep(t)
                return self._prep_state(t, reps_done=0, ready=ready,
                                        block_reason=block_reason)
            return SetState(phase=SetPhase.DONE_SET, set_index=self._set_index,
                            reps_done=reps_done, reps_target=target,
                            message=f"SET {self._set_index} DONE", blocked=True)

        if self._phase is SetPhase.PREP:
            return self._prep_state(t, reps_done, ready, block_reason)

        # WORKING
        if not ready:
            # Out of position mid-set: process nothing, but do NOT lose the set's
            # progress -- the athlete has done those reps.
            return SetState(phase=SetPhase.WORKING, set_index=self._set_index,
                            reps_done=reps_done, reps_target=target,
                            message="PAUSED", blocked=True,
                            block_reason=block_reason)
        if reps_done >= target:
            self._phase = SetPhase.DONE_SET
            self._t_done = t
            self._reps_at_set_start = total_reps
            finished = self._set_index
            if self.cfg.total_sets and finished >= self.cfg.total_sets:
                self._phase = SetPhase.COMPLETE
                return SetState(phase=SetPhase.COMPLETE, set_index=finished,
                                reps_done=reps_done, reps_target=target,
                                message="WORKOUT COMPLETE", blocked=True,
                                speak="Workout complete")
            self._set_index += 1
            return SetState(phase=SetPhase.DONE_SET, set_index=finished,
                            reps_done=reps_done, reps_target=target,
                            message=f"SET {finished} DONE", blocked=True,
                            speak=f"Set {finished} complete. Rest.")
        return SetState(phase=SetPhase.WORKING, set_index=self._set_index,
                        reps_done=reps_done, reps_target=target,
                        message=f"SET {self._set_index}")

    # -- prep window -------------------------------------------------------
    def _begin_prep(self, t: float) -> None:
        self._phase = SetPhase.PREP
        self._t_prep_start = t
        self._last_spoken = -1

    def _prep_state(self, t: float, reps_done: int, ready: bool,
                    block_reason: str) -> SetState:
        """The prep window: a HARD maximum wait, not a wait-until-ready.

        An earlier version froze the countdown whenever the athlete wasn't ready, on
        the reasoning that a timer shouldn't expire while they were still walking to
        their mark. In practice that made the app hang on "GET IN POSITION"
        indefinitely whenever any readiness check was even slightly too strict -- and
        one of them was. That readiness check no longer depends on posture at all
        (vision/readiness.py), but the same hard-timeout reasoning still applies to
        whatever CAN still block a set (an uncalibrated camera, an unusable view): a
        gate that can deadlock is worse than a gate that lets a few unmeasurable
        frames through, because the unmeasurable frames are ALREADY rejected further
        down: `SetState.counting` is false while blocked, and the per-side metric
        confidence gates each rep independently.

        So the window always elapses. `prep_s` is the longest the athlete will ever
        wait, and the set starts afterwards whether or not everything lined up.
        """
        target = self.cfg.reps_per_set
        announce = None
        if self._announced_set != self._set_index:
            self._announced_set = self._set_index
            announce = f"In position. Set {self._set_index}."

        # Start the clock on the first prep frame regardless of readiness.
        if self._t_prep_start is None:
            self._t_prep_start = t

        remaining = self.cfg.prep_s - (t - self._t_prep_start)
        if remaining <= 0.0:
            self._phase = SetPhase.WORKING
            self._last_spoken = -1
            return SetState(phase=SetPhase.WORKING, set_index=self._set_index,
                            reps_done=reps_done, reps_target=target,
                            message=f"STARTING SET {self._set_index}",
                            speak=f"Starting set {self._set_index}",
                            blocked=not ready, block_reason=block_reason)

        secs = int(math.ceil(remaining))
        speak = announce
        # Speak the last three seconds only: a ten-second count is chatter, and
        # VoiceCoach has a single-slot queue that would drop most of it anyway.
        if speak is None and secs != self._last_spoken and secs <= 3 and ready:
            speak = str(secs)
        if secs != self._last_spoken:
            self._last_spoken = secs
        return SetState(
            phase=SetPhase.PREP, set_index=self._set_index, reps_done=reps_done,
            reps_target=target, seconds_left=secs, remaining_s=remaining,
            progress=1.0 - remaining / self.cfg.prep_s,
            # What to DO, not how long is left. `seconds_left` is published for
            # anything that wants it; the renderer deliberately doesn't show it.
            # Always "IN POSITION" -- this no longer depends on posture (see
            # vision/readiness.py); a real remaining blocker (uncalibrated camera,
            # unusable view) still surfaces through `block_reason`.
            message="IN POSITION",
            blocked=True, block_reason=block_reason if not ready else "",
            speak=speak)
