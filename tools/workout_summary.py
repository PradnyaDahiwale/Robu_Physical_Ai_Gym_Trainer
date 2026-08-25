#!/usr/bin/env python3
"""GymMind AI -- plain-language, athlete-facing workout summary.

tools/history_report.py is a developer's diagnostic dump: ROM figures, verdict
counters, flag histograms. This is the other direction -- take the last
couple of sessions and turn them into the two things an athlete actually
wants to know: how many reps were good, and is that getting better.

Same "don't claim more than the data supports" framing used throughout this
project (see vision/muscle_gui/REFERENCES.md's inferred/estimated/measured
grading): with no previous session, or a previous session with zero reps, the
improvement line is omitted rather than guessed at.

Run:
    python -m tools.workout_summary
    python -m tools.workout_summary --workout arms
    python -m tools.workout_summary --demo   # illustrative sample, not real data
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

FLAG_TIPS = {
    "shallow_rom": "curl a little deeper -- you're stopping short of a full range of motion",
    "swinging": "keep your upper arm still -- the swing is coming from your shoulder, not your elbow",
    "too_fast": "slow down a touch -- control the rep instead of rushing it",
    "too_slow": "you can move a little quicker without losing control",
}


def _load_session(path: Path) -> dict[str, Any] | None:
    """Read one session's .jsonl into {meta, reps}. None if unreadable/no start line."""
    reps: list[dict[str, Any]] = []
    start: dict[str, Any] | None = None
    try:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "session_start":
                    start = obj
                elif obj.get("type") == "rep":
                    reps.append(obj)
    except OSError:
        return None
    if start is None:
        return None
    return {"meta": start, "reps": reps}


def summarize_session(session: dict[str, Any]) -> dict[str, Any]:
    """Reduce one loaded session to the numbers a plain-language summary needs."""
    reps = session["reps"]
    meta = session["meta"]
    total = len(reps)
    good = sum(1 for r in reps if r.get("verdict") == "good")
    roms = [r["rom_deg"] for r in reps if isinstance(r.get("rom_deg"), (int, float))]
    durations = [r["duration_s"] for r in reps if isinstance(r.get("duration_s"), (int, float))]
    flags = Counter(f for r in reps for f in (r.get("flags") or []))
    return {
        "session_id": meta.get("session_id"),
        "workout": meta.get("workout"),
        "started_at": meta.get("started_at"),
        "total_reps": total,
        "good_reps": good,
        "success_rate": (good / total * 100.0) if total else None,
        "avg_rom_deg": round(statistics.mean(roms), 1) if roms else None,
        "avg_duration_s": round(statistics.mean(durations), 1) if durations else None,
        "top_flag": flags.most_common(1)[0][0] if flags else None,
    }


def _fmt_when(started_at: str | None) -> str:
    if not started_at:
        return "an unknown time"
    try:
        dt = datetime.fromisoformat(started_at)
    except ValueError:
        return started_at
    return dt.strftime("%b %d, %Y %I:%M %p").replace(" 0", " ")


def _improvement_line(rate: float, prev_rate: float | None) -> str | None:
    """One sentence comparing this session's success rate to the last one.

    None when there's nothing honest to say: no previous session, or a
    previous session that recorded zero reps (nothing to compare against).
    """
    if prev_rate is None:
        return None
    if prev_rate == 0:
        return ("Up from no good-form reps last time -- real progress."
                if rate > 0 else None)
    delta_pct = (rate - prev_rate) / prev_rate * 100.0
    if abs(delta_pct) < 1:
        return f"That's about the same as last time ({prev_rate:.0f}%)."
    if delta_pct > 0:
        return (f"That's up from {prev_rate:.0f}% last time -- "
                f"a {delta_pct:.0f}% improvement in good-form reps.")
    return (f"That's down from {prev_rate:.0f}% last time -- "
            f"worth tightening up form on the next set.")


def render_summary(current: dict[str, Any], previous: dict[str, Any] | None,
                   note: str = "") -> str:
    """Build the athlete-facing paragraph. Pure -- no I/O, easy to unit test."""
    workout_name = (current.get("workout") or "workout").title()
    lines = [f"=== Your Workout Summary -- {workout_name} -- "
             f"{_fmt_when(current.get('started_at'))} ===" + note, ""]

    total, good = current["total_reps"], current["good_reps"]
    if total == 0:
        lines.append("No reps were recorded in this session.")
        return "\n".join(lines) + "\n"

    rate = current["success_rate"]
    lines.append(f"You did {total} rep{'s' if total != 1 else ''} this session.")
    good_line = f"{good} of {total} reps ({rate:.0f}%) were good form"
    lines.append(good_line + (" -- nice work." if rate >= 50 else "."))

    prev_rate = previous["success_rate"] if previous and previous["total_reps"] else None
    improvement = _improvement_line(rate, prev_rate)
    if improvement:
        lines.append(improvement)

    if current.get("top_flag"):
        tip = FLAG_TIPS.get(current["top_flag"])
        if tip:
            lines.append("")
            lines.append("What to work on:")
            lines.append(f"  - {tip}")

    return "\n".join(lines) + "\n"


def _demo_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """Illustrative 60%-success / 50%-improvement sample -- NOT real session data.

    2 good of 5 (40%) last time, 3 good of 5 (60%) this time: (60-40)/40*100 =
    a clean 50% relative improvement, which is the exact pair the request
    asked to see rendered.
    """
    current = {
        "session_id": "demo-current", "workout": "arms",
        "started_at": "2026-08-23T19:34:25",
        "total_reps": 5, "good_reps": 3, "success_rate": 60.0,
        "avg_rom_deg": 138.4, "avg_duration_s": 3.1, "top_flag": "swinging",
    }
    previous = {
        "session_id": "demo-previous", "workout": "arms",
        "started_at": "2026-08-21T19:10:00",
        "total_reps": 5, "good_reps": 2, "success_rate": 40.0,
        "avg_rom_deg": 129.7, "avg_duration_s": 3.4, "top_flag": "swinging",
    }
    return current, previous


def _select_current_and_previous(hist_dir: Path, workout: str | None
                                 ) -> tuple[dict[str, Any] | None,
                                            dict[str, Any] | None, int]:
    """Newest session with >=1 rep is `current`, next such session is `previous`.

    Sessions with zero reps (e.g. the app was opened and closed without a set)
    are skipped for both slots -- there's nothing to summarize -- and counted
    so the caller can say so rather than silently picking an empty session.
    """
    candidates: list[dict[str, Any]] = []
    for path in sorted(hist_dir.glob("*.jsonl"), reverse=True):
        session = _load_session(path)
        if session is None:
            continue
        if workout and session["meta"].get("workout") != workout:
            continue
        candidates.append(summarize_session(session))

    candidates.sort(key=lambda s: s.get("started_at") or "", reverse=True)
    skipped = sum(1 for s in candidates if s["total_reps"] == 0)
    with_reps = [s for s in candidates if s["total_reps"] > 0]
    current = with_reps[0] if with_reps else None
    previous = with_reps[1] if len(with_reps) > 1 else None
    return current, previous, skipped


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(Path.home() / ".aigym-history"),
                    help="history directory (default: ~/.aigym-history/)")
    ap.add_argument("--workout", default=None,
                    help="only consider sessions for this workout (e.g. arms)")
    ap.add_argument("--demo", action="store_true",
                    help="print an illustrative 60%%-success/50%%-improvement "
                         "sample instead of reading real history")
    args = ap.parse_args()

    if args.demo:
        current, previous = _demo_pair()
        print(render_summary(current, previous, note=" [SAMPLE -- illustrative, not real data]"),
              end="")
        return 0

    hist_dir = Path(args.dir)
    if not hist_dir.exists():
        print(f"no history dir at {hist_dir}", file=sys.stderr)
        return 1

    current, previous, skipped = _select_current_and_previous(hist_dir, args.workout)
    if current is None:
        print("No completed reps found in any saved session.", file=sys.stderr)
        return 1

    note = (f" ({skipped} empty session{'s' if skipped != 1 else ''} skipped)"
            if skipped else "")
    print(render_summary(current, previous, note=note), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
