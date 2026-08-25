#!/usr/bin/env python3
"""GymMind AI -- history report over saved workout sessions.

Reads every .jsonl under `~/.aigym-history/` (or --dir), aggregates per-session
and per-side stats over the last N days, and prints a text summary. Pass
--json to get a structured object instead.

Sessions that are still in progress (no session_end line, e.g. because the
process was killed) are handled fine: the reps are aggregated from the "rep"
lines directly.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


def _load_session(path: Path) -> dict[str, Any] | None:
    """Read one session's .jsonl. Returns a summary dict, or None if unreadable."""
    reps: list[dict[str, Any]] = []
    start: dict[str, Any] | None = None
    end: dict[str, Any] | None = None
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
                elif obj.get("type") == "session_end":
                    end = obj
                elif obj.get("type") == "rep":
                    reps.append(obj)
    except OSError:
        return None
    if start is None:
        return None
    return {"path": str(path), "start": start, "end": end, "reps": reps}


def _summarize(session: dict[str, Any]) -> dict[str, Any]:
    reps = session["reps"]
    per_side: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in reps:
        per_side[r.get("side") or "?"].append(r)
    roms = [r["rom_deg"] for r in reps if isinstance(r.get("rom_deg"), (int, float))]
    verdicts = Counter(r.get("verdict") for r in reps if r.get("verdict"))
    flags = Counter(f for r in reps for f in (r.get("flags") or []))
    started = session["start"].get("started_at", "")
    day = started[:10] if started else ""
    duration = (session["end"] or {}).get("duration_s") if session["end"] else None
    return {
        "session_id": session["start"].get("session_id"),
        "workout": session["start"].get("workout"),
        "day": day,
        "started_at": started,
        "duration_s": duration,
        "total_reps": len(reps),
        "reps_per_side": {side: len(rs) for side, rs in per_side.items()},
        "avg_rom_deg": round(statistics.mean(roms), 1) if roms else None,
        "avg_rom_per_side": {
            side: round(statistics.mean(
                [r["rom_deg"] for r in rs
                 if isinstance(r.get("rom_deg"), (int, float))]), 1)
            for side, rs in per_side.items()
            if any(isinstance(r.get("rom_deg"), (int, float)) for r in rs)
        },
        "verdicts": dict(verdicts),
        "flags": dict(flags),
    }


def _fmt_dur(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"


def _text_report(sessions: list[dict[str, Any]], days: int) -> str:
    if not sessions:
        return f"No sessions in the last {days} days.\n"
    lines: list[str] = []
    total_reps = sum(s["total_reps"] for s in sessions)
    lines.append(f"=== AI-Gym-Trainer history (last {days} days) ===")
    lines.append(f"Sessions: {len(sessions)}, total reps: {total_reps}")
    lines.append("")

    lines.append("Recent sessions (newest first):")
    for s in sessions:
        rs = "  ".join(f"{k}={v}" for k, v in sorted(s["reps_per_side"].items()))
        rom = f"avg ROM {s['avg_rom_deg']}°" if s["avg_rom_deg"] is not None else "avg ROM -"
        vstr = " ".join(f"{k}:{v}" for k, v in sorted(s["verdicts"].items())) or "-"
        fstr = ", ".join(f"{k}:{v}" for k, v in sorted(s["flags"].items())) or "-"
        lines.append(
            f"  {s['day']}  {s['workout']:6} {s['total_reps']:3d} reps  {rs}  {rom}  "
            f"duration {_fmt_dur(s['duration_s'])}   verdicts:{vstr}  flags:{fstr}"
        )
    lines.append("")

    # Symmetry across the last 3 sessions
    recent = sessions[:3]
    l_roms = [s["avg_rom_per_side"].get("left") for s in recent]
    r_roms = [s["avg_rom_per_side"].get("right") for s in recent]
    l_valid = [x for x in l_roms if x is not None]
    r_valid = [x for x in r_roms if x is not None]
    if l_valid and r_valid:
        l_avg = statistics.mean(l_valid)
        r_avg = statistics.mean(r_valid)
        diff_pct = (r_avg - l_avg) / max(1e-6, (l_avg + r_avg) / 2) * 100
        stronger = "right" if diff_pct > 0 else "left"
        lines.append(f"Symmetry (last {len(recent)} sessions, avg ROM):")
        lines.append(f"  Left arm  {l_avg:.1f}°")
        lines.append(f"  Right arm {r_avg:.1f}°   ({diff_pct:+.1f}% -- {stronger} stronger)")
        lines.append("")

    # Trend
    roms = [s["avg_rom_deg"] for s in reversed(sessions) if s["avg_rom_deg"] is not None]
    if roms:
        lines.append("Avg ROM per session (oldest -> newest):")
        lines.append("  " + "  ".join(f"{r:.0f}" for r in roms))
        lines.append("")

    # Global flag histogram
    global_flags: Counter = Counter()
    for s in sessions:
        global_flags.update(s["flags"])
    if global_flags:
        top = "  ".join(f"{k}({v})" for k, v in global_flags.most_common(6))
        lines.append(f"Most common form flags: {top}")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--dir", default=str(Path.home() / ".aigym-history"),
                    help="history directory (default: ~/.aigym-history/)")
    ap.add_argument("--days", type=int, default=14,
                    help="only include sessions from the last N days (default: 14)")
    ap.add_argument("--workout", default=None,
                    help="only include sessions for this workout (e.g. arms)")
    ap.add_argument("--json", action="store_true",
                    help="emit structured JSON instead of text")
    args = ap.parse_args()

    hist_dir = Path(args.dir)
    if not hist_dir.exists():
        print(f"no history dir at {hist_dir}", file=sys.stderr)
        return 1

    cutoff = datetime.now() - timedelta(days=args.days)
    summaries: list[dict[str, Any]] = []
    for path in sorted(hist_dir.glob("*.jsonl")):
        sess = _load_session(path)
        if not sess:
            continue
        started_raw = sess["start"].get("started_at", "")
        try:
            started = datetime.fromisoformat(started_raw)
        except ValueError:
            continue
        if started < cutoff:
            continue
        if args.workout and sess["start"].get("workout") != args.workout:
            continue
        summaries.append(_summarize(sess))

    summaries.sort(key=lambda s: s["started_at"], reverse=True)

    if args.json:
        print(json.dumps({"days": args.days, "sessions": summaries}, indent=2))
    else:
        print(_text_report(summaries, args.days), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
