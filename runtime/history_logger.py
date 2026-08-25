"""GymMind AI -- per-session JSONL history logger.

One workout session -> one file at `~/.aigym-history/<session_id>.jsonl`.
Each line is a self-contained JSON object with a "type" tag:

    {"type": "session_start", ...}
    {"type": "rep", ...}
    ...
    {"type": "session_end", ...}

`flush=True` after every write, so a force-kill (SIGKILL) loses at most the
session_end line -- all completed reps are already on disk. Append-only: two
concurrent processes with different session_ids will write to different files,
so there's no locking or coordination.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class HistoryLogger:
    """Append-only JSONL logger for one workout session.

    Parameters
    ----------
    workout : "arms" (etc.)
    dir : override the log directory (defaults to ~/.aigym-history/).
    **session_meta : extra fields (backend, source, camera, ...) stored on the
                     session_start line.
    """

    def __init__(self, workout: str, dir: Path | None = None,
                 **session_meta: Any) -> None:
        self.dir = Path(dir) if dir is not None else Path.home() / ".aigym-history"
        self.dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now()
        self.session_id = now.strftime("%Y-%m-%d_%H%M%S")
        # If two sessions start in the same second, disambiguate.
        path = self.dir / f"{self.session_id}.jsonl"
        if path.exists():
            path = self.dir / f"{self.session_id}_{now.microsecond}.jsonl"
            self.session_id = path.stem
        self.path = path
        self.workout = workout
        self._file = open(self.path, "w", encoding="utf-8")
        self._reps_by_side: dict[str, int] = {}
        self._session_start_t = time.monotonic()
        self._write({
            "type": "session_start",
            "session_id": self.session_id,
            "workout": workout,
            "started_at": now.isoformat(timespec="seconds"),
            **session_meta,
        })

    def _write(self, obj: dict[str, Any]) -> None:
        # Silently ignored after close(). The app closes the log when the athlete
        # presses finish, so that session_end lands on disk with the totals the
        # summary is showing -- and a late rep event arriving after that should not
        # crash the session on a closed file.
        if self._file.closed:
            return
        self._file.write(json.dumps(obj) + "\n")
        self._file.flush()

    def log_rep(self, rep: Any, verdict: Any,
                imu_confirmed_left: bool | None = None,
                imu_confirmed_right: bool | None = None,
                imu_source: str | None = None,
                set_index: int | None = None) -> None:
        """Log one completed rep + its form verdict.

        `rep` is duck-typed: any object with the ArmRepEvent fields set is fine
        (side, rep_count, min_elbow_deg, max_elbow_deg, rom_deg, duration_s,
        max_shoulder_flexion_deg). `verdict` needs `.verdict` (str) and
        `.flags` (list[str]). Loose typing lets a future workout type reuse this
        module later without pulling arm imports.

        `imu_confirmed_left/right` are optional: True means the glove on that
        side registered rep-scale motion during the rep window; False means it
        didn't; None means no data (glove not connected).

        `imu_source` records WHERE those samples came from -- "real", "fake" or
        "virtual" -- and is required to interpret the two flags above. A True
        from a "virtual" glove is not independent corroboration: those samples
        were derived from the same vision angles that detected the rep. Without
        this field a virtual session would be indistinguishable from a
        hardware one on disk, and tools/history_report.py would count echoes as
        confirmations.
        """
        side = getattr(rep, "side", None)
        if side is not None:
            self._reps_by_side[side] = getattr(rep, "rep_count", 0)
        self._write({
            "type": "rep",
            "session_id": self.session_id,
            "workout": self.workout,
            "side": side,
            "set_index": set_index,
            "rep_index": getattr(rep, "rep_count", None),
            "min_elbow_deg": getattr(rep, "min_elbow_deg", None),
            "max_elbow_deg": getattr(rep, "max_elbow_deg", None),
            "rom_deg": getattr(rep, "rom_deg", None),
            "duration_s": getattr(rep, "duration_s", None),
            "max_shoulder_flexion_deg": getattr(rep, "max_shoulder_flexion_deg", None),
            "verdict": getattr(verdict, "verdict", None),
            "flags": list(getattr(verdict, "flags", []) or []),
            "imu_confirmed_left": imu_confirmed_left,
            "imu_confirmed_right": imu_confirmed_right,
            "imu_source": imu_source,
        })

    def close(self) -> None:
        """Write session_end and close the file. Idempotent."""
        if self._file.closed:
            return
        try:
            self._write({
                "type": "session_end",
                "session_id": self.session_id,
                "workout": self.workout,
                "ended_at": datetime.now().isoformat(timespec="seconds"),
                "duration_s": round(time.monotonic() - self._session_start_t, 2),
                "total_reps": sum(self._reps_by_side.values()),
                "reps_per_side": dict(self._reps_by_side),
            })
        finally:
            self._file.close()

    def __enter__(self) -> "HistoryLogger":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
