"""GymMind AI -- isometric hold countdown overlay.

Draws the "HOLD 5..4..3" / "RETURN" cue over the video area. Shared by every view
so the cue looks identical in `--gui panel` and `--gui muscles` -- the hold state
machine lives in runtime/decision_engine/hold_coach.py and this only renders it.

Deliberately big and centred: the athlete is mid-effort, several feet from the
screen, and probably not wearing glasses. A ring drains anticlockwise as the hold
elapses so the remaining time is readable without parsing the digit.
"""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from vision.gui import ACCENT, BG_MAIN, GOOD, WARN, _load_font, _measure, _text

# Sized for a ~960px-wide video pane. Loaded once, like gui.py's fonts.
F_COUNT = _load_font(150, bold=True)
F_LABEL = _load_font(34, bold=True)
F_HINT = _load_font(16, semi=True)


def draw_hold(canvas: Image.Image, rect: tuple[int, int, int, int],
              state: Any) -> None:
    """Draw the hold cue inside `rect` (x, y, w, h) of the video area.

    No-op unless the hold is actually running, so callers can pass every frame.
    """
    if state is None or not getattr(state, "active", False):
        return

    rx, ry, rw, rh = rect
    cx, cy = rx + rw / 2.0, ry + rh / 2.0
    draw = ImageDraw.Draw(canvas, "RGBA")

    releasing = state.message == "RETURN"
    color = GOOD if releasing else WARN

    # Dim the video so the count reads against any background.
    draw.rectangle((rx, ry, rx + rw, ry + rh), fill=BG_MAIN + (120,))

    # Progress ring: full circle at the start, draining as the hold elapses.
    r = min(rw, rh) * 0.26
    box = (cx - r, cy - r, cx + r, cy + r)
    draw.arc(box, start=0, end=360, fill=(255, 255, 255, 45), width=12)
    if releasing:
        draw.arc(box, start=0, end=360, fill=color + (255,), width=12)
    else:
        # -90 puts the start at 12 o'clock; sweep shrinks as time runs out.
        sweep = max(0.0, min(1.0, 1.0 - float(state.progress)))
        if sweep > 0.004:
            draw.arc(box, start=-90, end=-90 + int(360 * sweep),
                     fill=color + (255,), width=12)

    if releasing:
        tw, th = _measure(F_LABEL, "RETURN")
        _text(draw, (cx, cy), "RETURN", F_LABEL, color + (255,), anchor="mm")
        _text(draw, (cx, cy + th), "lower under control", F_HINT,
              (255, 255, 255, 200), anchor="mt")
        return

    label = str(state.seconds_left)
    _text(draw, (cx, cy + 6), label, F_COUNT, color + (255,), anchor="mm")
    _text(draw, (cx, cy - r - 14), "HOLD", F_LABEL, (255, 255, 255, 235),
          anchor="mb")
    _text(draw, (cx, cy + r + 12), "keep the angle locked", F_HINT,
          (255, 255, 255, 190), anchor="mt")


def draw_hold_cv2(frame, state: Any) -> None:
    """cv2 fallback for the `--gui panel` overlay, which is cv2-drawn.

    Same information, plainer typography -- that legacy view composes with
    cv2.putText rather than Pillow, and converting it just for this would be a
    bigger change than the cue is worth.
    """
    if state is None or not getattr(state, "active", False):
        return
    import cv2
    h, w = frame.shape[:2]
    releasing = state.message == "RETURN"
    # cv2 is BGR; GOOD/WARN are RGB tuples from the palette.
    color = tuple(reversed(GOOD if releasing else WARN))
    text = "RETURN" if releasing else str(state.seconds_left)
    scale = 2.2 if releasing else 6.0
    thick = 4 if releasing else 10
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int(w / 2 - tw / 2), int(h / 2 + th / 2))
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 6, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)
    if not releasing:
        label = "HOLD"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        lorg = (int(w / 2 - lw / 2), int(h / 2 - th / 2) - 24)
        cv2.putText(frame, label, lorg, cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (0, 0, 0), 7, cv2.LINE_AA)
        cv2.putText(frame, label, lorg, cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255), 3, cv2.LINE_AA)
