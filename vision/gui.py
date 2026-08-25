"""AI Gym Trainer -- polished composite-frame UI.

Renders one 1280x720 frame per iteration for cv2.imshow("AI Gym Trainer", ...).

Design (clinical-dark palette):
  BG_MAIN     #0F1419   deep slate
  BG_PANEL    #171B21   right-panel base
  BG_CARD     #1F252E   card inserts
  ACCENT      #22D3EE   teal, active/highlight
  GOOD        #34D399   verdict = good
  WARN        #F59E0B   amber, borderline
  BAD         #EF4444   verdict = needs_work

Layout (1280 x 720):
  +------------------------------------+---------+
  |                                    |  brand  |
  |                                    +---------+
  |         video panel (960)          |  reps   |
  |         camera + skeleton          +---------+
  |         + angle badges             |  gauges |
  |         + verdict banner           +---------+
  |                                    |  verdict|
  |                                    +---------+
  |                                    | sparkln |
  |                                    +---------+
  |                                    |  flags  |
  +------------------------------------+---------+

All drawing goes through Pillow (anti-aliased typography, rounded rects,
arcs, sparkline segments). cv2 only converts BGR<->RGB and displays the
final frame. Fonts: Segoe UI on Windows; falls back to DejaVu Sans on
Linux (Debian ships it), else Pillow default (only if both are missing).
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from runtime.decision_engine.arm_form_rules import ArmFormConfig
from vision.keypoints import KP
from vision.metrics import ArmMetrics


# --- Layout constants ------------------------------------------------------
#
# UI_SCALE multiplies BOTH the fonts and the canvas. Scaling text alone would just
# squeeze the card stack -- the panel already asks for more height than it has, so
# bigger glyphs would push the last card out. Growing the canvas by the same factor
# keeps every proportion intact, and costs nothing visually because the window is
# resizable and the OS scales the composed frame anyway (a larger canvas actually
# looks sharper once upscaled to a monitor).
UI_SCALE = 1.35


def _s(px: int) -> int:
    """Scale a design pixel value. Used for every fixed dimension in this module."""
    return int(round(px * UI_SCALE))


CANVAS_W = _s(1280)
CANVAS_H = _s(720)
VIDEO_W = _s(960)
VIDEO_H = CANVAS_H
PANEL_W = CANVAS_W - VIDEO_W
PANEL_X = VIDEO_W

PAD = _s(14)                        # inner padding in the right panel


# --- Palette (RGB tuples; we build in RGB throughout, cv2 converts at end) --
BG_MAIN        = (15, 20, 25)
BG_PANEL       = (23, 27, 33)
BG_CARD        = (31, 37, 46)
BG_CARD_LIGHT  = (42, 50, 62)
FG_PRIMARY     = (243, 246, 249)
FG_SECONDARY   = (156, 163, 175)
FG_MUTED       = (107, 114, 128)
ACCENT         = (34, 211, 238)     # teal
ACCENT_DIM     = (14, 116, 144)
GOOD           = (52, 211, 153)
WARN           = (245, 158, 11)
BAD            = (239, 68, 68)
BORDER         = (38, 46, 57)


# --- Fonts (loaded once) ----------------------------------------------------
def _load_font(size: int, bold: bool = False, semi: bool = False,
               light: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    win_fonts = Path(r"C:\Windows\Fonts")
    if bold:
        candidates += [win_fonts / "segoeuib.ttf"]
    if semi:
        candidates += [win_fonts / "seguisb.ttf"]
    if light:
        candidates += [win_fonts / "segoeuil.ttf"]
    candidates += [
        win_fonts / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if bold else None,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for c in candidates:
        if c and c.exists():
            return ImageFont.truetype(str(c), size)
    return ImageFont.load_default()


# Every size is scaled by UI_SCALE, so raising that one constant enlarges the whole
# interface rather than only the parts someone remembered to change.
F_HERO     = _load_font(_s(54), bold=True)  # rep counts
F_HERO_SM  = _load_font(_s(42), bold=True)  # rep counts when the card is squeezed
F_H1       = _load_font(_s(22), semi=True)  # brand
F_H2       = _load_font(_s(18), semi=True)
F_BODY     = _load_font(_s(15))
F_BODY_B   = _load_font(_s(15), semi=True)
F_SMALL    = _load_font(_s(12))
F_MICRO    = _load_font(_s(11), semi=True)  # micro-caps for section labels
F_GAUGE_N  = _load_font(_s(28), bold=True)  # number inside a gauge
F_GAUGE_SM = _load_font(_s(19), bold=True)  # number inside a shrunken gauge
F_BANNER   = _load_font(_s(28), bold=True)  # verdict/summary headline


# --- Skeleton edges (video panel) -------------------------------------------
ARM_EDGES = {
    "left":  [(KP.L_SHOULDER, KP.L_ELBOW), (KP.L_ELBOW, KP.L_WRIST)],
    "right": [(KP.R_SHOULDER, KP.R_ELBOW), (KP.R_ELBOW, KP.R_WRIST)],
}
TORSO_EDGES = [
    (KP.L_SHOULDER, KP.R_SHOULDER),
    (KP.L_SHOULDER, KP.L_HIP), (KP.R_SHOULDER, KP.R_HIP),
    (KP.L_HIP, KP.R_HIP),
]
JOINT_KEYS = [KP.L_SHOULDER, KP.R_SHOULDER, KP.L_ELBOW, KP.R_ELBOW,
              KP.L_WRIST, KP.R_WRIST, KP.L_HIP, KP.R_HIP]

# Skeleton weight over the video. Heavier than the original 3/4px: at gym distance
# on a fullscreen-scaled window those read as hairlines.
TORSO_WIDTH = _s(5)
LIMB_WIDTH = _s(7)
JOINT_RADIUS = _s(7)


# --- Session state ---------------------------------------------------------
@dataclass
class SessionState:
    workout: str = "arms"
    t0: float = 0.0                                        # session start (absolute time.monotonic)
    last_verdict_side: str | None = None
    last_verdict_rep: int = 0
    last_verdict_verdict: str | None = None
    last_verdict_flags: list[str] = field(default_factory=list)
    last_verdict_t: float = -1e9
    last_verdict_imu_left: bool | None = None
    last_verdict_imu_right: bool | None = None
    # Provenance of the flags above: "real" | "fake" | "virtual" | None. Drives
    # whether the LAST REP card shows an IMU or a SIM chip -- a virtual glove's
    # samples are derived from the same angles that detected the rep, so calling
    # that "IMU confirmed" would overstate what happened.
    last_verdict_imu_source: str | None = None
    good_count: int = 0
    poor_count: int = 0
    imu_confirmed_count: int = 0                          # >=1 side IMU-confirmed
    total_reps: dict[str, int] = field(
        default_factory=lambda: {"left": 0, "right": 0})
    rom_history: dict[str, list[float]] = field(
        default_factory=lambda: {"left": [], "right": []})
    flag_counter: Counter = field(default_factory=Counter)
    recent_roms: deque = field(
        default_factory=lambda: deque(maxlen=10))

    def record_rep(self, rep: Any, verdict: Any, t_now: float,
                   imu_left: bool | None = None,
                   imu_right: bool | None = None,
                   imu_source: str | None = None) -> None:
        self.last_verdict_side = rep.side
        self.last_verdict_rep = rep.rep_count
        self.last_verdict_verdict = verdict.verdict
        self.last_verdict_flags = list(verdict.flags)
        self.last_verdict_t = t_now
        self.last_verdict_imu_left = imu_left
        self.last_verdict_imu_right = imu_right
        self.last_verdict_imu_source = imu_source
        if verdict.verdict == "good":
            self.good_count += 1
        else:
            self.poor_count += 1
        if imu_left or imu_right:
            self.imu_confirmed_count += 1
        self.total_reps[rep.side] = rep.rep_count
        if rep.rom_deg is not None:
            self.rom_history[rep.side].append(rep.rom_deg)
            self.recent_roms.append((rep.side, rep.rom_deg))
        for f in verdict.flags:
            self.flag_counter[f] += 1


# --- Pillow drawing helpers ------------------------------------------------

def _rrect(draw: ImageDraw.ImageDraw, box, radius, fill=None, outline=None,
           width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline,
                           width=width)


def _text(draw: ImageDraw.ImageDraw, xy, s, font, fill,
          anchor: str = "la") -> None:
    """Draw text with anchor. Anchor is a 2-char Pillow anchor spec."""
    draw.text(xy, s, font=font, fill=fill, anchor=anchor)


def _measure(font: ImageFont.FreeTypeFont, s: str) -> tuple[int, int]:
    l, t, r, b = font.getbbox(s)
    return r - l, b - t


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(max(0, seconds)), 60)
    return f"{m:02d}:{s:02d}"


def _fmt_deg(v: float | None) -> str:
    return f"{v:.0f}°" if v is not None else "—"


def _elbow_color(deg: float | None, swinging: bool) -> tuple[int, int, int]:
    if deg is None:
        return FG_MUTED
    if swinging:
        return BAD
    if deg < 60 or deg > 160:
        return GOOD
    return ACCENT


def video_rect(frame_w: int, frame_h: int, area_w: int = VIDEO_W,
               area_h: int = VIDEO_H) -> tuple[int, int, int, int]:
    """Aspect-preserving (x, y, w, h) for a camera frame inside a display area.

    Scaling a frame to fill an area of a different aspect ratio stretches the
    subject, and that is not a cosmetic problem: the skeleton, the joint dots and
    the angle badges are all placed by multiplying normalized keypoints by the
    drawn size, so a vertically stretched image shows limb angles that DISAGREE
    with the numbers in the panel beside them. The default capture is 1280x720
    (16:9) and this pane is 960x720 (4:3), so filling it stretched everything
    vertically by 1.33x.

    Letterboxing costs some screen area and keeps the geometry honest. Shared with
    the muscle view so both renderers place the video identically.
    """
    if frame_w <= 0 or frame_h <= 0:
        return (0, 0, area_w, area_h)
    s = min(area_w / frame_w, area_h / frame_h)
    w = max(1, int(round(frame_w * s)))
    h = max(1, int(round(frame_h * s)))
    return ((area_w - w) // 2, (area_h - h) // 2, w, h)


# --- Video panel: pose overlay ---------------------------------------------

def _draw_video_panel(canvas: Image.Image, camera_frame_rgb: np.ndarray,
                      pose: dict, metrics: ArmMetrics,
                      swinging_by_side: dict[str, bool]) -> tuple[int, int, int, int]:
    """Paste video and draw pose overlay in the left 960x720 region.

    Returns the letterboxed video rect, so overlays drawn afterwards (the hold
    countdown) land on the image rather than on the surrounding bars.
    """
    fh, fw = camera_frame_rgb.shape[:2]
    rx, ry, rw, rh = video_rect(fw, fh)
    scaled = cv2.resize(camera_frame_rgb, (rw, rh),
                        interpolation=cv2.INTER_LINEAR)
    canvas.paste(Image.fromarray(scaled), (rx, ry))

    draw = ImageDraw.Draw(canvas, "RGBA")

    def _pt(kp) -> tuple[int, int]:
        return (int(rx + kp.x * rw), int(ry + kp.y * rh))

    # Skeleton lines. Torso: default accent (teal). Arms: red if swinging.
    def _line(a, b, color, w=TORSO_WIDTH):
        if a in pose and b in pose and pose[a].ok and pose[b].ok:
            draw.line([_pt(pose[a]), _pt(pose[b])], fill=color, width=w)

    for a, b in TORSO_EDGES:
        _line(a, b, ACCENT + (220,))
    for side, edges in ARM_EDGES.items():
        color = BAD + (240,) if swinging_by_side.get(side) else GOOD + (230,)
        for a, b in edges:
            _line(a, b, color, w=LIMB_WIDTH)

    # Joint dots (only for the joints we actually care about).
    for k in JOINT_KEYS:
        if k in pose and pose[k].ok:
            x, y = _pt(pose[k])
            r = JOINT_RADIUS
            draw.ellipse((x - r, y - r, x + r, y + r),
                         fill=ACCENT + (255,), outline=BG_MAIN + (255,), width=2)

    # Angle badges near the elbows.
    for side, elb_deg, elb_kp in [
        ("left", metrics.l_elbow_angle_deg, KP.L_ELBOW),
        ("right", metrics.r_elbow_angle_deg, KP.R_ELBOW),
    ]:
        if elb_deg is None or elb_kp not in pose or not pose[elb_kp].ok:
            continue
        px, py = _pt(pose[elb_kp])
        label = _fmt_deg(elb_deg)
        tw, th = _measure(F_BODY_B, label)
        # A small rounded pill just to the right of the joint.
        pad_x, pad_y = 6, 3
        x0 = px + 12
        y0 = py - th // 2 - pad_y
        color = _elbow_color(elb_deg, swinging_by_side.get(side, False))
        _rrect(draw, (x0, y0, x0 + tw + pad_x * 2, y0 + th + pad_y * 2),
               radius=6, fill=BG_MAIN + (220,), outline=color + (255,),
               width=1)
        _text(draw, (x0 + pad_x, y0 + pad_y - 2), label, F_BODY_B,
              color, anchor="la")
    return (rx, ry, rw, rh)


def _draw_verdict_banner(canvas: Image.Image, session: SessionState,
                         t_now: float, duration_s: float = 1.6) -> None:
    """Sliding/fading colored banner across the top of the video panel."""
    if session.last_verdict_verdict is None:
        return
    dt = t_now - session.last_verdict_t
    if dt < 0 or dt > duration_s:
        return
    # 0..0.15 = slide-in, 0.15..1.0 = hold, 1.0..1.6 = fade out
    if dt < 0.15:
        alpha = int(255 * (dt / 0.15))
    elif dt < 1.0:
        alpha = 255
    else:
        alpha = int(255 * max(0.0, 1.0 - (dt - 1.0) / 0.6))

    color = GOOD if session.last_verdict_verdict == "good" else BAD
    banner_h = 66
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((0, 0, VIDEO_W, banner_h), fill=color + (min(alpha, 220),))
    # Accent strip along the bottom for polish.
    draw.rectangle((0, banner_h, VIDEO_W, banner_h + 3),
                   fill=color + (alpha,))
    # Text
    verdict_txt = ("GOOD REP" if session.last_verdict_verdict == "good"
                   else "NEEDS WORK")
    detail = (f" ·  {session.last_verdict_side} #"
              f"{session.last_verdict_rep}")
    if session.last_verdict_flags:
        detail += "  ·  " + ", ".join(session.last_verdict_flags[:3])
    _text(draw, (PAD, banner_h // 2), verdict_txt, F_BANNER,
          (255, 255, 255, alpha), anchor="lm")
    verdict_w, _ = _measure(F_BANNER, verdict_txt)
    _text(draw, (PAD + verdict_w + 12, banner_h // 2), detail,
          F_BODY_B, (255, 255, 255, alpha), anchor="lm")


def draw_summary_overlay(canvas: Image.Image, rect: tuple[int, int, int, int],
                         session: SessionState, sets: int = 0,
                         elapsed_s: float = 0.0) -> None:
    """Full workout summary, shown over the video once the athlete finishes.

    Drawn from SessionState alone -- the same numbers the panel showed all session,
    so the summary can never disagree with what was on screen. Averages are over
    reps that were actually LOGGED, which after the readiness gate means reps the
    viewpoint could support; a session may therefore total fewer reps than were
    performed, and that is the intended trade (see ADR-0014).
    """
    x, y, w, h = rect
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((x, y, x + w, y + h), fill=BG_MAIN + (238,))
    cx = x + w // 2

    total = sum(session.total_reps.values())
    good, poor = session.good_count, session.poor_count
    scored = max(1, good + poor)

    _text(draw, (cx, y + 54), "WORKOUT COMPLETE", F_BANNER, ACCENT, anchor="mm")
    _text(draw, (cx, y + 88), _fmt_time(elapsed_s) + "  ·  "
          + f"{sets} set{'s' if sets != 1 else ''}"
          + f"  ·  {total} rep{'s' if total != 1 else ''}",
          F_BODY_B, FG_SECONDARY, anchor="mm")

    # Headline tiles: total, per side, quality.
    top = y + 130
    tiles = [
        ("REPS", str(total), FG_PRIMARY),
        ("LEFT", str(session.total_reps.get("left", 0)), FG_PRIMARY),
        ("RIGHT", str(session.total_reps.get("right", 0)), FG_PRIMARY),
        ("GOOD FORM", f"{round(100 * good / scored)}%" if (good + poor) else "—",
         GOOD if good >= poor else WARN),
    ]
    tile_w = (w - PAD * 2) // len(tiles)
    for i, (label, value, colour) in enumerate(tiles):
        tx = x + PAD + tile_w * i + tile_w // 2
        _text(draw, (tx, top), label, F_MICRO, FG_MUTED, anchor="mm")
        _text(draw, (tx, top + 40), value, F_HERO_SM, colour, anchor="mm")

    # Range of motion per side: the number a lifter actually wants back.
    row = top + 104
    _text(draw, (x + PAD, row), "RANGE OF MOTION", F_MICRO, FG_MUTED, anchor="lt")
    row += 22
    for side in ("left", "right"):
        roms = session.rom_history.get(side) or []
        if roms:
            avg = sum(roms) / len(roms)
            text = f"avg {avg:.0f}°   best {max(roms):.0f}°   ({len(roms)} reps)"
            colour = FG_SECONDARY
        else:
            text = "no reps recorded"
            colour = FG_MUTED
        _text(draw, (x + PAD, row), side.upper(), F_MICRO, FG_MUTED, anchor="lt")
        _text(draw, (x + PAD + 54, row), text, F_BODY, colour, anchor="lt")
        row += 22

    # What went wrong, most common first. Empty is worth stating explicitly.
    row += 10
    _text(draw, (x + PAD, row), "FORM FLAGS", F_MICRO, FG_MUTED, anchor="lt")
    row += 22
    flags = session.flag_counter.most_common(4)
    if not flags:
        _text(draw, (x + PAD, row), "none — every logged rep was clean", F_BODY,
              GOOD, anchor="lt")
    else:
        worst = max(v for _f, v in flags)
        for flag, count in flags:
            _text(draw, (x + PAD, row), flag.replace("_", " "), F_BODY,
                  FG_SECONDARY, anchor="lt")
            bx0 = x + PAD + 150
            bx1 = x + w - PAD - 40
            _rrect(draw, (bx0, row + 4, bx1, row + 12), radius=3,
                   fill=BG_CARD_LIGHT + (255,))
            bw = max(6, int((bx1 - bx0) * count / worst))
            _rrect(draw, (bx0, row + 4, bx0 + bw, row + 12), radius=3,
                   fill=WARN + (255,))
            _text(draw, (x + w - PAD, row), str(count), F_MICRO, FG_PRIMARY,
                  anchor="rt")
            row += 22

    _text(draw, (cx, y + h - 26), "R  restart set     Q  quit", F_SMALL,
          FG_MUTED, anchor="mm")


def draw_controls_hint(canvas: Image.Image,
                       vid_rect: tuple[int, int, int, int],
                       paused: bool = False, area_w: int = VIDEO_W,
                       area_h: int = VIDEO_H) -> None:
    """The available keys, in the letterbox band. Muted -- reference, not decoration.

    Worth showing at all because these are the only way to drive a session and there
    is no other UI affordance for them; an unlabelled keyboard interface is a hidden
    one.
    """
    rx, ry, rw, rh = vid_rect
    band_top = ry + rh
    if area_h - band_top < 22:
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    cy = band_top + (area_h - band_top) // 2
    text = ("R restart set   ·   SPACE resume   ·   E finish   ·   Q quit"
            if paused else
            "R restart set   ·   SPACE stop   ·   E finish   ·   Q quit")
    _text(draw, (area_w - PAD, cy), text, F_MICRO, FG_MUTED, anchor="rm")


def draw_prep_overlay(canvas: Image.Image, rect: tuple[int, int, int, int],
                      state: Any) -> None:
    """A quiet centred message for the pre-set window, plus a final 5-1 countdown.

    Most of the prep window runs in the BACKGROUND: the athlete is walking to
    their mark and turning side-on, not reading a screen, so for most of it the
    only thing shown is what to DO:

        counting down     "IN POSITION"
        starting          "STARTING SET n"
        set finished      "SET n DONE"

    "IN POSITION" is shown throughout the countdown regardless of actual posture --
    the window always elapses (runtime/decision_engine/set_coach.py) -- but a real
    remaining blocker (uncalibrated camera, unusable view, arm not tracked) still
    surfaces as the secondary line below it, and suppresses the countdown digit
    (no point counting down to a set that can't start yet).

    In the last 5 seconds, a big digit (5, 4, 3, 2, 1) appears below the message
    so there's an unambiguous final cue right before the set starts.
    """
    if state is None or not getattr(state, "show_overlay", False):
        return
    x, y, w, h = rect
    draw = ImageDraw.Draw(canvas, "RGBA")
    # Light scrim only. The camera image stays visible, because "get in position" is
    # an instruction the athlete carries out by watching themselves in it.
    draw.rectangle((x, y, x + w, y + h), fill=BG_MAIN + (120,))
    cx, cy = x + w // 2, y + h // 2

    blocked = getattr(state, "blocked", False)
    reason = getattr(state, "block_reason", "")
    phase = str(getattr(getattr(state, "phase", None), "value", ""))
    waiting = blocked and phase == "prep" and bool(reason)

    msg = getattr(state, "message", "")
    colour = WARN if waiting else GOOD
    _text(draw, (cx, cy - 18), f"SET {getattr(state, 'set_index', 1)}", F_H2,
          ACCENT, anchor="mm")
    _text(draw, (cx, cy + 20), msg, F_BANNER, colour, anchor="mm")
    if waiting:
        _text(draw, (cx, cy + 56), reason, F_BODY_B, FG_SECONDARY, anchor="mm")
    target = getattr(state, "reps_target", 0)
    if target and phase == "prep":
        _text(draw, (cx, cy + 86), f"{target} reps this set", F_SMALL,
              FG_MUTED, anchor="mm")
    # Last 5 seconds of the prep window get a big visible digit, so the
    # athlete has a clear final heads-up right before the set starts.
    seconds_left = getattr(state, "seconds_left", 0)
    if phase == "prep" and not waiting and 1 <= seconds_left <= 5:
        _text(draw, (cx, cy + 130), str(seconds_left), F_HERO, ACCENT,
              anchor="mm")


def _draw_set_card(canvas: Image.Image, x, y, w, h, state: Any) -> None:
    """Which set, and how far through it. Replaces nothing -- purely additive.

    Laid out against the height it is GIVEN, not a hoped-for one: the rep count uses
    a body font rather than a heading, because at the allocator's minimum height a
    22px heading overflowed the card's bottom border and collided with the bar.
    """
    idx = getattr(state, "set_index", 1) if state else 1
    done = getattr(state, "reps_done", 0) if state else 0
    target = getattr(state, "reps_target", 0) if state else 0
    phase = str(getattr(getattr(state, "phase", None), "value", "")) if state else ""
    inner_y = _draw_card(canvas, x, y, w, h, f"SET {idx}")
    draw = ImageDraw.Draw(canvas)
    label = {"prep": "IN POSITION", "working": "WORKING",
             "done_set": "SET DONE", "complete": "COMPLETE"}.get(phase, "")
    colour = {"prep": WARN, "working": GOOD, "done_set": ACCENT,
              "complete": ACCENT}.get(phase, FG_MUTED)
    if target:
        _text(draw, (x + PAD, inner_y), f"{done}/{target} reps", F_BODY_B,
              FG_PRIMARY, anchor="lt")
    _text(draw, (x + w - PAD, inner_y), label, F_MICRO, colour, anchor="rt")
    if target:
        bar_y = y + h - 10
        bx0, bx1 = x + PAD, x + w - PAD
        _rrect(draw, (bx0, bar_y, bx1, bar_y + 5), radius=2, fill=BG_CARD_LIGHT)
        frac = min(1.0, done / target)
        if frac > 0:
            _rrect(draw, (bx0, bar_y, bx0 + int((bx1 - bx0) * frac), bar_y + 5),
                   radius=2, fill=GOOD)


def draw_setup_banner(canvas: Image.Image, area_w: int, text: str,
                      sub: str = "") -> None:
    """A prominent banner for setup problems the athlete must act on.

    Distinct from the muscle view's activation gate: that explains why a READOUT is
    missing, this asks the person to move the camera or themselves. It is deliberately
    hard to ignore, because a bad viewpoint silently produces confident nonsense --
    which is exactly how the session history filled up with impossible angles.
    """
    draw = ImageDraw.Draw(canvas, "RGBA")
    h = 58 if sub else 40
    draw.rectangle((0, 0, area_w, h), fill=WARN + (215,))
    draw.rectangle((0, h, area_w, h + 3), fill=WARN + (255,))
    _text(draw, (PAD, 10), text.upper(), F_BODY_B, (255, 255, 255), anchor="lt")
    if sub:
        _text(draw, (PAD, 32), sub, F_SMALL, (255, 255, 255), anchor="lt")


def draw_status_strip(canvas: Image.Image, vid_rect: tuple[int, int, int, int],
                      metrics: Any, fused: Any = None, fps: float = 0.0,
                      stale: bool = False, area_w: int = VIDEO_W,
                      area_h: int = VIDEO_H, gravity: Any = None) -> None:
    """A one-line provenance readout in the letterbox band below the video.

    Two jobs. It fills space that was simply dark -- a 16:9 capture in this 4:3
    pane leaves ~90px bands top and bottom -- and more importantly it answers "how
    much should I trust these numbers", which nothing on screen previously said:

      VIEW       how side-on the camera is, and therefore whether the sagittal
                 angles mean anything. This is the single largest error source in
                 the whole pipeline -- a camera in front of the athlete costs 60-70
                 deg of elbow angle -- so it earns a permanent chip.
      SMOOTH     whether the Kalman filter is running, and COASTING when a value
                 is being predicted through a pose dropout rather than measured.
      TILT       the calibrated camera tilt. Shown because the gravity reference
                 cannot distinguish a tilted camera from an athlete who calibrated
                 while leaning, so an implausible number here is the only clue that
                 trunk-lean readings are offset -- press 'c' to redo it.
      source     real / virtual / fake glove data.

    Drawn only when the band is tall enough; with a 4:3 camera there is no band and
    nothing is drawn, rather than covering the image.
    """
    rx, ry, rw, rh = vid_rect
    band_top = ry + rh
    band_h = area_h - band_top
    if band_h < 22:
        return
    draw = ImageDraw.Draw(canvas, "RGBA")
    cy = band_top + band_h // 2

    chips: list[tuple[str, tuple[int, int, int]]] = []
    quality = getattr(metrics, "view_quality", "unknown")
    azimuth = getattr(metrics, "view_azimuth_deg", None)
    if quality != "unknown":
        label = f"VIEW {azimuth:.0f}°" if azimuth is not None else "VIEW"
        colour = {"good": GOOD, "marginal": WARN}.get(quality, BAD)
        chips.append((f"{label} {quality.upper()}", colour))
    if stale:
        chips.append(("COASTING", WARN))
    if gravity is not None:
        if getattr(gravity, "calibrated", False):
            chips.append((f"TILT {gravity.tilt_deg:.0f}°",
                          WARN if gravity.steep else GOOD))
        else:
            chips.append(("LEVELLING…", FG_MUTED))
    src = getattr(fused, "source", None)
    if src == "virtual":
        chips.append(("GLOVES: SIM", WARN))
    elif src == "fake":
        chips.append(("GLOVES: FAKE", WARN))
    elif src == "real":
        chips.append(("GLOVES: REAL", GOOD))
    if fps > 0:
        chips.append((f"{fps:.0f} FPS", FG_MUTED))

    cx = PAD
    for text, color in chips:
        tw, th = _measure(F_MICRO, text)
        _rrect(draw, (cx, cy - th // 2 - 4, cx + tw + 16, cy + th // 2 + 4),
               radius=6, fill=BG_CARD + (255,), outline=color + (140,), width=1)
        _text(draw, (cx + 8, cy), text, F_MICRO, color, anchor="lm")
        cx += tw + 16 + 8
        if cx > area_w - 60:
            break


# --- Card stack allocation --------------------------------------------------
#
# Cards used to carry hard-coded pixel heights, stacked by adding them up and
# hoping the total came to less than 720. It didn't: the flags card's rows landed
# at y=722 on a 720px canvas. Hand-tuning seven constants until they fit is what
# produced that, and any future edit to any card would break it again.
#
# So the panel now declares what each card WANTS and the least it can live with,
# and the space is allocated once against the height actually available. Overflow
# becomes impossible by construction rather than by arithmetic that has to be
# re-checked by hand.

CARD_GAP = _s(8)


@dataclass
class Card:
    """One card's space requirements plus how to draw it into an allocated box."""
    key: str
    pref_h: int
    min_h: int
    draw: Any                      # (canvas, x, y, w, h) -> None

    def __post_init__(self) -> None:
        self.min_h = min(self.min_h, self.pref_h)


def allocate_heights(cards: list[Card], avail_h: int,
                     gap: int = CARD_GAP) -> list[int]:
    """Heights for a vertical stack that always fits in `avail_h`.

    Cards get their preferred height when there's room. When there isn't, the
    shortfall is taken from each card's slack (`pref_h - min_h`) in proportion, so
    the squeeze is spread rather than dumped entirely on whichever card happens to
    be last -- which is what turned the final card into a "+3 more" stub. If even
    the minimums don't fit, trailing cards are dropped (height 0) instead of being
    drawn off the edge, because a card the user cannot see is worse than one that
    is honestly absent.
    """
    if not cards:
        return []
    space = avail_h - gap * (len(cards) - 1)
    heights = [c.pref_h for c in cards]
    over = sum(heights) - space

    if over > 0:
        slack = [c.pref_h - c.min_h for c in cards]
        total_slack = sum(slack)
        if total_slack > 0:
            taken = 0
            for i, c in enumerate(cards):
                if slack[i] <= 0:
                    continue
                take = min(slack[i], int(round(over * slack[i] / total_slack)))
                heights[i] -= take
                taken += take
            # Rounding can leave a pixel or two; shave it off wherever slack remains.
            remaining = over - taken
            i = 0
            while remaining > 0 and i < len(cards):
                give = min(remaining, heights[i] - cards[i].min_h)
                if give > 0:
                    heights[i] -= give
                    remaining -= give
                i += 1
        # Still short even at minimums: drop from the end.
        while sum(h for h in heights if h) + gap * (
                max(0, len([h for h in heights if h]) - 1)) > avail_h:
            for i in range(len(heights) - 1, -1, -1):
                if heights[i]:
                    heights[i] = 0
                    break
            else:
                break
    elif over < 0:
        # Surplus goes to the LAST card that can use it, so the stack reaches the
        # bottom edge instead of leaving a ragged gap.
        heights[-1] += -over
    return heights


def draw_card_stack(canvas: Image.Image, x: int, y: int, w: int, avail_h: int,
                    cards: list[Card]) -> int:
    """Allocate and draw a vertical card stack. Returns the y after the stack."""
    for card, h in zip(cards, allocate_heights(cards, avail_h)):
        if h <= 0:
            continue                     # no room; drawn nowhere rather than off-canvas
        card.draw(canvas, x, y, w, h)
        y += h + CARD_GAP
    return y


# --- Right-panel sections --------------------------------------------------

def _draw_card(canvas: Image.Image, x, y, w, h, title: str | None) -> int:
    """Draw a card container. Returns the y-offset of usable content."""
    draw = ImageDraw.Draw(canvas)
    _rrect(draw, (x, y, x + w, y + h), radius=10, fill=BG_CARD,
           outline=BORDER, width=1)
    inner_y = y + PAD
    if title:
        _text(draw, (x + PAD, inner_y), title.upper(), F_MICRO,
              FG_MUTED, anchor="lt")
        inner_y += 18
        # subtle accent underline
        draw.rectangle((x + PAD, inner_y - 2, x + PAD + 22, inner_y - 1),
                       fill=ACCENT)
        inner_y += 6
    return inner_y


def _draw_brand(canvas: Image.Image, x, y, w, h, workout: str,
                t_now: float, session: "SessionState | None" = None) -> None:
    draw = ImageDraw.Draw(canvas)
    _rrect(draw, (x, y, x + w, y + h), radius=10, fill=BG_CARD,
           outline=BORDER, width=1)
    # Accent bar at left edge
    draw.rectangle((x, y + 10, x + 4, y + h - 10), fill=ACCENT)
    _text(draw, (x + 14, y + 12), "AI GYM TRAINER", F_H1,
          FG_PRIMARY, anchor="lt")
    _text(draw, (x + 14, y + 38), workout.upper(), F_SMALL, ACCENT,
          anchor="lt")
    # No elapsed-time clock. A running timer on screen invites the athlete to pace
    # against it, and it was the only remaining "timer text" in the UI; the session
    # duration is still recorded in history for anything that wants it.


BRAND_H = _s(66)


def arm_panel_cards(metrics: ArmMetrics, session: SessionState, fused: Any,
                    t_now: float, swinging: dict[str, bool],
                    swing_thr: float, set_state: Any = None) -> list[Card]:
    """The arms data column, as space requests rather than fixed heights.

    Shared by both renderers -- `--gui panel` and the muscle view's column A are
    literally this list -- so the two can't drift out of alignment with each other.
    Preferred heights are the tuned originals; minimums are what each card needs
    for its content to remain legible and inside its own border.
    """
    flag_rows = max(1, len(session.flag_counter.most_common(3)))
    return [
        Card("brand", BRAND_H, BRAND_H,
             lambda c, x, y, w, h: _draw_brand(c, x, y, w, h, session.workout,
                                               t_now, session=session)),
        Card("set", _s(72), _s(64),
             lambda c, x, y, w, h: _draw_set_card(c, x, y, w, h, set_state)),
        Card("reps", _s(140), _s(108),
             lambda c, x, y, w, h: _draw_reps_card(c, x, y, w, h, session)),
        Card("gauges", _s(172), _s(132),
             lambda c, x, y, w, h: _draw_gauges_card(c, x, y, w, h, metrics,
                                                     swinging, swing_thr)),
        Card("gloves", _s(78), _s(70),
             lambda c, x, y, w, h: _draw_gloves_card(c, x, y, w, h, fused)),
        Card("verdict", _s(88), _s(76),
             lambda c, x, y, w, h: _draw_last_verdict(c, x, y, w, h, session)),
        Card("sparkline", _s(74), _s(62),
             lambda c, x, y, w, h: _draw_sparkline_card(c, x, y, w, h, session)),
        # Flags asks for one row per flag, and refuses to shrink below two: it has
        # the most slack of any card, so a purely proportional squeeze took the most
        # from it and left a single row plus "+2 more" -- the least useful outcome.
        Card("flags", TITLE_H + flag_rows * _s(20) + _s(8),
             TITLE_H + min(2, flag_rows) * _s(20) + _s(8),
             lambda c, x, y, w, h: _draw_flags_card(c, x, y, w, h, session)),
    ]


# Measured from the font rather than hardcoded: the micro-caps size moves with
# UI_SCALE, and a fixed 18px title block overlapped the card body once it grew.
TITLE_H = PAD + _measure(F_MICRO, 'Xg')[1] + _s(14)


def _draw_reps_card(canvas: Image.Image, x, y, w, h, session: SessionState) -> None:
    """Left/right rep counts, with a good-vs-poor ratio bar beneath.

    The hero digits used to be drawn at a fixed 54px starting 12px below the title,
    occupying y+134..y+188 inside a 124px card whose GOOD/POOR labels sat at
    y+180 -- an 8px overlap that put the labels under the digits. The digit size is
    now chosen from the space actually allocated, so they cannot collide again.
    """
    inner_y = _draw_card(canvas, x, y, w, h, "REPS")
    draw = ImageDraw.Draw(canvas)
    label_h = 14
    bar_h = 6
    # Space left for the digits once the L/R labels and the ratio bar are reserved.
    hero_space = h - TITLE_H - label_h - bar_h - 22
    font = F_HERO if hero_space >= _measure(F_HERO, "0")[1] else F_HERO_SM
    col_w = (w - PAD * 2) // 2
    lx = x + PAD
    rx = x + PAD + col_w
    _text(draw, (lx, inner_y), "L", F_SMALL, FG_MUTED, anchor="lt")
    _text(draw, (rx, inner_y), "R", F_SMALL, FG_MUTED, anchor="lt")
    hero_y = inner_y + label_h
    _text(draw, (lx, hero_y), str(session.total_reps.get("left", 0)), font,
          FG_PRIMARY, anchor="lt")
    _text(draw, (rx, hero_y), str(session.total_reps.get("right", 0)), font,
          FG_PRIMARY, anchor="lt")
    # Good/Poor pill bar pinned to the bottom, below the digits rather than under.
    good = session.good_count
    poor = session.poor_count
    total = max(1, good + poor)
    bar_x0 = x + PAD
    bar_x1 = x + w - PAD
    bar_y = y + h - bar_h - 8
    good_w = int((bar_x1 - bar_x0) * good / total)
    _rrect(draw, (bar_x0, bar_y, bar_x1, bar_y + bar_h), radius=3,
           fill=BG_CARD_LIGHT)
    if good_w > 0:
        _rrect(draw, (bar_x0, bar_y, bar_x0 + good_w, bar_y + bar_h), radius=3,
               fill=GOOD)
    _text(draw, (bar_x0, bar_y - 4), f"GOOD {good}", F_SMALL, GOOD, anchor="lb")
    _text(draw, (bar_x1, bar_y - 4), f"POOR {poor}", F_SMALL,
          BAD if poor else FG_MUTED, anchor="rb")


def _draw_gauge(canvas: Image.Image, cx: int, cy: int, radius: int,
                deg: float | None, swinging: bool, label: str) -> None:
    """Circular progress gauge for a single elbow angle.

    Gauge fills as elbow curls in (low elbow_deg -> more fill). Sweep is
    270 deg with a gap at the top.
    """
    draw = ImageDraw.Draw(canvas)
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    arc_w = max(5, radius // 4)          # scale the stroke with the gauge
    # Background arc (270 degrees, gap at top).
    draw.arc(bbox, start=135, end=45, fill=BG_CARD_LIGHT, width=arc_w)
    # Foreground fill amount:
    #   elbow 180 (extended) -> 0% fill
    #   elbow 30  (curled)  -> 100% fill
    if deg is not None:
        frac = max(0.0, min(1.0, (180.0 - deg) / 150.0))
        if frac > 0.005:
            end = 135 + int(270 * frac)
            color = _elbow_color(deg, swinging)
            draw.arc(bbox, start=135, end=end, fill=color, width=arc_w)
    # Center number. The font follows the radius: at a squeezed radius the 28px
    # digits were wider than the arc they sit inside and collided with it.
    label_font = F_GAUGE_N if radius >= 32 else F_GAUGE_SM
    _text(draw, (cx, cy - 4), _fmt_deg(deg), label_font,
          FG_PRIMARY if deg is not None else FG_MUTED, anchor="mm")
    # Label above, clear of the arc's top gap.
    _text(draw, (cx, cy - radius - 4), label, F_SMALL, FG_MUTED, anchor="mb")


def _draw_gauges_card(canvas: Image.Image, x, y, w, h, metrics: ArmMetrics,
                      swinging: dict[str, bool], swing_threshold: float) -> None:
    """Two elbow gauges plus a shoulder-swing bar per side.

    The gauge radius follows the allocated height. Previously it was fixed at 36
    inside a fixed 156px card, which put the second swing bar's bottom at 373px in
    a card ending at 372 and made the LEFT/RIGHT captions overlap the title rule.
    """
    inner_y = _draw_card(canvas, x, y, w, h, "ELBOW  ·  SHOULDER SWING")
    caption_h = 14                      # LEFT / RIGHT above each gauge
    row_h = 14                          # one swing bar row
    bars_h = row_h * 2 + 8
    gauge_space = h - TITLE_H - caption_h - bars_h - 12
    gauge_r = max(22, min(36, gauge_space // 2))

    col_w = (w - PAD * 2) // 2
    lx = x + PAD + col_w // 2
    rx = x + w - PAD - col_w // 2
    gauge_cy = inner_y + caption_h + gauge_r
    _draw_gauge(canvas, lx, gauge_cy, gauge_r,
                metrics.l_elbow_angle_deg, swinging["left"], "LEFT")
    _draw_gauge(canvas, rx, gauge_cy, gauge_r,
                metrics.r_elbow_angle_deg, swinging["right"], "RIGHT")

    # Shoulder swing bars pinned above the card's bottom edge.
    draw = ImageDraw.Draw(canvas)
    bar_y = y + h - bars_h
    for i, (side, val) in enumerate([
        ("L", metrics.l_shoulder_flexion_deg),
        ("R", metrics.r_shoulder_flexion_deg),
    ]):
        row_y = bar_y + i * row_h
        _text(draw, (x + PAD, row_y), side, F_MICRO, FG_MUTED, anchor="lt")
        bar_x0 = x + PAD + 14
        bar_x1 = x + w - PAD - 34
        bar_w = bar_x1 - bar_x0
        _rrect(draw, (bar_x0, row_y + 2, bar_x1, row_y + 9),
               radius=3, fill=BG_CARD_LIGHT)
        if val is not None:
            frac = min(1.0, val / (swing_threshold * 2))
            fw = int(bar_w * frac)
            color = BAD if val >= swing_threshold else GOOD
            if fw > 0:
                _rrect(draw, (bar_x0, row_y + 2, bar_x0 + fw, row_y + 9),
                       radius=3, fill=color)
            _text(draw, (x + w - PAD, row_y), _fmt_deg(val),
                  F_MICRO, color, anchor="rt")
        else:
            _text(draw, (x + w - PAD, row_y), "—",
                  F_MICRO, FG_MUTED, anchor="rt")


def _draw_gloves_card(canvas: Image.Image, x, y, w, h, fused: Any) -> None:
    """Two rows (L, R): status dot, accel, gyro, grip. Shows disconnected
    when there's no glove data yet -- the app runs fine without gloves.

    The title names the SOURCE, because the same bars mean different things: real
    gloves are an independent measurement, "virtual" is computed from the camera's
    view of the arm, and "fake" is unrelated synthetic noise. A viewer who can't
    tell which they're looking at will read all three as sensor data.
    """
    source = getattr(fused, "source", None)
    title = "GLOVES"
    if source == "virtual":
        title = "GLOVES  ·  VIRTUAL (VISION)"
    elif source == "fake":
        title = "GLOVES  ·  FAKE (SYNTHETIC)"
    inner_y = _draw_card(canvas, x, y, w, h, title)
    draw = ImageDraw.Draw(canvas)
    if fused is None:
        _text(draw, (x + PAD, inner_y + 6), "no fusion source",
              F_SMALL, FG_MUTED, anchor="lt")
        return

    for i, side in enumerate(("left", "right")):
        state = fused.gloves.get(side)
        row_y = inner_y + i * 16
        # Status dot: green connected, grey disconnected.
        dot_color = GOOD if (state and state.connected) else FG_MUTED
        draw.ellipse((x + PAD, row_y + 3, x + PAD + 8, row_y + 11),
                     fill=dot_color)
        _text(draw, (x + PAD + 13, row_y + 1), side[0].upper(),
              F_MICRO, FG_MUTED, anchor="lt")

        # One line per side: label, bar and value INLINE. Stacking the label above
        # the bar needed 20px per row, which in the allocated height put the second
        # side's labels on top of the first side's bars.
        bar_w = 34
        bar_h = 5
        seg_x = x + PAD + 26
        seg_w = (w - PAD * 2 - 26) // 3
        for j, (label, val, norm, active_color) in enumerate(_glove_row_values(state)):
            sx = seg_x + j * seg_w
            _text(draw, (sx, row_y + 1), label, F_MICRO, FG_MUTED, anchor="lt")
            bx0 = sx + 22
            by0 = row_y + 4
            _rrect(draw, (bx0, by0, bx0 + bar_w, by0 + bar_h),
                   radius=2, fill=BG_CARD_LIGHT)
            if norm > 0:
                fw = int(bar_w * min(1.0, norm))
                _rrect(draw, (bx0, by0, bx0 + fw, by0 + bar_h),
                       radius=2, fill=active_color)
            _text(draw, (bx0 + bar_w + 3, row_y + 1), val,
                  F_MICRO, FG_SECONDARY, anchor="lt")


def _glove_row_values(state):
    """Return list of (label, display_text, norm 0..1, color) tuples for one
    glove row -- accel, gyro, grip. If state is missing / disconnected, we
    still return placeholder rows so layout stays consistent."""
    if state is None or not state.connected:
        return [
            ("ACC", "—", 0.0, FG_MUTED),
            ("GYR", "—", 0.0, FG_MUTED),
            ("GRP", "—", 0.0, FG_MUTED),
        ]
    accel_norm = min(1.0, (state.accel_g_mag - 0.5) / 3.0)   # 1g at rest -> ~0.17
    gyro_norm = min(1.0, state.gyro_dps_mag / 400.0)          # ~400 dps = full bar
    # A source without a pressure sensor reads "n/a", not 0% -- an empty bar would
    # otherwise claim the athlete isn't gripping. See GloveState.has_pressure.
    if not getattr(state, "has_pressure", True):
        grip_row = ("GRP", "n/a", 0.0, FG_MUTED)
    else:
        grip_norm = min(1.0, state.pressure_raw / 4095.0)
        grip_row = ("GRP", f"{int(grip_norm * 100)}%", grip_norm,
                    GOOD if grip_norm >= 0.15 else FG_MUTED)
    return [
        ("ACC", f"{state.accel_g_mag:.1f}g", accel_norm, ACCENT),
        ("GYR", f"{state.gyro_dps_mag:.0f}",  gyro_norm,
         BAD if state.gyro_dps_mag >= 60 else ACCENT),
        grip_row,
    ]


def _draw_last_verdict(canvas: Image.Image, x, y, w, h,
                       session: SessionState) -> None:
    inner_y = _draw_card(canvas, x, y, w, h, "LAST REP")
    draw = ImageDraw.Draw(canvas)
    if session.last_verdict_verdict is None:
        _text(draw, (x + PAD, inner_y + 8), "-- no reps yet --",
              F_BODY, FG_MUTED, anchor="lt")
        return
    color = GOOD if session.last_verdict_verdict == "good" else BAD
    # Colored pill for the verdict.
    pill_txt = session.last_verdict_verdict.upper()
    pw, ph = _measure(F_BODY_B, pill_txt)
    pill_x = x + PAD
    pill_y = inner_y + 2
    _rrect(draw, (pill_x, pill_y, pill_x + pw + 16, pill_y + ph + 8),
           radius=10, fill=color)
    _text(draw, (pill_x + 8, pill_y + 4), pill_txt, F_BODY_B,
          (255, 255, 255), anchor="lt")
    # Side + rep number to the right of the pill.
    _text(draw, (pill_x + pw + 22, pill_y + 4),
          f"{session.last_verdict_side} #{session.last_verdict_rep}",
          F_BODY, FG_SECONDARY, anchor="lt")
    # IMU chip on the far right of the header row. A virtual glove reads SIM, in
    # amber, because it restates the vision angles rather than corroborating them.
    side = session.last_verdict_side
    imu_flag = (session.last_verdict_imu_left if side == "left"
                else session.last_verdict_imu_right)
    derived = session.last_verdict_imu_source == "virtual"
    tag = "SIM" if derived else "IMU"
    imu_label = (f"{tag} +" if imu_flag else
                 (f"{tag} ?" if imu_flag is None else f"{tag} -"))
    if imu_flag is None:
        imu_color = FG_MUTED
    elif not imu_flag:
        imu_color = WARN
    else:
        imu_color = WARN if derived else GOOD
    iw, ih = _measure(F_MICRO, imu_label)
    ix = x + w - PAD - iw - 8
    iy = pill_y + 6
    _rrect(draw, (ix - 4, iy - 3, ix + iw + 4, iy + ih + 3),
           radius=6, fill=BG_CARD_LIGHT)
    _text(draw, (ix, iy), imu_label, F_MICRO, imu_color, anchor="lt")
    # Flags as compact chips on the second row.
    chip_y = pill_y + ph + 14
    chip_x = x + PAD
    for f in session.last_verdict_flags[:4]:
        fw, fh = _measure(F_SMALL, f)
        _rrect(draw, (chip_x, chip_y, chip_x + fw + 12, chip_y + fh + 6),
               radius=6, fill=BG_CARD_LIGHT, outline=BORDER)
        _text(draw, (chip_x + 6, chip_y + 2), f, F_SMALL, WARN,
              anchor="lt")
        chip_x += fw + 18
        if chip_x + 40 > x + w - PAD:
            break


def _draw_sparkline_card(canvas: Image.Image, x, y, w, h,
                         session: SessionState) -> None:
    inner_y = _draw_card(canvas, x, y, w, h, "ROM TREND")
    draw = ImageDraw.Draw(canvas)
    roms = [r for _, r in session.recent_roms]
    if len(roms) < 2:
        _text(draw, (x + PAD, inner_y + 8),
              "Complete more reps to see trend",
              F_SMALL, FG_MUTED, anchor="lt")
        return
    # Auto-scale the y-axis with a margin, kept separate from the DATA range: the
    # padded bounds position the line, but labelling them would report numbers no
    # rep ever had.
    lo_data, hi_data = min(roms), max(roms)
    lo = lo_data - 8
    hi = hi_data + 8
    plot_x0 = x + PAD
    plot_x1 = x + w - PAD
    plot_y0 = inner_y + 4
    plot_y1 = y + h - 20
    pw = plot_x1 - plot_x0
    ph = max(1, plot_y1 - plot_y0)

    def _pt(i, v):
        px = plot_x0 + (pw * i / (len(roms) - 1))
        py = plot_y1 - (ph * (v - lo) / (hi - lo))
        return (px, py)

    # Baseline line
    draw.line([(plot_x0, plot_y1), (plot_x1, plot_y1)],
              fill=BORDER, width=1)
    # Trend line
    pts = [_pt(i, v) for i, v in enumerate(roms)]
    draw.line(pts, fill=ACCENT, width=2)
    # Dots at each point, colored by that rep's side.
    for i, ((side, val), (px, py)) in enumerate(zip(session.recent_roms, pts)):
        color = ACCENT
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
    # Caption, not axis ticks. The previous version drew the padded bounds in the
    # bottom-left and bottom-right corners, where they read as the ENDS OF THE
    # X-AXIS (first and last rep) while actually being the y-range -- and neither
    # number was a real measurement. One labelled caption can't be misread.
    _text(draw, (plot_x0, plot_y1 + 4), f"{len(roms)} reps", F_SMALL,
          FG_MUTED, anchor="lt")
    _text(draw, (plot_x1, plot_y1 + 4), f"ROM {lo_data:.0f}–{hi_data:.0f}°",
          F_SMALL, FG_MUTED, anchor="rt")


def _draw_flags_card(canvas: Image.Image, x, y, w, h,
                     session: SessionState) -> None:
    """Top form flags, as many rows as the allocated height holds.

    The old fixed 68px card held a title plus ONE row while drawing up to three at
    20px each: the second spilled over the border and the third landed at y=722 on
    a 720px canvas. Rows are now drawn only where there is room, and anything left
    over is summarised as "+N more" rather than silently lost.
    """
    top = session.flag_counter.most_common(3)
    inner_y = _draw_card(canvas, x, y, w, h, "TOP FORM FLAGS")
    draw = ImageDraw.Draw(canvas)
    if not top:
        _text(draw, (x + PAD, inner_y + 2), "-- all clean so far --",
              F_SMALL, FG_MUTED, anchor="lt")
        return

    row_h = 20
    # Reserve a line for the "+N more" note only when it will actually be needed.
    capacity = max(0, (y + h - 8 - inner_y) // row_h)
    shown = top[:capacity]
    if len(shown) < len(top) and capacity > 0:
        shown = top[:max(0, capacity - 1)]
    dropped = len(top) - len(shown)

    max_count = max(v for _, v in top)
    bar_x0 = x + PAD + 90
    bar_x1 = x + w - PAD - 24
    bar_w = bar_x1 - bar_x0
    for i, (flag, count) in enumerate(shown):
        row_y = inner_y + i * row_h
        _text(draw, (x + PAD, row_y + 2), flag[:12], F_SMALL,
              FG_SECONDARY, anchor="lt")
        bw = max(6, int(bar_w * count / max_count))
        _rrect(draw, (bar_x0, row_y + 4, bar_x1, row_y + 12),
               radius=3, fill=BG_CARD_LIGHT)
        _rrect(draw, (bar_x0, row_y + 4, bar_x0 + bw, row_y + 12),
               radius=3, fill=WARN)
        _text(draw, (x + w - PAD, row_y + 2), str(count), F_MICRO,
              FG_PRIMARY, anchor="rt")
    if dropped > 0:
        _text(draw, (x + PAD, inner_y + len(shown) * row_h + 2),
              f"+{dropped} more", F_MICRO, FG_MUTED, anchor="lt")


# --- Public entry point ----------------------------------------------------

def render_app_frame(camera_frame: np.ndarray, pose: dict | None,
                     metrics: ArmMetrics, session: SessionState,
                     t_now: float,
                     fused: Any = None,
                     cfg: ArmFormConfig | None = None,
                     hold: Any = None,
                     fps: float = 0.0,
                     stale: bool = False,
                     gravity: Any = None,
                     setup_hint: str = "",
                     readiness: Any = None,
                     set_state: Any = None) -> np.ndarray:
    """Compose one 1280x720 BGR frame. Pure function -- inputs unchanged.

    `fused` is an optional runtime.fusion.FusedFrame. If provided, the GLOVES
    card is populated; otherwise it shows a disconnected placeholder.
    `hold` is an optional runtime.decision_engine.hold_coach.HoldState; when a
    hold countdown is running it is drawn over the video panel.
    `stale` says at least one angle is being coasted through a pose dropout rather
    than measured this frame, which the status strip surfaces.
    """
    cfg = cfg or ArmFormConfig()
    swing_thr = cfg.swing_threshold_deg
    swinging = {
        "left":  (metrics.l_shoulder_flexion_deg is not None
                  and metrics.l_shoulder_flexion_deg >= swing_thr),
        "right": (metrics.r_shoulder_flexion_deg is not None
                  and metrics.r_shoulder_flexion_deg >= swing_thr),
    }

    # Canvas built in RGB.
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_MAIN)

    # Convert incoming BGR camera frame to RGB for Pillow.
    camera_rgb = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)

    # Left: video + pose overlay + optional verdict banner.
    vid_rect = _draw_video_panel(canvas, camera_rgb, pose or {}, metrics, swinging)
    draw_status_strip(canvas, vid_rect, metrics, fused=fused, fps=fps,
                      stale=stale, gravity=gravity)
    finished = bool(getattr(set_state, "finished", False))
    if setup_hint and not finished:
        head = (readiness.reason if readiness is not None and readiness.reason
                else "fix the camera view")
        draw_setup_banner(canvas, VIDEO_W, head, setup_hint)
    if finished:
        # The workout is over: the summary replaces every live readout, because
        # a coaching cue about a rep that is no longer happening is noise.
        draw_summary_overlay(canvas, vid_rect, session,
                             sets=getattr(set_state, "set_index", 0),
                             elapsed_s=max(0.0, t_now - session.t0))
    else:
        draw_prep_overlay(canvas, vid_rect, set_state)
        draw_controls_hint(canvas, vid_rect,
                           paused=str(getattr(getattr(set_state, 'phase', None),
                                              'value', '')) == 'paused')
    _draw_verdict_banner(canvas, session, t_now)
    # Isometric hold countdown, if one is running. Anchored to the letterboxed
    # video rect, not the whole pane, so it centres on the image.
    from vision.hold_overlay import draw_hold
    draw_hold(canvas, vid_rect, hold)

    # Right: panel background + stacked cards.
    right_draw = ImageDraw.Draw(canvas)
    right_draw.rectangle((PANEL_X, 0, CANVAS_W, CANVAS_H), fill=BG_PANEL)

    x = PANEL_X + 10
    w = PANEL_W - 20
    draw_card_stack(canvas, x, 10, w, CANVAS_H - 20,
                    arm_panel_cards(metrics, session, fused, t_now, swinging,
                                    swing_thr, set_state=set_state))

    # Convert to BGR numpy for cv2.imshow.
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
