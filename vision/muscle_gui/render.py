"""GymMind AI -- muscle-map renderer.

Composes one 1600x720 BGR frame for cv2.imshow. Same argument shape as
vision/gui.py:render_app_frame() so vision/coach_app.py can swap the two on a
single branch, but a WIDER canvas: the anatomy figures are an addition to the
existing UI, not a replacement for it, so they get their own column rather than
displacing reps, gauges, verdicts or trends.

Layout (1600 x 720):
  +--------------------------+--------------+--------------+
  |                          |    brand     |    brand     |
  |                          +--------------+--------------+
  |   clean camera view      | reps / count | FRONT  BACK  |
  |   960x720, exactly 4:3   +--------------+ anatomy      |
  |   so it fills with no    | gauges       | figures      |
  |   letterbox              +--------------+              |
  |   + faint skeleton       | gloves       |              |
  |                          +--------------+--------------+
  |                          | last verdict | target lists |
  |                          +--------------+--------------+
  |                          | ROM trend    | colour key + |
  |                          +--------------+ disclosure   |
  |                          | form flags   |              |
  +--------------------------+--------------+--------------+

Design notes:

  Column A is vision/gui.py's existing panel, drawn by ITS OWN card functions at a
  different x -- not a reimplementation. Reps, tempo gauges, glove state, verdicts,
  ROM sparkline and form flags behave exactly as in `--gui panel`.

  No muscle shapes on the video. An earlier version drew activation-shaded
  polygons over the live image; procedurally deforming a muscle to arbitrary poses
  produced overlapping blobs that read as mush, and got worse whenever a keypoint
  sat near the frame edge. The anatomy column carries the muscle information
  instead, and the video is left clean apart from a faint skeleton so the user can
  still see that tracking is alive.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from vision.gui import (ACCENT, BAD, BG_CARD, BG_CARD_LIGHT, BG_MAIN, BG_PANEL,
                        BORDER, BRAND_H, CANVAS_H, F_BODY_B, F_H1, F_H2,
                        F_MICRO, F_SMALL, FG_MUTED, FG_PRIMARY, FG_SECONDARY,
                        GOOD, PAD, WARN, arm_panel_cards, draw_card_stack,
                        draw_controls_hint, draw_prep_overlay,
                        draw_setup_banner, draw_status_strip,
                        draw_summary_overlay, _draw_card, _draw_gloves_card,
                        _measure, _rrect, _s, _text)
from vision.gui import _draw_brand as _draw_session_brand
from vision.gui import video_rect as gui_video_rect
from vision.keypoints import KP
from vision.metrics import angle_from_vertical
from vision.hold_overlay import draw_hold
from runtime.decision_engine.arm_form_rules import ArmFormConfig
from . import anatomy, body_chart as bc, load_points as lp
from .activation import Activation, PhaseTracker, compute_activations, summarize

# Muscle-view canvas is WIDER than gui.py's 1280: the anatomy column is additive.
# Scaled by vision/gui.UI_SCALE along with everything else, so the three columns
# keep their proportions as the text grows.
CANVAS_W = _s(1600)
VIDEO_W = _s(960)
COL_W = _s(320)                   # each panel column, same width as gui.py's panel
COL_A_X = VIDEO_W                 # existing data cards
COL_B_X = VIDEO_W + COL_W         # anatomy figures

# Activation ramp: low = dim teal, mid = amber, peak = red. Grey is reserved for
# "no data" so an ungated frame is never confusable with a genuinely idle muscle.
_RAMP = (
    (0.00, (28, 62, 74)),
    (0.35, (34, 211, 238)),
    (0.70, (245, 158, 11)),
    (1.00, (239, 68, 68)),
)
NO_DATA = (78, 84, 94)

# Bone lines drawn over the video, grouped so each group can be coloured by its
# own fault state. Not muscle representation -- this is the form feedback that
# vision/gui.py's video panel has always shown (red limb on a swing), kept when the
# muscle polygons were removed.
BONE_GROUPS = {
    "torso": ((KP.L_SHOULDER, KP.R_SHOULDER), (KP.L_SHOULDER, KP.L_HIP),
              (KP.R_SHOULDER, KP.R_HIP), (KP.L_HIP, KP.R_HIP)),
    "arm_left": ((KP.L_SHOULDER, KP.L_ELBOW), (KP.L_ELBOW, KP.L_WRIST)),
    "arm_right": ((KP.R_SHOULDER, KP.R_ELBOW), (KP.R_ELBOW, KP.R_WRIST)),
}

JOINT_DOTS = (KP.L_SHOULDER, KP.R_SHOULDER, KP.L_ELBOW, KP.R_ELBOW,
              KP.L_WRIST, KP.R_WRIST, KP.L_HIP, KP.R_HIP)

# Skeleton line weight over the video. Tuned for the 1600x720 canvas being scaled
# down again by the OS to fit a monitor: thin strokes that looked fine at 1:1 turn
# into faint hairlines once fullscreen scaling is applied, so these are heavier
# than gui.py's originals. Faulted limbs are drawn heavier still, so the cue does
# not depend on hue alone.
BONE_WIDTH = _s(6)
BONE_WIDTH_FAULT = _s(10)
JOINT_RADIUS = _s(7)


def activation_color(level: float | None) -> tuple[int, int, int]:
    """Interpolate the activation ramp. None -> the reserved no-data grey."""
    if level is None:
        return NO_DATA
    level = max(0.0, min(1.0, level))
    for i in range(len(_RAMP) - 1):
        t0, c0 = _RAMP[i]
        t1, c1 = _RAMP[i + 1]
        if level <= t1:
            span = t1 - t0 or 1.0
            f = (level - t0) / span
            return tuple(int(c0[j] + (c1[j] - c0[j]) * f) for j in range(3))
    return _RAMP[-1][1]


def trunk_lean_from_pose(pose: dict,
                         up: tuple[float, float] = (0.0, -1.0)) -> float | None:
    """Torso lean from vertical, reusing vision/metrics.angle_from_vertical.

ArmMetrics carries no trunk angle, but the muscle view needs one for the
    isometric trunk stabilizers (abdominals), so it is derived here from the same
    keypoints. `up` is the gravity reference, so a floor-mounted camera doesn't read
    an upright athlete as leaning (vision/camera_pose.py).
    """
    ls, rs = pose.get(KP.L_SHOULDER), pose.get(KP.R_SHOULDER)
    lh, rh = pose.get(KP.L_HIP), pose.get(KP.R_HIP)
    if not all(k is not None and k.ok for k in (ls, rs, lh, rh)):
        return None
    sh_mid = ((ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0)
    hip_mid = ((lh.x + rh.x) / 2.0, (lh.y + rh.y) / 2.0)
    return angle_from_vertical(top=sh_mid, bottom=hip_mid, up=up)


# --- Video panel ------------------------------------------------------------

def _video_rect(frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Letterbox rect (x, y, w, h) for the camera frame inside the video area.

    Delegates to vision/gui.py:video_rect so both renderers place the video
    identically -- the panel view used to stretch instead, which made its drawn
    skeleton disagree with its own angle readouts.
    """
    return gui_video_rect(frame_w, frame_h, VIDEO_W, CANVAS_H)


def fault_colors(workout: str, metrics: Any) -> dict[str, tuple[int, int, int]]:
    """Per-limb-group colour, keyed on this project's OWN fault thresholds.

    GOOD (green) = within tolerance, BAD (red) = a fault the rules would flag,
    ACCENT (teal) = no rule applies, which includes "flexion could not be measured
    from this viewpoint" -- a limb with no reading must not read as either good or
    faulted.

    The threshold is imported, not re-guessed: ArmFormConfig.swing_threshold_deg is
    the same number that puts a "swinging" flag on a logged rep, so the limb turns
    red at exactly the point the verdict would.
    """
    colors = {k: ACCENT for k in BONE_GROUPS}
    thr = ArmFormConfig().swing_threshold_deg
    for side, attr in (("left", "l_shoulder_flexion_deg"),
                       ("right", "r_shoulder_flexion_deg")):
        flexion = getattr(metrics, attr, None)
        if flexion is None:
            continue
        colors[f"arm_{side}"] = BAD if flexion >= thr else GOOD
    return colors


def _angle_badges(workout: str, metrics: Any) -> list[tuple[str, float, tuple]]:
    """(anchor keypoint, angle, colour) for the pills drawn next to the elbows."""
    out = []
    thr = ArmFormConfig().swing_threshold_deg
    for side, elbow_kp, e_attr, f_attr in (
        ("left", KP.L_ELBOW, "l_elbow_angle_deg", "l_shoulder_flexion_deg"),
        ("right", KP.R_ELBOW, "r_elbow_angle_deg", "r_shoulder_flexion_deg"),
    ):
        deg = getattr(metrics, e_attr, None)
        if deg is None:
            continue
        flexion = getattr(metrics, f_attr, None)
        swinging = flexion is not None and flexion >= thr
        # Same colour rule as gui.py's _elbow_color.
        if swinging:
            color = BAD
        elif deg < 60 or deg > 160:
            color = GOOD
        else:
            color = ACCENT
        out.append((elbow_kp, deg, color))
    return out


def _draw_video(canvas: Image.Image, frame_bgr: np.ndarray, pose: dict,
                workout: str, metrics: Any) -> tuple[int, int, int, int]:
    """Paste the camera frame, then the fault-coloured skeleton and angle badges.

    No muscle polygons: see the module docstring. What remains is the form feedback
    gui.py's video panel has always carried -- a limb turns red the moment the rule
    engine would flag it -- plus the joint-angle readouts.
    """
    fh, fw = frame_bgr.shape[:2]
    rect = _video_rect(fw, fh)
    rx, ry, rw, rh = rect
    scaled = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (rw, rh),
                        interpolation=cv2.INTER_LINEAR)
    canvas.paste(Image.fromarray(scaled), (rx, ry))

    draw = ImageDraw.Draw(canvas, "RGBA")
    colors = fault_colors(workout, metrics)

    def _pt(kp):
        return (rx + kp.x * rw, ry + kp.y * rh)

    for group, edges in BONE_GROUPS.items():
        color = colors[group]
        # A flagged limb is drawn thicker as well as red, so the cue survives a
        # dark background or a colour-blind viewer.
        width = BONE_WIDTH_FAULT if color == BAD else BONE_WIDTH
        for a, b in edges:
            ka, kb = pose.get(a), pose.get(b)
            if ka is None or kb is None or not ka.ok or not kb.ok:
                continue
            draw.line([_pt(ka), _pt(kb)], fill=color + (235,), width=width)

    for key in JOINT_DOTS:
        kp = pose.get(key)
        if kp is None or not kp.ok:
            continue
        cx, cy = _pt(kp)
        r = JOINT_RADIUS
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=FG_PRIMARY + (235,),
                     outline=BG_MAIN + (255,), width=2)

    for anchor, deg, color in _angle_badges(workout, metrics):
        kp = pose.get(anchor)
        if kp is None or not kp.ok:
            continue
        cx, cy = _pt(kp)
        label = f"{deg:.0f}°"
        tw, th = _measure(F_BODY_B, label)
        x0, y0 = cx + 12, cy - th / 2 - 3
        _rrect(draw, (x0, y0, x0 + tw + 12, y0 + th + 6), radius=6,
               fill=BG_MAIN + (215,), outline=color + (255,), width=1)
        _text(draw, (x0 + 6, y0 + 1), label, F_BODY_B, color, anchor="lt")
    return rect


def _draw_gate_banner(canvas: Image.Image, reason: str) -> None:
    """Amber banner naming why activation is untrustworthy this frame."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    h = 58
    draw.rectangle((0, 0, VIDEO_W, h), fill=WARN + (205,))
    draw.rectangle((0, h, VIDEO_W, h + 3), fill=WARN + (255,))
    _text(draw, (PAD, 14), "ACTIVATION UNAVAILABLE", F_BODY_B,
          (255, 255, 255), anchor="lt")
    _text(draw, (PAD, 33), reason, F_SMALL, (255, 255, 255), anchor="lt")


def _draw_data_column(canvas: Image.Image, x: int, w: int, workout: str,
                      metrics: Any, session: Any, fused: Any, t_now: float,
                      counter: Any, cues: list, fps: float,
                      set_state: Any = None) -> None:
    """Column A -- gui.py's own card list, drawn through gui.py's own allocator.

    Literally the same code path AND the same layout as `--gui panel`, so the two
    views cannot drift apart. `counter`/`cues` are retained in the signature for
    call-site compatibility and are unused now that the squat path is gone.
    """
    if session is None:
        return
    cfg = ArmFormConfig()
    swing_thr = cfg.swing_threshold_deg
    swinging = {
        "left": (metrics.l_shoulder_flexion_deg is not None
                 and metrics.l_shoulder_flexion_deg >= swing_thr),
        "right": (metrics.r_shoulder_flexion_deg is not None
                  and metrics.r_shoulder_flexion_deg >= swing_thr),
    }
    draw_card_stack(canvas, x, 10, w, CANVAS_H - 20,
                    arm_panel_cards(metrics, session, fused, t_now,
                                    swinging, swing_thr, set_state=set_state))


# --- Right panel ------------------------------------------------------------

def _targets_for_view(rows: list[Activation], view: str) -> list[Activation]:
    """Muscles this workout targets whose anatomical aspect matches `view`.

    Filtered by aspect, NOT by which slugs the figure happens to shade. The back
    figure shades deltoids and forearms because those structures are visible from
    behind, but listing "Anterior deltoid" as a posterior target would be wrong.

    A curl's primaries split across the two figures -- biceps, forearm flexors,
    deltoid and abs anterior; triceps, forearm flexors and upper back posterior --
    but skew anterior, so its posterior list is legitimately short.
    """
    aspect = bc.aspect_for_view(view)
    out = [a for a in rows if bc.MUSCLE_ASPECT.get(a.muscle_id) == aspect]
    return sorted(out, key=lambda a: -(a.level or 0.0))


def _draw_figure(canvas: Image.Image, box: tuple[int, int, int, int],
                 view: str, activations: list[Activation]) -> None:
    """One anatomical figure, muscle regions filled by activation level."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    # Silhouette first, so regions this workout doesn't drive still read as a body.
    sil = bc.scale_polygon(bc.outline(view), box)
    draw.polygon(sil, fill=BG_CARD_LIGHT + (150,), outline=BORDER + (255,))

    by_slug = bc.activation_by_slug(activations, view)
    for region in bc.regions_for(view):
        act = by_slug.get((region.slug, region.side))
        if act is None:
            continue
        level = getattr(act, "level", None)
        color = activation_color(level)
        alpha = 240 if level is not None else 110
        for poly in region.polygons:
            draw.polygon(bc.scale_polygon(poly, box),
                         fill=color + (alpha,), outline=color + (255,))


def _draw_target_view(canvas: Image.Image, x: int, y: int, w: int, h: int,
                      view: str, rows: list[Activation],
                      activations: list[Activation], phase: str,
                      list_h: int) -> None:
    """One categorised half of the chart: heading, figure, then its target list.

    `list_h` is supplied by the caller and is the SAME for both halves -- see
    _draw_body_chart. Sizing it per-half (from that half's own row count) made the
    two figure boxes different heights, so the front and back bodies were drawn at
    different vertical offsets and their target rows didn't line up either.
    """
    draw = ImageDraw.Draw(canvas)
    label = "FRONT" if view == bc.VIEW_FRONT else "BACK"

    _rrect(draw, (x, y, x + w, y + h), radius=10, fill=BG_CARD,
           outline=BORDER, width=1)
    # Heading: which side of the body this figure shows. The panel title already
    # says "target muscles", so the subtitle carries the anatomical term instead of
    # repeating it.
    _text(draw, (x + w / 2, y + 10), label, F_H2, FG_PRIMARY, anchor="mt")
    subtitle = "ANTERIOR" if view == bc.VIEW_FRONT else "POSTERIOR"
    _text(draw, (x + w / 2, y + 32), subtitle, F_MICRO, FG_MUTED, anchor="mt")

    targets = _targets_for_view(rows, view)
    fig_box = (x + 8, y + 48, x + w - 8, y + h - list_h - 8)
    _draw_figure(canvas, fig_box, view, activations)

    # Target list under the figure, strongest first.
    list_y = y + h - list_h
    for i, act in enumerate(targets):
        row_y = list_y + i * 17
        color = activation_color(act.level)
        _text(draw, (x + 10, row_y), act.name[:18], F_MICRO,
              FG_SECONDARY if act.ok else FG_MUTED, anchor="lt")
        text = f"{int(act.level * 100)}%" if act.ok else "--"
        _text(draw, (x + w - 10, row_y), text, F_MICRO,
              color if act.ok else FG_MUTED, anchor="rt")


def _draw_body_chart(canvas: Image.Image, x: int, y: int, w: int, h: int,
                     activations: list[Activation], phase: str) -> int:
    """The panel's content: front and back target-muscle views, side by side.

    Both are always shown rather than offered as a toggle -- a glanceable panel
    beats one the user has to interact with mid-rep.

    The list block is measured across BOTH halves and applied to both, so the two
    figures get identical boxes and therefore identical scale and vertical
    position. A curl's targets are almost entirely anterior (4 rows front, 1 back),
    which under per-half sizing pushed the two bodies 25px out of register.
    """
    rows = summarize(activations)
    half = (w - PAD) // 2
    list_h = 16 + max(len(_targets_for_view(rows, v))
                      for v in (bc.VIEW_FRONT, bc.VIEW_BACK)) * 17
    _draw_target_view(canvas, x, y, half, h, bc.VIEW_FRONT, rows,
                      activations, phase, list_h)
    _draw_target_view(canvas, x + half + PAD, y, half, h, bc.VIEW_BACK, rows,
                      activations, phase, list_h)
    return y + h + 8


def _draw_footer(canvas: Image.Image, x: int, y: int, w: int,
                 points: list[lp.LoadPoint]) -> int:
    """Colour key, the inferred-not-measured disclosure, and measured glove data.

    Kept to one compact card so the figures stay the focus. The disclosure is not
    optional: a confident-looking heatmap invites being read as physiology.
    """
    measured = [p for p in points if p.is_measured]
    h = 74 + (18 if measured else 0)
    inner_y = _draw_card(canvas, x, y, w, h, "HOW TO READ THIS")
    draw = ImageDraw.Draw(canvas)

    # Ramp swatch with end labels.
    bar_w = w - PAD * 2
    for i in range(bar_w):
        draw.line([(x + PAD + i, inner_y), (x + PAD + i, inner_y + 7)],
                  fill=activation_color(i / max(1, bar_w - 1)))
    _text(draw, (x + PAD, inner_y + 10), "low", F_MICRO, FG_MUTED, anchor="lt")
    _text(draw, (x + w - PAD, inner_y + 10), "peak", F_MICRO, FG_MUTED,
          anchor="rt")
    _text(draw, (x + PAD, inner_y + 26),
          "Colour = INFERRED activation from joint angles -- not EMG.",
          F_MICRO, WARN, anchor="lt")

    if measured:
        # Real sensor data, so it earns a line even in a chart-only panel.
        parts = ", ".join(f"{p.label} {p.side[0].upper()} {p.detail}"
                          if p.side else f"{p.label} {p.detail}"
                          for p in measured[:2])
        _text(draw, (x + PAD, inner_y + 42), f"MEASURED  {parts}", F_MICRO,
              GOOD, anchor="lt")
    return y + h + 8


def _draw_brand(canvas: Image.Image, x: int, y: int, w: int, workout: str,
                phase: str) -> int:
    draw = ImageDraw.Draw(canvas)
    _rrect(draw, (x, y, x + w, y + 58), radius=10, fill=BG_CARD,
           outline=BORDER, width=1)
    draw.rectangle((x, y + 10, x + 4, y + 48), fill=ACCENT)
    _text(draw, (x + 14, y + 9), "TARGET MUSCLES", F_H1, FG_PRIMARY, anchor="lt")
    _text(draw, (x + 14, y + 34), workout.upper(), F_SMALL, ACCENT, anchor="lt")
    # Motion state: which way the movement is going right now.
    phase_color = {"concentric": GOOD, "eccentric": ACCENT}.get(phase, FG_MUTED)
    _text(draw, (x + w - PAD, y + 33), phase.upper(), F_BODY_B, phase_color,
          anchor="rt")
    return y + 58 + 8


# --- Public entry point -----------------------------------------------------

def render_muscle_frame(camera_frame: np.ndarray, pose: dict | None,
                        metrics: Any, session: Any, t_now: float,
                        fused: Any = None,
                        workout: str = "arms",
                        tracker: PhaseTracker | None = None,
                        counter: Any = None,
                        cues: list | None = None,
                        fps: float = 0.0,
                        hold: Any = None,
                        stale: bool = False,
                        up: tuple[float, float] = (0.0, -1.0),
                        gravity: Any = None,
                        setup_hint: str = "",
                        readiness: Any = None,
                        set_state: Any = None) -> np.ndarray:
    """Compose one 1600x720 BGR muscle-view frame.

    The first six arguments match vision/gui.py:render_app_frame so coach_app can
    pick a renderer without reshaping the call. `counter` and `cues` are retained
    for call-site compatibility and unused. `tracker` carries the
    concentric/eccentric state across frames; keep one instance per session.
    """
    pose = pose or {}
    cues = cues or []
    tracker = tracker or PhaseTracker()

    trunk_lean = trunk_lean_from_pose(pose, up=up)

    # Feed the phase tracker whichever joint drives this workout.
    phase_by_key = {
        f"elbow_{side}": tracker.update(
            f"elbow_{side}", getattr(metrics, f"{side[0]}_elbow_angle_deg", None))
        for side in ("left", "right")
    }

    grips = lp.grip_norms(fused)
    # During a hold both arms are compulsory viewing -- the athlete is meant to
    # feel both sides working, and a tracked side's occluded mirror shouldn't
    # sit there grey. See activation.py::_mirror_for_hold for the mechanism.
    hold_active = bool(getattr(hold, "active", False))
    activations = compute_activations(workout, metrics, phase_by_key,
                                      trunk_lean_deg=trunk_lean,
                                      grip_norm=grips, hold_active=hold_active)
    # Load points now only feed the footer's MEASURED line; nothing is drawn over
    # the video any more.
    points = lp.load_points_for(workout, metrics, fused, trunk_lean)

    # Decided up front: several overlays below branch on it.
    finished = bool(getattr(set_state, "finished", False))
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_MAIN)
    video_rect = _draw_video(canvas, camera_frame, pose, workout, metrics)
    # Provenance readout in the letterbox band under the video: 3D vs 2D angles,
    # coasting, glove source, fps. Same strip as the panel view.
    draw_status_strip(canvas, video_rect, metrics, fused=fused, fps=fps,
                      stale=stale, area_w=VIDEO_W, area_h=CANVAS_H,
                      gravity=gravity)

    # Hold countdown sits above the skeleton but below the gate banner: if the
    # geometry is untrustworthy, that warning must win.
    draw_hold(canvas, video_rect, hold)
    # Prep message sits above the skeleton but below the setup banner: if the
    # athlete isn't measurable, that instruction must win. The summary outranks
    # both -- once finished there is nothing live left to coach.
    if finished and session is not None:
        draw_summary_overlay(canvas, video_rect, session,
                             sets=getattr(set_state, "set_index", 0),
                             elapsed_s=max(0.0, t_now - getattr(session, "t0", 0.0)))
    else:
        draw_prep_overlay(canvas, video_rect, set_state)
        draw_controls_hint(canvas, video_rect,
                           paused=str(getattr(getattr(set_state, 'phase', None),
                                              'value', '')) == 'paused',
                           area_w=VIDEO_W, area_h=CANVAS_H)

    # A bad VIEWPOINT outranks an activation gate: the gate explains a missing
    # readout, the viewpoint banner tells the athlete how to fix it.
    if setup_hint and not finished:
        head = (readiness.reason if readiness is not None and readiness.reason
                else "fix the camera view")
        draw_setup_banner(canvas, VIDEO_W, head, setup_hint)

    # Surface the first gate reason, if any muscle was rejected.
    gate_reason = next((a.reason for a in activations if a.reason), "")
    if not pose and not gate_reason:
        gate_reason = "no pose detected -- step into frame"
    if gate_reason and not setup_hint:
        _draw_gate_banner(canvas, gate_reason)

    right = ImageDraw.Draw(canvas)
    right.rectangle((COL_A_X, 0, CANVAS_W, CANVAS_H), fill=BG_PANEL)

    phase_label = next((a.phase for a in activations if a.ok), "hold")

    # Column A: the existing UI, drawn by gui.py's own cards.
    _draw_data_column(canvas, COL_A_X + 10, COL_W - 20, workout, metrics,
                      session, fused, t_now, counter, cues, fps,
                      set_state=set_state)

    # Column B: the added anatomy.
    x = COL_B_X + 10
    w = COL_W - 20
    y = 10
    y = _draw_brand(canvas, x, y, w, workout, phase_label)
    footer_h = 74 + (18 if any(p.is_measured for p in points) else 0)
    chart_h = CANVAS_H - y - footer_h - 8 - 10
    y = _draw_body_chart(canvas, x, y, w, chart_h, activations, phase_label)
    _draw_footer(canvas, x, y, w, points)

    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
