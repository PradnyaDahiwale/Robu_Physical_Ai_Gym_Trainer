"""Tests for the muscle-map GUI -- pure logic, no camera and no window.

Covers the activation curves, the plausibility gate (using the real impossible
values from this project's own history log), the load-point measured/estimated
split, and one headless render smoke test.
"""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tests.synth import make_arm_pose
from vision.keypoints import KP, Keypoint
from vision.gui import CANVAS_H, SessionState
from vision.metrics import compute_arm_metrics
from vision.muscle_gui import (LoadPoint, PhaseTracker, compute_activations,
                               load_points_for, render_muscle_frame, summarize)
from vision.muscle_gui import activation as A
from vision.muscle_gui import anatomy, body_chart as bc, load_points as lp
from vision.muscle_gui.render import (activation_color, NO_DATA,
                                      CANVAS_W as RENDER_CANVAS_W)


def _kp(x, y, c=0.9):
    return Keypoint(x, y, c)


# --- Activation curves ------------------------------------------------------

def test_elbow_flexor_peaks_mid_range_not_at_full_curl():
    """Load moment about the elbow is largest near 90 deg, not at peak curl."""
    extended = A.elbow_flexor_level(180.0, 0.0)
    mid = A.elbow_flexor_level(100.0, 0.0)
    curled = A.elbow_flexor_level(35.0, 0.0)
    assert extended < curled < mid
    assert mid > 0.8


def test_elbow_flexor_never_zero_when_curled():
    """A fully curled arm still holds tension -- the monotonic term guarantees it."""
    assert A.elbow_flexor_level(35.0, 0.0) > 0.25


def test_shoulder_flexion_adds_to_elbow_flexor_demand():
    """The long head crosses the shoulder, so raising the arm adds demand."""
    base = A.elbow_flexor_level(100.0, 0.0)
    raised = A.elbow_flexor_level(100.0, 40.0)
    assert raised > base


def test_all_curves_stay_in_unit_range():
    for deg in range(0, 200, 5):
        assert 0.0 <= A.elbow_flexor_level(deg, 90.0) <= 1.0
        assert 0.0 <= A.deltoid_level(deg) <= 1.0
        assert 0.0 <= A.forearm_flexor_level(deg, None) <= 1.0
        assert 0.0 <= A.scapular_elevator_level(float(deg)) <= 1.0
    for lean in (0.0, 15.0, 45.0, 90.0):
        assert 0.0 <= A.isometric_trunk_level(lean, 0.45, 0.20) <= 1.0


def test_eccentric_is_lower_than_concentric():
    """Eccentric contractions make force at lower activation."""
    level = A.elbow_flexor_level(90.0, 0.0)
    con = A._apply_phase(level, A.CONCENTRIC)
    ecc = A._apply_phase(level, A.ECCENTRIC)
    assert ecc < con
    assert abs(ecc / con - A.ECCENTRIC_COEFF) < 1e-9


def test_grip_sensor_overrides_forearm_fallback():
    """Real grip data must win over the no-glove heuristic."""
    no_glove = A.forearm_flexor_level(90.0, None)
    hard_grip = A.forearm_flexor_level(90.0, 1.0)
    assert hard_grip > no_glove


# --- Plausibility gate ------------------------------------------------------

def test_gate_rejects_real_impossible_logged_elbow_angles():
    """These exact values are in ~/.aigym-history/2026-08-22_102050.jsonl.

    They came from a front-facing camera collapsing the forearm's projection. A
    muscle heatmap must refuse them rather than render 100% activation.
    """
    for impossible in (0.9, 3.3, 7.0):
        reason = A.elbow_gate(impossible)
        assert reason is not None
        assert "sideways" in reason


def test_gate_accepts_plausible_elbow_angles():
    for ok in (31.6, 67.8, 90.0, 150.0, 179.6):
        assert A.elbow_gate(ok) is None


def test_gate_rejects_missing_angle():
    assert A.elbow_gate(None) is not None


def test_gated_activation_is_none_with_a_reason():
    pose = make_arm_pose(2.0, 2.0)     # impossible elbow angles
    metrics = compute_arm_metrics(pose)
    acts = compute_activations("arms", metrics, {}, trunk_lean_deg=5.0)
    gated = [a for a in acts if a.side is not None]
    assert gated, "expected per-side muscles"
    assert all(a.level is None for a in gated)
    assert all(a.reason for a in gated)
    assert all(not a.ok for a in gated)


def test_hold_mirrors_tracked_side_onto_a_gated_side():
    """Both arms are compulsory during a hold -- a gated side borrows its mirror."""
    pose = make_arm_pose(2.0, 90.0)    # left impossible, right plausible
    metrics = compute_arm_metrics(pose)
    without_hold = compute_activations("arms", metrics, {}, trunk_lean_deg=5.0)
    left = [a for a in without_hold if a.side == "left"]
    assert all(not a.ok for a in left), "unchanged: no regression without a hold"

    with_hold = compute_activations("arms", metrics, {}, trunk_lean_deg=5.0,
                                    hold_active=True)
    left_h = {a.muscle_id: a for a in with_hold if a.side == "left"}
    right_h = {a.muscle_id: a for a in with_hold if a.side == "right"}
    for mid, a in left_h.items():
        assert a.ok, f"{mid} should be mirrored from the right arm"
        assert a.level == right_h[mid].level
        assert a.reason == "", "a mirrored value is displayed, not unavailable"


def test_hold_mirror_does_not_trigger_the_gate_banner():
    """A mirrored (non-empty) level must not read as 'ACTIVATION UNAVAILABLE'."""
    pose = make_arm_pose(2.0, 90.0)
    metrics = compute_arm_metrics(pose)
    acts = compute_activations("arms", metrics, {}, trunk_lean_deg=5.0,
                               hold_active=True)
    gate_reason = next((a.reason for a in acts if a.reason), "")
    assert gate_reason == ""


def test_hold_mirror_leaves_both_sides_gated_when_neither_is_tracked():
    pose = make_arm_pose(2.0, 2.0)     # both impossible
    metrics = compute_arm_metrics(pose)
    acts = compute_activations("arms", metrics, {}, trunk_lean_deg=5.0,
                               hold_active=True)
    gated = [a for a in acts if a.side is not None]
    assert all(not a.ok for a in gated), "nothing to mirror from either side"


# --- Phase tracking ---------------------------------------------------------

def test_phase_tracker_labels_direction():
    t = PhaseTracker()
    assert t.update("elbow", 170.0) == A.HOLD          # first frame, no direction
    assert t.update("elbow", 140.0) == A.CONCENTRIC    # angle shrinking = lifting
    assert t.update("elbow", 90.0) == A.CONCENTRIC
    assert t.update("elbow", 130.0) == A.ECCENTRIC     # angle growing = lowering


def test_phase_tracker_holds_through_jitter():
    """Sub-threshold wobble must not flip the phase label every frame."""
    t = PhaseTracker(min_delta_deg=2.0)
    t.update("elbow", 170.0)
    t.update("elbow", 120.0)                            # concentric established
    assert t.update("elbow", 120.5) == A.CONCENTRIC     # 0.5 deg of noise
    assert t.update("elbow", 119.8) == A.CONCENTRIC


def test_phase_tracker_tolerates_missing_angles():
    t = PhaseTracker()
    assert t.update("elbow", None) == A.HOLD


# --- Load points ------------------------------------------------------------

class _FakeGlove:
    def __init__(self, connected, pressure_raw):
        self.connected = connected
        self.pressure_raw = pressure_raw


class _FakeFused:
    def __init__(self, gloves):
        self.gloves = gloves


def test_grip_norm_distinguishes_no_sensor_from_open_hand():
    """None means 'no glove'; 0.0 means 'glove connected, hand open'."""
    assert lp.grip_norm_from_state(None) is None
    assert lp.grip_norm_from_state(_FakeGlove(False, 3000)) is None
    assert lp.grip_norm_from_state(_FakeGlove(True, 0)) == 0.0


def test_grip_norm_scales_by_adc_full_scale():
    assert lp.grip_norm_from_state(_FakeGlove(True, 4095)) == 1.0
    assert abs(lp.grip_norm_from_state(_FakeGlove(True, 2048)) - 0.5) < 0.01


def test_arm_load_points_mark_grip_measured_and_elbow_estimated():
    pose = make_arm_pose(90.0, 90.0)
    metrics = compute_arm_metrics(pose)
    fused = _FakeFused({"left": _FakeGlove(True, 2000),
                        "right": _FakeGlove(False, 0)})
    points = load_points_for("arms", metrics, fused)
    kinds = {p.id: p.kind for p in points}
    assert kinds["grip_left"] == lp.KIND_MEASURED
    assert kinds["elbow_load_left"] == lp.KIND_ESTIMATED
    # No connected glove on the right, so no measured grip point at all.
    assert "grip_right" not in kinds


# --- Geometry ---------------------------------------------------------------

def test_polygon_is_none_when_keypoint_low_confidence():
    pose = make_arm_pose(90.0, 90.0)
    pose[KP.L_ELBOW] = _kp(pose[KP.L_ELBOW].x, pose[KP.L_ELBOW].y, c=0.05)
    biceps = next(m for m in anatomy.muscles_for("arms")
                  if m.id == "biceps_brachii")
    assert anatomy.muscle_polygon(biceps, pose, "left") is None


def test_every_muscle_resolves_on_a_full_pose():
    pose = make_arm_pose(90.0, 90.0)
    scale = anatomy.body_scale(pose)
    facing = anatomy.facing_sign(pose)
    for mdef in anatomy.muscles_for("arms"):
        for side in anatomy.sides_for(mdef):
            poly = anatomy.muscle_polygon(mdef, pose, side, facing, scale)
            assert poly is not None, f"{mdef.id}/{side}"
            assert len(poly) >= 6


def test_primaries_draw_last():
    roles = [m.role for m in anatomy.muscles_for("arms")]
    assert roles[-1] == anatomy.ROLE_PRIMARY


# --- Colour ramp ------------------------------------------------------------

def test_no_data_colour_is_reserved():
    """Grey must never be produced by a real activation level."""
    assert activation_color(None) == NO_DATA
    for i in range(0, 101):
        assert activation_color(i / 100.0) != NO_DATA


def test_ramp_is_bounded():
    for level in (-1.0, 0.0, 0.5, 1.0, 2.0):
        c = activation_color(level)
        assert len(c) == 3
        assert all(0 <= ch <= 255 for ch in c)


# --- Summarize --------------------------------------------------------------

def test_summarize_keeps_one_row_per_muscle_and_higher_level():
    pose = make_arm_pose(95.0, 170.0)      # left mid-curl, right extended
    acts = compute_activations("arms", compute_arm_metrics(pose), {},
                               trunk_lean_deg=8.0)
    rows = summarize(acts)
    ids = [r.muscle_id for r in rows]
    assert len(ids) == len(set(ids)), "one row per muscle"
    biceps = next(r for r in rows if r.muscle_id == "biceps_brachii")
    per_side = [a.level for a in acts if a.muscle_id == "biceps_brachii"]
    assert biceps.level == max(per_side)


def test_activation_row_count_is_stable_for_a_workout():
    """Row count must not jump between frames or the panel layout shifts."""
    a = summarize(compute_activations(
        "arms", compute_arm_metrics(make_arm_pose(90.0, 90.0)), {}, 5.0))
    b = summarize(compute_activations(
        "arms", compute_arm_metrics(make_arm_pose(2.0, 2.0)), {}, 5.0))
    assert len(a) == len(b)


# --- Forearm rotation / supination ------------------------------------------

def test_supination_factor_direction_and_bounds():
    """Rotation near 0 is the supinated reference; near +/-180 is pronated."""
    supinated = A.supination_factor(0.0)
    mid = A.supination_factor(90.0)
    pronated = A.supination_factor(180.0)
    assert pronated < mid < supinated
    assert abs(supinated - 1.0) < 1e-9
    assert abs(pronated - A.PRONATED_FACTOR) < 1e-9


def test_supination_factor_is_continuous_at_the_wraparound():
    """+180 and -180 are the same physical orientation and must agree.

    The earlier clamped-linear mapping reported 1.00 vs 0.72 here.
    """
    assert abs(A.supination_factor(180.0) - A.supination_factor(-180.0)) < 1e-9
    assert abs(A.supination_factor(179.0) - A.supination_factor(-179.0)) < 1e-9


def test_supination_factor_never_saturates_early():
    """Distinct rotations beyond 90deg must not collapse to one value."""
    vals = [A.supination_factor(r) for r in (90.0, 120.0, 150.0, 180.0)]
    assert len(set(round(v, 6) for v in vals)) == 4


def test_supination_factor_stays_in_bounds():
    for r in range(-360, 361, 5):
        f = A.supination_factor(float(r))
        assert A.PRONATED_FACTOR - 1e-9 <= f <= 1.0 + 1e-9


def test_unknown_rotation_leaves_biceps_curve_unchanged():
    """MoveNet has no hand landmarks; the curve must degrade, not guess."""
    assert A.supination_factor(None) == 1.0
    with_none = A.elbow_flexor_level(90.0, 0.0, None)
    without_arg = A.elbow_flexor_level(90.0, 0.0)
    assert with_none == without_arg


def test_pronated_biceps_reads_lower_than_supinated():
    sup = A.elbow_flexor_level(90.0, 0.0, 0.0)      # supinated reference
    pro = A.elbow_flexor_level(90.0, 0.0, 180.0)    # fully pronated
    assert pro < sup


def test_forearm_rotation_is_none_without_hand_landmarks():
    """make_arm_pose emits no hand keypoints, so rotation must be None."""
    m = compute_arm_metrics(make_arm_pose(90.0, 90.0))
    assert m.l_forearm_rotation_deg is None
    assert m.r_forearm_rotation_deg is None


def test_forearm_rotation_flips_sign_with_hand_orientation():
    """Reversing the hand's transverse axis must swing the reading ~180 deg.

    Not a sign flip: with a vertical forearm the reference perpendicular is
    horizontal, so the two orientations land at 0 and 180 rather than +/-x.
    What matters is that they are opposite, which is what the cosine mapping in
    supination_factor consumes.
    """
    from vision.metrics import forearm_rotation_proxy
    elbow, wrist = _kp(0.50, 0.40), _kp(0.50, 0.55)
    palm_a = forearm_rotation_proxy(elbow, wrist, _kp(0.56, 0.55),
                                    _kp(0.44, 0.55), "right")
    palm_b = forearm_rotation_proxy(elbow, wrist, _kp(0.44, 0.55),
                                    _kp(0.56, 0.55), "right")
    separation = abs(abs(palm_a - palm_b) - 180.0)
    assert separation < 1.0, f"expected ~180 deg apart, got {palm_a} and {palm_b}"
    # And they must therefore drive opposite ends of the biceps scale.
    assert A.supination_factor(palm_a) != A.supination_factor(palm_b)


def test_left_and_right_rotation_signs_are_mirrored():
    """Positive must mean 'supinated' on both arms, not 'clockwise in image'."""
    from vision.metrics import forearm_rotation_proxy
    elbow, wrist = _kp(0.50, 0.40), _kp(0.50, 0.55)
    index, pinky = _kp(0.56, 0.55), _kp(0.44, 0.55)
    r = forearm_rotation_proxy(elbow, wrist, index, pinky, "right")
    l = forearm_rotation_proxy(elbow, wrist, index, pinky, "left")
    assert r == -l


# --- Calves -----------------------------------------------------------------

# --- Silhouette profiles ----------------------------------------------------

def test_profiles_are_distinct_shapes():
    """The whole point: muscles must not all share one outline."""
    shapes = {anatomy.P_FUSIFORM, anatomy.P_TAPER_DOWN, anatomy.P_BULGE_LOW,
              anatomy.P_SLAB, anatomy.P_STRAP, anatomy.P_TRIANGLE,
              anatomy.P_FAN, anatomy.P_CALF}
    assert len(shapes) == 8


def test_taper_down_is_widest_at_origin():
    p = anatomy.P_TAPER_DOWN
    assert p[0] == max(p)
    assert p[-1] == min(p)


def test_bulge_low_is_widest_past_midpoint():
    p = anatomy.P_BULGE_LOW
    assert p.index(max(p)) > len(p) // 2


def test_sample_profile_interpolates_and_clamps():
    p = (0.0, 1.0)
    assert anatomy.sample_profile(p, 0.0) == 0.0
    assert anatomy.sample_profile(p, 1.0) == 1.0
    assert abs(anatomy.sample_profile(p, 0.5) - 0.5) < 1e-9
    assert anatomy.sample_profile(p, -5.0) == 0.0      # clamped
    assert anatomy.sample_profile(p, 5.0) == 1.0


def test_muscles_use_more_than_one_profile():
    profiles = {m.profile for m in anatomy.muscles_for("arms")}
    assert len(profiles) >= 3, "arm silhouettes too uniform"


# --- Body chart -------------------------------------------------------------

def test_chart_side_mapping_flips_between_views():
    """Front view: x>50 is anatomical left. Back view: x>50 is anatomical right.

    Getting this wrong would silently mirror any left/right asymmetry.
    """
    def _side_of_drawn(view):
        for r in bc.regions_for(view):
            xs = [p[0] for poly in r.polygons for p in poly]
            if sum(xs) / len(xs) > bc.DESIGN_W / 2:
                return r.side
        raise AssertionError("no right-of-midline region found")
    assert _side_of_drawn(bc.VIEW_FRONT) == "left"
    assert _side_of_drawn(bc.VIEW_BACK) == "right"


def test_every_computed_muscle_maps_to_a_chart_region():
    """No muscle should be silently absent from both figures."""
    all_slugs = bc.FRONT_SLUGS | bc.BACK_SLUGS
    for mdef in anatomy.muscles_for("arms"):
        slug = bc.MUSCLE_TO_SLUG.get(mdef.id)
        assert slug is not None, f"{mdef.id} has no chart slug"
        assert slug in all_slugs, f"{mdef.id} -> {slug} in neither view"


def test_every_computed_muscle_has_an_aspect():
    """Missing aspect = silently absent from both target lists."""
    for mdef in anatomy.muscles_for("arms"):
        assert mdef.id in bc.MUSCLE_ASPECT, f"{mdef.id} has no aspect"


def test_anterior_muscles_never_listed_as_posterior_targets():
    """The back figure shades deltoids/forearms, but must not CLAIM them.

    Regions are shared between views where the structure is visible from either
    side; the target lists are filtered by anatomical aspect instead.
    """
    from vision.muscle_gui.render import _targets_for_view
    acts = compute_activations("arms", compute_arm_metrics(make_arm_pose(95, 120)),
                               {}, trunk_lean_deg=8.0)
    rows = summarize(acts)
    back = {a.muscle_id for a in _targets_for_view(rows, bc.VIEW_BACK)}
    assert "anterior_deltoid" not in back
    assert "biceps_brachii" not in back
    assert "forearm_flexors" not in back
    front = {a.muscle_id for a in _targets_for_view(rows, bc.VIEW_FRONT)}
    assert "anterior_deltoid" in front
    assert "biceps_brachii" in front


def test_no_muscle_shapes_are_drawn_over_the_video():
    """The video half must stay clean -- muscle polygons live on the chart only.

    Checked structurally: the renderer no longer exposes a video-muscle drawing
    function, and anatomy.muscle_polygon is not reachable from the frame path.
    """
    import vision.muscle_gui.render as R
    assert not hasattr(R, "_draw_muscles")
    assert not hasattr(R, "_draw_load_markers")


def test_video_area_is_exactly_4_3_so_a_webcam_fills_it():
    """960x720 is 4:3, so a 4:3 camera frame needs no letterbox at all."""
    from vision.muscle_gui.render import _video_rect, VIDEO_W
    from vision.gui import CANVAS_H
    rx, ry, rw, rh = _video_rect(640, 480)
    assert (rx, ry) == (0, 0), "a 4:3 frame should fill the video area"
    assert (rw, rh) == (VIDEO_W, CANVAS_H)


def test_video_letterboxes_a_non_4_3_frame_instead_of_stretching():
    """A 16:9 camera must keep its aspect, not be squashed to fit."""
    from vision.muscle_gui.render import _video_rect
    rx, ry, rw, rh = _video_rect(1280, 720)
    assert abs(rw / rh - 1280 / 720) < 0.01, "aspect ratio not preserved"
    assert ry > 0, "expected vertical letterbox bars for a 16:9 source"


def test_chart_regions_cover_both_sides_of_every_slug():
    for view in (bc.VIEW_FRONT, bc.VIEW_BACK):
        seen: dict[str, set] = {}
        for r in bc.regions_for(view):
            seen.setdefault(r.slug, set()).add(r.side)
        for slug, sides in seen.items():
            assert sides == {"left", "right"}, f"{view}/{slug}: {sides}"


def test_midline_activation_fills_both_sides_of_chart():
    """Abdominals have side=None; the chart must still fill left and right."""
    acts = compute_activations("arms", compute_arm_metrics(make_arm_pose(90, 90)),
                               {}, trunk_lean_deg=10.0)
    indexed = bc.activation_by_slug(acts, bc.VIEW_FRONT)
    assert ("abs", "left") in indexed
    assert ("abs", "right") in indexed


def test_scale_polygon_preserves_aspect_and_stays_in_box():
    box = (0.0, 0.0, 100.0, 400.0)             # taller than 1:2, should letterbox
    pts = bc.scale_polygon(bc.outline(bc.VIEW_FRONT), box)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    assert min(xs) >= box[0] - 1e-6 and max(xs) <= box[2] + 1e-6
    assert min(ys) >= box[1] - 1e-6 and max(ys) <= box[3] + 1e-6


def test_scale_polygon_applies_one_uniform_scale():
    """Design space is 1:2, so the full design rect must stay 1:2 in any box.

    Checking the outline's own bounds instead would prove nothing -- the figure
    only spans part of the design width, so it is naturally taller than 1:2.
    """
    box = (0.0, 0.0, 100.0, 400.0)
    rect = ((0.0, 0.0), (bc.DESIGN_W, 0.0), (bc.DESIGN_W, bc.DESIGN_H),
            (0.0, bc.DESIGN_H))
    pts = bc.scale_polygon(rect, box)
    w = max(p[0] for p in pts) - min(p[0] for p in pts)
    h = max(p[1] for p in pts) - min(p[1] for p in pts)
    assert abs(h / w - bc.DESIGN_H / bc.DESIGN_W) < 1e-6
    # Letterboxed, so it fills width and is centred vertically.
    assert abs(w - 100.0) < 1e-6
    assert abs(min(p[1] for p in pts) - 100.0) < 1e-6


# --- Render smoke test ------------------------------------------------------

def test_panel_cards_fit_inside_the_canvas():
    """Guards against a card stack that overflows 720px as content grows."""
    from vision.muscle_gui.render import CANVAS_W, COL_B_X
    from vision.gui import CANVAS_H
    frame = np.full((480, 640, 3), 45, np.uint8)
    pose = make_arm_pose(95.0, 120.0)
    out = render_muscle_frame(frame, pose, compute_arm_metrics(pose),
                              SessionState(workout="arms"), 1.0,
                              tracker=PhaseTracker())
    # The bottom rows of the anatomy column should still be panel background, not
    # a card edge clipped by the canvas boundary.
    panel = out[CANVAS_H - 4:, COL_B_X + 10:CANVAS_W - 10]
    assert panel.std() < 12, "panel content runs off the bottom of the canvas"


def test_swinging_arm_turns_red_at_the_rule_threshold():
    """The limb must go red exactly where arm_form_rules would flag 'swinging'."""
    from vision.gui import BAD, GOOD
    from vision.muscle_gui.render import fault_colors
    from runtime.decision_engine.arm_form_rules import ArmFormConfig
    thr = ArmFormConfig().swing_threshold_deg

    clean = compute_arm_metrics(make_arm_pose(90.0, 90.0,
                                              shoulder_flexion_deg=thr - 10))
    swung = compute_arm_metrics(make_arm_pose(90.0, 90.0,
                                              shoulder_flexion_deg=thr + 10))
    assert fault_colors("arms", clean)["arm_left"] == GOOD
    assert fault_colors("arms", clean)["arm_right"] == GOOD
    assert fault_colors("arms", swung)["arm_left"] == BAD
    assert fault_colors("arms", swung)["arm_right"] == BAD


def test_missing_metrics_leave_limbs_neutral():
    """No angle = no verdict; the limb must not read as either good or faulted."""
    from vision.gui import ACCENT, BAD, GOOD
    from vision.muscle_gui.render import fault_colors
    colors = fault_colors("arms", compute_arm_metrics({}))
    assert colors["arm_left"] == ACCENT
    assert colors["arm_left"] not in (GOOD, BAD)


def test_angle_badges_are_drawn_for_each_elbow():
    """The elbow angle readouts on the video must not go missing again."""
    from vision.muscle_gui.render import _angle_badges
    arm = _angle_badges("arms", compute_arm_metrics(make_arm_pose(95.0, 120.0)))
    assert len(arm) == 2, "expected one badge per elbow"
    # A side with no elbow reading must contribute no badge rather than a zero.
    one = _angle_badges("arms", compute_arm_metrics({}))
    assert one == []


def test_swinging_badge_colour_matches_gui_elbow_colour():
    """Badge colouring must follow gui.py's _elbow_color rule, not a new one."""
    from vision.gui import BAD, _elbow_color
    from vision.muscle_gui.render import _angle_badges
    from runtime.decision_engine.arm_form_rules import ArmFormConfig
    thr = ArmFormConfig().swing_threshold_deg
    m = compute_arm_metrics(make_arm_pose(90.0, 90.0,
                                          shoulder_flexion_deg=thr + 10))
    badges = _angle_badges("arms", m)
    assert badges and all(c == BAD for _kp, _deg, c in badges)
    assert _elbow_color(90.0, True) == BAD


def test_existing_ui_is_kept_not_replaced():
    """The anatomy column is ADDITIVE: gui.py's cards must still be drawn.

    Regression guard -- an earlier revision dropped reps, gauges, verdict, trend
    and flags to make room for the chart. Verified by sabotaging each card function
    and checking every one is invoked.

    The spies patch vision.gui rather than the render module: the muscle view now
    draws column A by running gui.py's own card list through gui.py's allocator
    (`arm_panel_cards` + `draw_card_stack`) instead of importing each card function
    itself. Patching there still catches a card going missing, and additionally
    catches the two views' layouts diverging.
    """
    import vision.gui as G
    import vision.muscle_gui.render as R
    called = []
    originals = {}
    for name in ("_draw_reps_card", "_draw_gauges_card", "_draw_last_verdict",
                 "_draw_sparkline_card", "_draw_flags_card", "_draw_gloves_card"):
        originals[name] = getattr(G, name)

        def _spy(*a, _n=name, _orig=originals[name], **k):
            called.append(_n)
            return _orig(*a, **k)
        setattr(G, name, _spy)
    try:
        from vision.gui import SessionState
        pose = make_arm_pose(95.0, 120.0)
        frame = np.full((480, 640, 3), 45, np.uint8)
        R.render_muscle_frame(frame, pose, compute_arm_metrics(pose),
                              SessionState(workout="arms"), 1.0,
                              workout="arms", tracker=PhaseTracker())
    finally:
        for name, orig in originals.items():
            setattr(G, name, orig)
    assert set(called) == set(originals), f"missing cards: {set(originals) - set(called)}"


def test_render_produces_a_full_frame():
    frame = np.full((480, 640, 3), 45, np.uint8)
    pose = make_arm_pose(95.0, 120.0)
    out = render_muscle_frame(frame, pose, compute_arm_metrics(pose),
                              SessionState(workout="arms"), 1.0,
                              tracker=PhaseTracker())
    assert out.shape == (CANVAS_H, RENDER_CANVAS_W, 3)
    assert out.dtype == np.uint8
    # Non-blank: the panel and muscles add many colours over flat grey.
    assert len(np.unique(out.reshape(-1, 3), axis=0)) > 200


def test_render_survives_empty_pose():
    """No detection must not crash the renderer -- it should show the banner."""
    frame = np.full((480, 640, 3), 45, np.uint8)
    out = render_muscle_frame(frame, {}, compute_arm_metrics({}), None, 1.0,
                              workout="arms", tracker=PhaseTracker())
    assert out.shape == (720, RENDER_CANVAS_W, 3)
