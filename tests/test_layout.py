"""Layout invariants for both render modes.

These exist because the panel had a class of bug that unit tests could not see and
screenshots only showed by accident: cards whose contents were drawn outside their
own borders, or outside the canvas entirely. The flags card's third row landed at
y=722 on a 720px canvas -- rendering "succeeded" every time, and the row simply
wasn't there.

So the rules are asserted arithmetically instead of eyeballed:

  * a card stack always fits the height it was given;
  * every card is drawn at its preferred size, a size between its minimum and
    preferred, or not at all -- never at some arbitrary squeeze;
  * the video is letterboxed rather than stretched, because the skeleton is placed
    by scaling normalized keypoints and a stretched frame makes the drawn limbs
    disagree with the angles reported beside them;
  * the two anatomy figures are laid out identically, so they stay in register.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.synth import make_arm_pose
from vision.gui import (CANVAS_H, CANVAS_W, CARD_GAP, PANEL_W, VIDEO_H, VIDEO_W,
                        Card, SessionState, allocate_heights, arm_panel_cards,
                        render_app_frame, video_rect)
from vision.metrics import ArmMetrics, compute_arm_metrics
from vision.muscle_gui import PhaseTracker, render_muscle_frame


def _session(n_flags: int = 0, reps: int = 0) -> SessionState:
    s = SessionState(workout="arms")
    s.t0 = 0.0
    for i, flag in enumerate(("shallow_rom", "too_fast", "swinging")[:n_flags]):
        s.flag_counter[flag] += 3 - i
    for i in range(reps):
        s.recent_roms.append(("left" if i % 2 else "right", 90.0 + i * 5))
        s.total_reps["left" if i % 2 else "right"] += 1
        s.good_count += 1
    return s


def _cards(session: SessionState) -> list[Card]:
    return arm_panel_cards(ArmMetrics(l_elbow_angle_deg=90.0,
                                      r_elbow_angle_deg=120.0,
                                      l_shoulder_flexion_deg=10.0,
                                      r_shoulder_flexion_deg=30.0),
                           session, None, 20.0,
                           {"left": False, "right": True}, 25.0)


# ----------------------------------------------------------- the allocator --

@pytest.mark.parametrize("n_flags", [0, 1, 2, 3])
@pytest.mark.parametrize("reps", [0, 1, 8])
def test_card_stack_always_fits_the_canvas(n_flags, reps):
    """The bug that put a form flag at y=722 on a 720px canvas."""
    cards = _cards(_session(n_flags, reps))
    avail = CANVAS_H - 20
    heights = allocate_heights(cards, avail)
    drawn = [h for h in heights if h > 0]
    total = sum(drawn) + CARD_GAP * max(0, len(drawn) - 1)
    assert total <= avail, f"stack of {total}px overflows {avail}px"


@pytest.mark.parametrize("n_flags", [0, 1, 2, 3])
def test_every_card_is_full_size_squeezed_within_bounds_or_absent(n_flags):
    cards = _cards(_session(n_flags))
    for card, h in zip(cards, allocate_heights(cards, CANVAS_H - 20)):
        assert h == 0 or card.min_h <= h <= card.pref_h, (
            f"{card.key} allocated {h}, outside [{card.min_h}, {card.pref_h}]")


def test_allocator_uses_the_full_height_when_there_is_room():
    """A short stack should reach the bottom rather than leave a ragged gap."""
    cards = [Card("a", 50, 40, lambda *a: None),
             Card("b", 50, 40, lambda *a: None)]
    heights = allocate_heights(cards, 200)
    assert sum(heights) + CARD_GAP == 200


def test_allocator_spreads_the_squeeze_rather_than_starving_one_card():
    """Taking the whole shortfall from the last card is what produced a stub."""
    cards = [Card(k, 100, 60, lambda *a: None) for k in "abcd"]
    heights = allocate_heights(cards, 300 + CARD_GAP * 3)
    assert all(h < 100 for h in heights), "expected every card to give something"
    assert max(heights) - min(heights) <= 2, f"squeeze was uneven: {heights}"


def test_allocator_drops_trailing_cards_rather_than_drawing_off_canvas():
    """When even the minimums don't fit, absence beats invisibility."""
    cards = [Card(k, 100, 100, lambda *a: None) for k in "abcdef"]
    heights = allocate_heights(cards, 250)
    drawn = [h for h in heights if h > 0]
    assert sum(drawn) + CARD_GAP * max(0, len(drawn) - 1) <= 250
    assert 0 in heights, "expected at least one card to be dropped outright"


def test_allocator_handles_an_empty_stack():
    assert allocate_heights([], 500) == []


# ------------------------------------------------------------- video rect --

def test_video_is_letterboxed_not_stretched():
    """A 16:9 capture in this 4:3 pane must keep its aspect ratio.

    Stretching is not merely ugly: keypoints are placed by scaling normalized
    coordinates, so a 1.33x vertical stretch draws limb angles that disagree with
    the numbers in the panel beside them.
    """
    x, y, w, h = video_rect(1280, 720)
    assert w / h == pytest.approx(1280 / 720, abs=0.01)
    assert w <= VIDEO_W and h <= VIDEO_H
    assert x == (VIDEO_W - w) // 2 and y == (VIDEO_H - h) // 2


def test_video_rect_fills_a_matching_aspect_exactly():
    assert video_rect(640, 480) == (0, 0, VIDEO_W, VIDEO_H)


def test_video_rect_survives_a_degenerate_frame():
    assert video_rect(0, 0) == (0, 0, VIDEO_W, VIDEO_H)


def test_both_renderers_place_the_video_identically():
    """One helper, so the two views cannot drift apart again."""
    from vision.muscle_gui.render import CANVAS_H as MH, VIDEO_W as MW, _video_rect
    assert _video_rect(1280, 720) == video_rect(1280, 720, MW, MH)


# ---------------------------------------------------- anatomy registration --

def test_front_and_back_figures_get_identical_boxes():
    """Sizing each half from its own list length knocked them out of register.

    A curl's targets are almost all anterior (4 rows front, 1 back), which gave the
    two halves different figure boxes -- so the bodies were drawn at different
    vertical offsets and their target rows didn't line up either.
    """
    import vision.muscle_gui.render as R
    seen = []
    original = R._draw_target_view

    def _spy(canvas, x, y, w, h, view, rows, activations, phase, list_h):
        seen.append((y, h, list_h))
        return original(canvas, x, y, w, h, view, rows, activations, phase,
                        list_h)

    R._draw_target_view = _spy
    try:
        pose = make_arm_pose(95.0, 120.0)
        R.render_muscle_frame(np.full((720, 1280, 3), 40, np.uint8), pose,
                             compute_arm_metrics(pose), _session(), 1.0,
                             workout="arms", tracker=PhaseTracker())
    finally:
        R._draw_target_view = original
    assert len(seen) == 2
    assert seen[0] == seen[1], f"front/back layouts differ: {seen}"


# ----------------------------------------------------- end-to-end rendering --

def test_muscle_view_renders():
    from vision.muscle_gui.render import CANVAS_W as MUSCLE_W
    frame = np.full((720, 1280, 3), 40, np.uint8)
    pose = make_arm_pose(95.0, 120.0)
    out = render_muscle_frame(frame, pose, compute_arm_metrics(pose),
                              _session(3, reps=4), 20.0,
                              tracker=PhaseTracker(), fps=22.0, stale=True)
    assert out.shape == (CANVAS_H, MUSCLE_W, 3)


@pytest.mark.parametrize("frame_shape", [(720, 1280), (480, 640), (1080, 1920)])
@pytest.mark.parametrize("n_flags", [0, 3])
def test_panel_renders_at_canvas_size_for_any_capture(frame_shape, n_flags):
    frame = np.full((*frame_shape, 3), 40, np.uint8)
    pose = make_arm_pose(95.0, 150.0, shoulder_flexion_deg=40.0)
    out = render_app_frame(frame, pose, compute_arm_metrics(pose),
                           _session(n_flags, reps=4), 20.0, fps=22.0)
    assert out.shape == (CANVAS_H, CANVAS_W, 3)


def test_status_strip_is_skipped_when_there_is_no_letterbox_band():
    """With a 4:3 camera the band doesn't exist; the strip must not cover video."""
    from PIL import Image
    from vision.gui import draw_status_strip
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
    before = np.array(canvas).copy()
    draw_status_strip(canvas, video_rect(640, 480), ArmMetrics(), fps=30.0)
    assert np.array_equal(np.array(canvas), before), "strip drew over a full frame"


def test_status_strip_draws_in_the_band_of_a_widescreen_frame():
    from PIL import Image
    from vision.gui import draw_status_strip
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (0, 0, 0))
    draw_status_strip(canvas, video_rect(1280, 720), ArmMetrics(), fps=30.0)
    assert np.array(canvas).any(), "expected the strip to render in the band"


def test_panel_and_muscle_views_share_one_card_list():
    """Column A is gui.py's list, so the layouts cannot diverge silently."""
    import vision.muscle_gui.render as R
    assert R.arm_panel_cards is arm_panel_cards
