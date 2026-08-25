"""GymMind AI -- anatomical body chart for the muscle panel.

A schematic front/back human figure whose muscle regions are filled by activation
level. This complements the live video overlay rather than replacing it:

  live overlay  muscles sit on the user's actual moving body, so they must be
                generated procedurally and deform to arbitrary poses. Accurate in
                position, necessarily crude in outline.
  body chart    a fixed, properly-proportioned figure. Anatomically legible
                because the outline is authored once, but it does not follow the
                user. This file.

Both views are driven by the same `Activation` list, so they can never disagree.

## Coordinate space and data shape

Polygons live in a 100 x 200 design space (x right, y down, figure centred on
x=50) and are scaled to whatever box the panel gives them. The structure
deliberately mirrors the `react-native-body-highlighter` schema -- a list of
`{slug, path: {left, right, common}}` -- so its MIT-licensed artist-drawn
coordinates can be dropped in later as a pure data swap, with no code change:

    npm pack react-native-body-highlighter    # MIT; attribution required

These polygons are hand-authored instead, because the coordinate data could not
be retrieved in this environment. They are schematic, not artistic.

## Side convention

`left`/`right` are ANATOMICAL, matching `Activation.side`. In the FRONT view the
subject faces the viewer, so anatomical left is drawn on the viewer's right
(x > 50). In the BACK view the sides are as drawn (x > 50 is anatomical right).
Getting this backwards would silently mirror any left/right asymmetry, so the
mapping lives in one place: `_side_x()`.
"""

from __future__ import annotations

from dataclasses import dataclass

DESIGN_W = 100.0
DESIGN_H = 200.0

VIEW_FRONT = "front"
VIEW_BACK = "back"


@dataclass(frozen=True)
class Region:
    """One fillable muscle region of the chart."""
    slug: str                                  # chart-local name
    polygons: tuple[tuple[tuple[float, float], ...], ...]
    side: str | None                           # "left" | "right" | None (midline)


def _mirror(points: tuple[tuple[float, float], ...]
            ) -> tuple[tuple[float, float], ...]:
    """Reflect a polygon across the figure's midline (x=50)."""
    return tuple((DESIGN_W - x, y) for x, y in points)


# --- Body outline (drawn as a silhouette beneath the muscle regions) ---------
# Not a muscle; purely the figure it all hangs on.
_OUTLINE_FRONT = (
    (50.0, 3.0), (56.0, 5.0), (58.5, 12.0), (56.5, 20.0), (54.0, 23.0),
    (56.0, 27.0), (64.0, 29.5), (70.0, 34.0), (72.5, 44.0), (74.5, 58.0),
    (77.0, 74.0), (78.5, 88.0), (74.0, 90.0), (71.5, 76.0), (69.0, 62.0),
    (67.0, 74.0), (65.5, 88.0),
    (34.5, 88.0),
    (33.0, 74.0),
    (31.0, 62.0), (28.5, 76.0), (26.0, 90.0), (21.5, 88.0), (23.0, 74.0),
    (25.5, 58.0), (27.5, 44.0), (30.0, 34.0), (36.0, 29.5), (44.0, 27.0),
    (46.0, 23.0), (43.5, 20.0), (41.5, 12.0), (44.0, 5.0),
)


def outline(view: str) -> tuple[tuple[float, float], ...]:
    """Figure silhouette for a view. Front and back share one outline."""
    return _OUTLINE_FRONT


# --- Muscle region polygons -------------------------------------------------
# Authored for the figure's viewer-right side (x > 50) and mirrored for the
# other. Shapes are schematic: enough to be recognisable at ~110 px wide, which
# is all the panel affords.

# Shoulder cap.
_DELTOID = ((62.0, 30.0), (68.5, 33.0), (72.0, 39.0), (72.5, 46.0),
            (68.0, 45.0), (64.5, 40.0), (62.0, 35.0))
# Upper arm, anterior.
_BICEPS = ((66.5, 46.0), (71.5, 47.5), (73.5, 56.0), (74.0, 64.0),
           (69.5, 64.5), (67.5, 56.0))
# Upper arm, posterior (back view).
_TRICEPS = ((66.0, 44.0), (71.5, 46.0), (74.0, 55.0), (74.5, 65.0),
            (69.0, 65.5), (66.5, 55.0))
# Forearm.
_FOREARM = ((69.5, 66.0), (74.5, 67.0), (77.5, 78.0), (78.5, 88.0),
            (74.0, 89.0), (71.5, 78.0))
# Upper chest / pectoral.
_CHEST = ((51.0, 33.0), (60.5, 31.5), (66.0, 35.0), (67.0, 43.0),
          (60.0, 48.0), (51.5, 47.0))
# Rectus abdominis column, one side of the midline.
_ABS = ((51.0, 49.0), (59.5, 50.0), (61.0, 62.0), (61.5, 74.0),
        (60.0, 84.0), (51.0, 85.0))
# Flank.
_OBLIQUES = ((60.5, 52.0), (66.0, 55.0), (67.5, 68.0), (66.0, 82.0),
             (61.0, 84.0), (62.0, 68.0))
# Upper trapezius, neck to shoulder.
_TRAPEZIUS = ((52.0, 25.0), (58.0, 27.0), (64.0, 30.0), (62.0, 34.0),
              (55.0, 31.0), (51.5, 30.0))
# Back view: mid/upper back mass.
_UPPER_BACK = ((51.0, 33.0), (61.0, 32.0), (66.5, 38.0), (66.0, 52.0),
               (58.0, 56.0), (51.0, 55.0))
# Back view: erector column, lumbar.
_LOWER_BACK = ((51.0, 57.0), (58.5, 58.0), (61.5, 70.0), (61.0, 84.0),
               (55.0, 86.0), (51.0, 85.0))


_FRONT_SOURCE = (
    ("trapezius", _TRAPEZIUS, True),
    ("deltoids", _DELTOID, True),
    ("chest", _CHEST, True),
    ("biceps", _BICEPS, True),
    ("forearm", _FOREARM, True),
    ("abs", _ABS, True),
    ("obliques", _OBLIQUES, True),
)

_BACK_SOURCE = (
    ("trapezius", _TRAPEZIUS, True),
    ("deltoids", _DELTOID, True),
    ("upper-back", _UPPER_BACK, True),
    ("triceps", _TRICEPS, True),
    ("forearm", _FOREARM, True),
    ("lower-back", _LOWER_BACK, True),
)


def regions_for(view: str) -> tuple[Region, ...]:
    """Fillable regions for a view, with anatomical sides resolved.

    In the FRONT view the subject faces the viewer, so the polygon drawn at
    x > 50 is the subject's anatomical LEFT. In the BACK view we see the subject
    from behind, so x > 50 is their anatomical RIGHT. Encoding it here once keeps
    every caller from having to think about it.
    """
    source = _FRONT_SOURCE if view == VIEW_FRONT else _BACK_SOURCE
    drawn_side = "left" if view == VIEW_FRONT else "right"
    mirrored_side = "right" if view == VIEW_FRONT else "left"

    out: list[Region] = []
    for slug, points, _per_side in source:
        out.append(Region(slug, (points,), drawn_side))
        out.append(Region(slug, (_mirror(points),), mirrored_side))
    return tuple(out)


# --- Mapping from computed muscles to chart regions -------------------------
# Our activation ids are anatomical; the chart's slugs are the coarser groups a
# body diagram can show. Several ids can share a slug (none currently do), and
# some ids have no region at all -- upper_trapezius maps to a region present in
# both views, while forearm_flexors folds into the generic forearm.
MUSCLE_TO_SLUG = {
    "biceps_brachii": "biceps",
    "forearm_flexors": "forearm",
    "anterior_deltoid": "deltoids",
    "upper_trapezius": "trapezius",
    "abdominals": "abs",
}

# Which view actually shows each slug, so a workout can be given the view that
# displays the most of its muscles.
FRONT_SLUGS = frozenset(slug for slug, _p, _s in _FRONT_SOURCE)
BACK_SLUGS = frozenset(slug for slug, _p, _s in _BACK_SOURCE)

# Which ASPECT of the body each muscle actually belongs to.
#
# Distinct from slug membership above, and the distinction matters. Some regions
# exist in both figures because the structure is visible from either side -- a
# deltoid wraps the shoulder, a forearm is a whole limb segment -- so shading them
# on the back figure is anatomically fine. But *listing* "Anterior deltoid" as a
# POSTERIOR target would be wrong. Shading uses slugs; the target lists use this.
ANTERIOR = "anterior"
POSTERIOR = "posterior"

MUSCLE_ASPECT = {
    "biceps_brachii": ANTERIOR,
    "forearm_flexors": ANTERIOR,
    "anterior_deltoid": ANTERIOR,
    "abdominals": ANTERIOR,
    "upper_trapezius": POSTERIOR,
}


def aspect_for_view(view: str) -> str:
    return ANTERIOR if view == VIEW_FRONT else POSTERIOR


def activation_by_slug(activations, view: str) -> dict[tuple[str, str], object]:
    """Index activations by (chart slug, anatomical side) for one view.

    Midline muscles (side=None, e.g. abdominals) are written to both sides so the
    region fills symmetrically.
    """
    wanted = FRONT_SLUGS if view == VIEW_FRONT else BACK_SLUGS
    out: dict[tuple[str, str], object] = {}
    for act in activations:
        slug = MUSCLE_TO_SLUG.get(act.muscle_id)
        if slug is None or slug not in wanted:
            continue
        sides = (act.side,) if act.side else ("left", "right")
        for side in sides:
            key = (slug, side)
            prev = out.get(key)
            # Keep the higher level when two muscles share a region.
            if prev is None or (getattr(act, "level", None) or -1.0) > (
                    getattr(prev, "level", None) or -1.0):
                out[key] = act
    return out


def scale_polygon(points, box: tuple[float, float, float, float]):
    """Scale a design-space polygon into a pixel box (x0, y0, x1, y1).

    Aspect ratio is preserved and the figure centred, so a non-2:1 box letterboxes
    rather than distorting the anatomy.
    """
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    s = min(bw / DESIGN_W, bh / DESIGN_H)
    ox = x0 + (bw - DESIGN_W * s) / 2.0
    oy = y0 + (bh - DESIGN_H * s) / 2.0
    return [(ox + x * s, oy + y * s) for x, y in points]
