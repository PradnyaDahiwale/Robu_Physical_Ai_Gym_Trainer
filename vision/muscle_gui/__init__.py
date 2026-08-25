"""GymMind AI -- muscle-map GUI (opt-in via `--gui muscles`).

A second render mode for vision/coach_app.py that replaces joint dots with
muscle shapes shaded by *inferred* activation, plus load markers at the joints.

    from vision.muscle_gui import render_muscle_frame, PhaseTracker

    tracker = PhaseTracker()                    # keep one per session
    frame = render_muscle_frame(bgr, pose, metrics, session, t_now,
                                fused=fused, workout="arms", tracker=tracker)

Module map:
    anatomy.py      muscle geometry from keypoints (pure)
    activation.py   angle -> inferred activation curves + plausibility gate (pure)
    load_points.py  measured glove pressure vs estimated joint load (pure)
    render.py       Pillow compositing; the only impure module

Activation here is INFERRED from joint geometry, never measured. See
REFERENCES.md for sources and for the full list of what this deliberately does
not model.
"""

from .activation import (Activation, PhaseTracker, compute_activations,
                         summarize)
from .load_points import LoadPoint, load_points_for
from .render import activation_color, render_muscle_frame

__all__ = [
    "Activation",
    "LoadPoint",
    "PhaseTracker",
    "activation_color",
    "compute_activations",
    "load_points_for",
    "render_muscle_frame",
    "summarize",
]
