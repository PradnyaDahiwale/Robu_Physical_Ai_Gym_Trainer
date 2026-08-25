"""GymMind AI -- muscle geometry from tracked keypoints.

Muscles attach to bones, and a pose keypoint IS a bone endpoint, so a muscle
belly can be placed geometrically without any extra sensing: pick two
attachment points expressed as fractions along tracked bone segments, then
inflate a spindle (fusiform) polygon between them.

Everything here is pure geometry over a normalized Pose (vision/keypoints.py) --
no camera, no model, no state. Coordinates stay in normalized [0,1] space so the
shapes are resolution-independent like the rest of the pipeline.

What this file deliberately does NOT model, and why (see REFERENCES.md):
  - Individual muscle heads. 13 keypoints cannot separate rectus femoris from
    vastus intermedius; the latter is not even visible without dissecting the
    former. Groups are modelled as one belly and named as groups.
  - Calves. Ankle angle needs foot landmarks. MediaPipe has them (indices 29-32)
    but vision/pose_backend.py's _MP_MAP omits them, and MoveNet's 17 COCO
    keypoints have no feet at all -- adding calves would make this mode
    backend-dependent.
  - Coronal-plane stabilizers (gluteus medius/minimus). Invisible from the
    sagittal view the metrics assume (vision/metrics.py:6).

Anterior/posterior placement depends on which way the subject faces, which is
inferred once per frame by `facing_sign()` and passed in -- a muscle's `bulge`
is signed relative to the bone segment, then flipped to match.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vision.keypoints import KP, Pose

# Role names. Ordering matters for rendering (primaries drawn last, on top).
ROLE_PRIMARY = "primary"
ROLE_SYNERGIST = "synergist"
ROLE_STABILIZER = "stabilizer"
ROLE_DRAW_ORDER = (ROLE_STABILIZER, ROLE_SYNERGIST, ROLE_PRIMARY)

# Confidence in the *geometry*, not the activation. "low" means the muscle is
# plausibly placed but the sagittal view can't really see it (e.g. adductors sit
# medially, occluded by the near leg).
CONF_HIGH = "high"
CONF_LOW = "low"


# --- Attachment resolution --------------------------------------------------
# Side-relative tokens ("shoulder") resolve against the muscle's own side;
# absolute tokens ("l_shoulder", "nose") resolve the same for both sides. This
# lets a midline muscle like the abdominals reference both hips explicitly while
# a per-side muscle like the biceps just says "shoulder".
_SIDE_TOKENS = {
    "left": {
        "shoulder": KP.L_SHOULDER, "elbow": KP.L_ELBOW, "wrist": KP.L_WRIST,
        "hip": KP.L_HIP,
    },
    "right": {
        "shoulder": KP.R_SHOULDER, "elbow": KP.R_ELBOW, "wrist": KP.R_WRIST,
        "hip": KP.R_HIP,
    },
}
_ABSOLUTE_TOKENS = {
    "l_shoulder": KP.L_SHOULDER, "r_shoulder": KP.R_SHOULDER,
    "l_hip": KP.L_HIP, "r_hip": KP.R_HIP,
    "nose": KP.NOSE,
}


def resolve_token(token: str, side: str | None) -> str:
    """Map an attachment token to a canonical KP name."""
    if token in _ABSOLUTE_TOKENS:
        return _ABSOLUTE_TOKENS[token]
    if side is None:
        raise ValueError(f"side-relative token {token!r} needs a side")
    try:
        return _SIDE_TOKENS[side][token]
    except KeyError:
        raise ValueError(f"unknown attachment token {token!r}") from None


@dataclass(frozen=True)
class Attachment:
    """A point at `frac` of the way along the segment token_a -> token_b.

    frac=0 sits exactly on token_a, frac=1 on token_b. Values outside [0,1]
    extrapolate past the joint, which is occasionally what anatomy wants (the
    biceps insertion is distal to the elbow, so it lives on the elbow->wrist
    segment rather than the shoulder->elbow one).
    """
    token_a: str
    token_b: str
    frac: float = 0.0

    def keypoints(self, side: str | None) -> tuple[str, str]:
        return resolve_token(self.token_a, side), resolve_token(self.token_b, side)

    def resolve(self, pose: Pose, side: str | None) -> tuple[float, float] | None:
        """Return the (x, y) position, or None if either keypoint is unusable."""
        ka, kb = self.keypoints(side)
        a = pose.get(ka)
        b = pose.get(kb)
        if a is None or b is None or not a.ok or not b.ok:
            return None
        return (a.x + (b.x - a.x) * self.frac,
                a.y + (b.y - a.y) * self.frac)


# --- Silhouette profiles ----------------------------------------------------
# A profile is a sequence of half-width multipliers (0..1) sampled evenly from
# the proximal attachment to the distal one. It IS the muscle's silhouette.
#
# Every muscle previously shared one sin(pi*t) curve, which is why they all came
# out as the same lens/oval shape at different sizes. Real muscles differ
# markedly in outline -- a deltoid is widest at the shoulder and tapers to a thin
# insertion, a quadriceps group swells low toward the knee, the abdominal wall is
# a near-parallel slab -- so each gets its own profile.

# Symmetric spindle, widest mid-belly. The classic fusiform muscle.
P_FUSIFORM = (0.14, 0.52, 0.82, 1.00, 0.97, 0.78, 0.46, 0.14)
# Widest at the origin, tapering to a narrow insertion: deltoid on the humerus.
P_TAPER_DOWN = (1.00, 0.94, 0.81, 0.65, 0.49, 0.34, 0.21, 0.10)
# Narrow origin swelling low: quadriceps mass sits toward the knee.
P_BULGE_LOW = (0.32, 0.54, 0.72, 0.87, 0.97, 1.00, 0.82, 0.38)
# Near-parallel slab: abdominal wall, erector column.
P_SLAB = (0.78, 0.94, 1.00, 1.00, 1.00, 0.97, 0.88, 0.72)
# Long and even with tapered ends: forearm flexors, hamstrings.
P_STRAP = (0.28, 0.68, 0.90, 1.00, 1.00, 0.90, 0.68, 0.32)
# Broad base narrowing to a point: upper trapezius toward the neck.
P_TRIANGLE = (1.00, 0.79, 0.61, 0.45, 0.32, 0.20, 0.11, 0.05)
# Broad and rounded, thickest early: gluteus maximus.
P_FAN = (0.58, 0.86, 1.00, 1.00, 0.89, 0.70, 0.48, 0.24)
# Twin bulge high, tapering hard into the Achilles tendon: calf group.
P_CALF = (0.46, 0.84, 1.00, 0.94, 0.73, 0.48, 0.28, 0.16)


def sample_profile(profile: tuple[float, ...], t: float) -> float:
    """Linearly interpolate a profile at t in [0, 1]."""
    if not profile:
        return 0.0
    if len(profile) == 1:
        return profile[0]
    t = max(0.0, min(1.0, t))
    pos = t * (len(profile) - 1)
    i = int(pos)
    if i >= len(profile) - 1:
        return profile[-1]
    frac = pos - i
    return profile[i] + (profile[i + 1] - profile[i]) * frac


@dataclass(frozen=True)
class MuscleDef:
    """One muscle (or muscle group) as a drawable, keypoint-anchored shape."""
    id: str                      # stable key, matches activation.py output
    name: str                    # display name
    role: str                    # ROLE_*
    proximal: Attachment
    distal: Attachment
    width: float = 0.25          # belly thickness as a fraction of BODY scale,
                                  # not of the muscle's own length -- see
                                  # body_scale() for why.
    bulge: float = 1.0           # signed lateral offset: +1 anterior, -1 posterior
    profile: tuple[float, ...] = P_FUSIFORM   # silhouette; see P_* above
    per_side: bool = True        # False for midline muscles (abs, erectors)
    confidence: str = CONF_HIGH
    note: str = ""               # shown in the panel for low-confidence muscles

    def required_keypoints(self, side: str | None) -> tuple[str, ...]:
        return tuple(set(self.proximal.keypoints(side)
                         + self.distal.keypoints(side)))


# --- Muscle sets ------------------------------------------------------------
# Attachment fractions are anatomy translated into segment coordinates; the
# sources for each are cited in REFERENCES.md.

_ARM_MUSCLES = (
    # Origin on the scapula (~shoulder), insertion at the radial tuberosity --
    # distal to the elbow, hence an attachment on the elbow->wrist segment.
    MuscleDef(
        id="biceps_brachii", name="Biceps brachii", role=ROLE_PRIMARY,
        proximal=Attachment("shoulder", "elbow", 0.02),
        distal=Attachment("elbow", "wrist", 0.20),
        width=0.22, bulge=1.0, profile=P_FUSIFORM,
    ),
    # Wrist/finger flexor group on the anterior forearm. Modelled as one belly:
    # no landmark distinguishes brachioradialis from the flexor group.
    MuscleDef(
        id="forearm_flexors", name="Forearm flexors", role=ROLE_SYNERGIST,
        proximal=Attachment("elbow", "wrist", 0.08),
        distal=Attachment("elbow", "wrist", 0.85),
        width=0.17, bulge=1.0, profile=P_STRAP,
    ),
    # Deltoid caps the shoulder and runs a third of the way down the humerus --
    # widest at the origin, tapering to a narrow insertion.
    MuscleDef(
        id="anterior_deltoid", name="Anterior deltoid", role=ROLE_SYNERGIST,
        proximal=Attachment("shoulder", "elbow", -0.10),
        distal=Attachment("shoulder", "elbow", 0.32),
        width=0.18, bulge=1.0, profile=P_TAPER_DOWN,
    ),
    # Neck-base to shoulder. Approximated with the shoulder midpoint standing in
    # for the cervical/thoracic origin, which has no landmark of its own.
    MuscleDef(
        id="upper_trapezius", name="Upper trapezius", role=ROLE_STABILIZER,
        proximal=Attachment("l_shoulder", "r_shoulder", 0.5),
        distal=Attachment("shoulder", "elbow", 0.05),
        width=0.16, bulge=-1.0, profile=P_TRIANGLE,
    ),
    MuscleDef(
        id="abdominals", name="Abdominals", role=ROLE_STABILIZER,
        proximal=Attachment("l_shoulder", "r_shoulder", 0.5),
        distal=Attachment("l_hip", "r_hip", 0.5),
        width=0.26, bulge=1.0, profile=P_SLAB, per_side=False,
    ),
)

# Upper body only (ADR-0015); the squat set and its leg muscles are gone.
MUSCLE_SETS = {"arms": _ARM_MUSCLES}


def muscles_for(workout: str) -> tuple[MuscleDef, ...]:
    """Muscle set for a workout, ordered so primaries draw on top."""
    muscles = MUSCLE_SETS.get(workout, ())
    return tuple(sorted(muscles, key=lambda m: ROLE_DRAW_ORDER.index(m.role)))


# --- Facing + polygon construction ------------------------------------------

def facing_sign(pose: Pose) -> float:
    """+1 if the subject appears to face image-right, -1 if image-left.

    Anterior muscles must bulge toward the front of the body, but "front" in
    image space depends which way the subject turned. The nose leads the face,
    so its horizontal offset from the shoulder midpoint gives the direction.
    Falls back to +1 when the nose is missing (a coin flip either way, and the
    shapes stay anatomically sane -- just mirrored).
    """
    nose = pose.get(KP.NOSE)
    ls = pose.get(KP.L_SHOULDER)
    rs = pose.get(KP.R_SHOULDER)
    if nose is None or not nose.ok or ls is None or rs is None:
        return 1.0
    if not (ls.ok and rs.ok):
        return 1.0
    shoulder_mid_x = (ls.x + rs.x) / 2.0
    dx = nose.x - shoulder_mid_x
    # A near-zero offset means face-on; direction is then arbitrary, so pick +1
    # rather than letting noise flip the anatomy frame-to-frame.
    if abs(dx) < 1e-3:
        return 1.0
    return 1.0 if dx > 0 else -1.0


def body_scale(pose: Pose) -> float | None:
    """A view-stable size reference: torso length (shoulder mid -> hip mid).

    Muscle girth must NOT be scaled off the muscle's own projected length. When a
    limb rotates toward the camera its projection foreshortens -- at squat depth
    the thigh can project to a fraction of its true length -- and a length-scaled
    belly would shrink to a sliver even though real girth is unchanged. The torso
    is the most stable proxy available from 13 keypoints: it foreshortens far
    less than the limbs during either squat or curl.

    Returns None if the shoulders or hips aren't usable.
    """
    ls, rs = pose.get(KP.L_SHOULDER), pose.get(KP.R_SHOULDER)
    lh, rh = pose.get(KP.L_HIP), pose.get(KP.R_HIP)
    if not all(k is not None and k.ok for k in (ls, rs, lh, rh)):
        return None
    sh_mid = ((ls.x + rs.x) / 2.0, (ls.y + rs.y) / 2.0)
    hip_mid = ((lh.x + rh.x) / 2.0, (lh.y + rh.y) / 2.0)
    torso = math.hypot(sh_mid[0] - hip_mid[0], sh_mid[1] - hip_mid[1])
    return torso if torso > 1e-6 else None


def muscle_polygon(mdef: MuscleDef, pose: Pose, side: str | None,
                   facing: float = 1.0, scale: float | None = None,
                   n_points: int = 14) -> list[tuple[float, float]] | None:
    """Silhouette polygon for one muscle in normalized coords, or None.

    Returns None when any attachment keypoint is missing or low-confidence, or
    when the body scale can't be established -- callers render such muscles as
    "no data" rather than guessing a position.

    The outline comes from the muscle's own `profile` (see the P_* constants), so
    a deltoid tapers and a quadriceps swells low instead of every muscle sharing
    one lens shape. It is offset laterally by `bulge * facing` so anterior muscles
    sit on the side the subject faces. Thickness comes from `scale` (the torso
    reference), not the muscle's projected length, so a foreshortened limb keeps a
    believable girth.
    """
    p = mdef.proximal.resolve(pose, side)
    d = mdef.distal.resolve(pose, side)
    if p is None or d is None:
        return None
    if scale is None:
        scale = body_scale(pose)
    if scale is None:
        return None

    ax, ay = p
    bx, by = d
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None

    # Unit vector along the muscle, and its perpendicular.
    ux, uy = dx / length, dy / length
    px, py = -uy, ux

    # Thickness from the body reference, but never so wide relative to the
    # projected length that the belly reads as a blob rather than a muscle. The
    # cap matters most for short muscles (deltoid, glute) where body-scaled width
    # would otherwise exceed their own length.
    half_w = min(mdef.width * scale * 0.5, length * 0.32)
    offset = mdef.bulge * facing * half_w * 0.55

    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for i in range(n_points):
        t = i / (n_points - 1)
        w = half_w * sample_profile(mdef.profile, t)
        cx = ax + dx * t + px * offset
        cy = ay + dy * t + py * offset
        upper.append((cx + px * w, cy + py * w))
        lower.append((cx - px * w, cy - py * w))
    return upper + list(reversed(lower))


def sides_for(mdef: MuscleDef) -> tuple[str | None, ...]:
    """Which sides a muscle should be drawn for."""
    return ("left", "right") if mdef.per_side else (None,)
