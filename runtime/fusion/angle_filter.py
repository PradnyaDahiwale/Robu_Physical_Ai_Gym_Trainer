"""Temporal filtering for joint angles -- the precision half of the accuracy work.

Why this exists: until now every angle reached the UI, the rep counter and the
hold detector exactly as the pose model produced it, frame by frame. BlazePose
landmarks jitter by a couple of pixels between frames even on a still subject,
and a couple of pixels at the wrist is several degrees at the elbow. That noise
was visible as twitching gauges and audible as rep counts that changed their mind.

## What this is

A two-state Kalman filter per angle channel, state = [angle, angular velocity],
constant-velocity process model. Two states rather than one matters: a plain
low-pass (EMA) buys smoothness only by adding lag, so during the fast part of a
rep the displayed angle trails the real one, and the rep thresholds fire late. By
carrying velocity explicitly, this tracks a moving joint with far less lag at the
same amount of smoothing -- which is the whole reason a real IMU pipeline uses a
complementary/Kalman filter instead of averaging.

A second, less obvious win: ArmRepCounter reports ROM as `max_elbow - min_elbow`
over a rep, and the min/max of a NOISY signal are statistically biased outward by
roughly 2 sigma -- about 6 deg of phantom ROM on raw landmarks. Filtering removes
most of that bias, so reported ROM becomes more accurate, not merely steadier.

## Rate observations

`update()` accepts an optional `rate_dps`, applied as a second scalar
observation. Feed it ONLY from an independent sensor -- a real glove's MPU6050
gyro. Do NOT feed it a rate obtained by differencing the same angle measurement
that was just passed in as `measured`: that is the same information arriving
twice, and the filter would shrink its covariance as though two sensors agreed
when only one ever spoke. The virtual IMU
(runtime/sensor_manager/virtual_imu.py) is therefore a *consumer* of this
filter's output, never a source of `rate_dps`.

## Dropouts

A missing measurement (occlusion, a confidence dip) is not the same as a joint
that vanished. Rather than blanking the value -- which resets rep state and makes
the UI flicker -- the filter predicts forward for up to `max_coast_s` and marks
the result `stale`. Past that it returns None, because integrating a velocity
estimate indefinitely produces confident nonsense.

Pure and deterministic in the same sense as the decision_engine modules: time
arrives as a parameter, there is no wall clock and no I/O, so every behaviour
below is testable with synthetic timestamps.

Angles here are interior joint angles in [0, 180] and never wrap, so no angular
normalisation is applied. Do not route the forearm-rotation proxy through this --
it spans [-180, 180] and wraps, which this filter would smooth straight through.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class AngleFilterConfig:
    """Noise model for one channel. Units are the channel's own units.

    Defaults are tuned for degrees. `MetricsFilter` overrides them for the
    dimensionless depth ratio.
    """
    # Std dev of one angle measurement. ~3 deg is the observed frame-to-frame
    # spread of a MediaPipe-derived joint angle on a still subject at gym
    # distance; raise it to smooth harder, lower it to track harder.
    meas_noise: float = 3.0
    # Std dev of a rate observation, when an independent gyro supplies one.
    rate_noise: float = 25.0
    # Process noise: how much angular ACCELERATION the model allows, in
    # units/s^2. This is the smoothness/responsiveness knob, and the only
    # constant here that was tuned rather than reasoned. Measured against a
    # synthetic curl (170->40 deg in 0.8 s, 0.2 s pause, back up) at 30 fps with
    # 3 deg of injected Gaussian landmark noise, averaged over 8 seeds:
    #
    #   accel_noise   still sigma   mid-rep error   turnaround overshoot
    #            15       1.23 deg        11.74 deg            23.39 deg
    #            30       1.45 deg         4.92 deg            14.25 deg
    #            60       1.70 deg         2.22 deg             8.49 deg
    #           150       ~2.0 deg         ~1.8 deg             ~5.0 deg
    #           250       2.23 deg         1.89 deg             4.20 deg
    #           900       2.67 deg         2.19 deg             4.70 deg
    #
    # The binding constraint is the TURNAROUND, not the still case: peak curl is
    # exactly where ArmRepConfig.curl_enter and the hold detector fire, so an
    # overshoot there would mis-time reps and inflate reported ROM. That rules out
    # the very smooth low end despite its attractive still-sigma. 150 halves the
    # visible jitter while tracking a real rep to ~2 deg and holding overshoot to
    # ~5 deg.
    accel_noise: float = 150.0
    # How long to predict through a measurement dropout before giving up.
    max_coast_s: float = 0.30
    # A gap longer than this means the channel was not being observed at all
    # (paused, workout switched); re-seed rather than integrating across it.
    max_dt_s: float = 0.50


@dataclass(frozen=True)
class FilteredAngle:
    """One channel's filtered state for one frame."""
    value: float | None            # filtered angle, None when unavailable
    velocity: float | None = None  # units/s, signed; the filter's own estimate
    raw: float | None = None        # the measurement this frame, if any
    stale: bool = False             # True => coasted, no fresh measurement
    age_s: float = 0.0              # time since the last real measurement

    @property
    def ok(self) -> bool:
        return self.value is not None


@dataclass
class AngleTracker:
    """Two-state Kalman filter for a single angle channel.

    2x2 matrices are written out as scalars rather than pulled through numpy:
    this module is imported on the per-frame hot path for ~8 channels, and the
    explicit form is both faster and easier to read than the array version.
    """
    cfg: AngleFilterConfig = field(default_factory=AngleFilterConfig)

    # State: angle and angular velocity.
    _x0: float = 0.0
    _x1: float = 0.0
    # Covariance, symmetric so p01 == p10.
    _p00: float = 0.0
    _p01: float = 0.0
    _p11: float = 0.0
    _t: float | None = None          # time of the last update() call
    _t_meas: float | None = None     # time of the last real measurement
    _seeded: bool = False

    def reset(self) -> None:
        self._seeded = False
        self._t = None
        self._t_meas = None

    def _seed(self, t: float, measured: float) -> None:
        self._x0 = measured
        self._x1 = 0.0
        # Start with the measurement's own variance on position and a generous
        # velocity variance -- the first frame says nothing about rate.
        self._p00 = self.cfg.meas_noise ** 2
        self._p01 = 0.0
        self._p11 = (self.cfg.accel_noise * 0.1) ** 2
        self._t = t
        self._t_meas = t
        self._seeded = True

    def _predict(self, dt: float) -> None:
        """Advance the state by dt under a constant-velocity model."""
        # x = F x, with F = [[1, dt], [0, 1]]
        self._x0 += self._x1 * dt
        # P = F P F' + Q, Q from a white-noise-acceleration model:
        #   Q = sigma_a^2 * [[dt^3/3, dt^2/2], [dt^2/2, dt]]
        va = self.cfg.accel_noise ** 2
        p00 = (self._p00 + dt * (2.0 * self._p01 + dt * self._p11)
               + va * dt ** 3 / 3.0)
        p01 = self._p01 + dt * self._p11 + va * dt ** 2 / 2.0
        p11 = self._p11 + va * dt
        self._p00, self._p01, self._p11 = p00, p01, p11

    def _update_position(self, z: float) -> None:
        """Scalar measurement update with H = [1, 0]."""
        s = self._p00 + self.cfg.meas_noise ** 2
        if s <= 0.0:
            return
        k0 = self._p00 / s
        k1 = self._p01 / s
        residual = z - self._x0
        self._x0 += k0 * residual
        self._x1 += k1 * residual
        # P = (I - K H) P
        p00 = (1.0 - k0) * self._p00
        p01 = (1.0 - k0) * self._p01
        p11 = self._p11 - k1 * self._p01
        self._p00, self._p01, self._p11 = p00, p01, p11

    def _update_rate(self, z: float) -> None:
        """Scalar measurement update with H = [0, 1] -- independent gyro only."""
        s = self._p11 + self.cfg.rate_noise ** 2
        if s <= 0.0:
            return
        k0 = self._p01 / s
        k1 = self._p11 / s
        residual = z - self._x1
        self._x0 += k0 * residual
        self._x1 += k1 * residual
        p00 = self._p00 - k0 * self._p01
        p01 = (1.0 - k1) * self._p01
        p11 = (1.0 - k1) * self._p11
        self._p00, self._p01, self._p11 = p00, p01, p11

    def update(self, t: float, measured: float | None,
               rate: float | None = None) -> FilteredAngle:
        """Advance one frame.

        t        -- monotonic seconds.
        measured -- this frame's raw angle, or None if unavailable.
        rate     -- angular rate from an INDEPENDENT sensor, or None. Never pass
                    a rate differentiated from `measured`; see the module
                    docstring.
        """
        cfg = self.cfg

        if not self._seeded:
            if measured is None:
                return FilteredAngle(value=None)
            self._seed(t, measured)
            return FilteredAngle(value=self._x0, velocity=0.0, raw=measured,
                                 stale=False, age_s=0.0)

        dt = t - (self._t if self._t is not None else t)
        if dt < 0.0 or dt > cfg.max_dt_s:
            # Time went backwards, or the channel went unobserved long enough
            # that coasting across the gap would be fiction.
            if measured is None:
                self.reset()
                return FilteredAngle(value=None)
            self._seed(t, measured)
            return FilteredAngle(value=self._x0, velocity=0.0, raw=measured,
                                 stale=False, age_s=0.0)

        self._t = t
        if dt > 0.0:
            self._predict(dt)

        if measured is not None:
            self._update_position(measured)
            if rate is not None:
                self._update_rate(rate)
            self._t_meas = t
            return FilteredAngle(value=self._x0, velocity=self._x1,
                                 raw=measured, stale=False, age_s=0.0)

        # No measurement: coast on the prediction, but only briefly.
        age = t - (self._t_meas if self._t_meas is not None else t)
        if age > cfg.max_coast_s:
            # Give up rather than integrate a velocity estimate indefinitely,
            # and drop the state so the next measurement re-seeds cleanly
            # instead of snapping back from a drifted prediction.
            self.reset()
            return FilteredAngle(value=None, velocity=None, raw=None,
                                 stale=True, age_s=age)
        return FilteredAngle(value=self._x0, velocity=self._x1, raw=None,
                             stale=True, age_s=age)


# --- Metric-set wrapper -----------------------------------------------------

# Which fields of each metric dataclass get filtered, and with what noise model.
#
# Deliberately NOT filtered:
#   *_forearm_rotation_deg -- wraps at +/-180 (see module docstring).
_ARM_CHANNELS = ("l_elbow_angle_deg", "r_elbow_angle_deg",
                 "l_shoulder_flexion_deg", "r_shoulder_flexion_deg")




@dataclass(frozen=True)
class FilteredMetrics:
    """A filtered metric set plus the per-channel filter state behind it."""
    metrics: object                                    # same type as the input
    channels: dict[str, FilteredAngle] = field(default_factory=dict)

    def stale_channels(self) -> tuple[str, ...]:
        """Channels currently coasting through a dropout."""
        return tuple(name for name, ch in self.channels.items()
                     if ch.stale and ch.ok)

    def velocity(self, channel: str) -> float | None:
        ch = self.channels.get(channel)
        return ch.velocity if ch else None


@dataclass
class MetricsFilter:
    """Applies AngleTrackers across a whole ArmMetrics set.

    Keep one instance per session. Returns a COPY of the metrics with filtered
    values substituted, so the caller's raw object is never mutated and the rest
    of the pipeline needs no changes to benefit.
    """
    cfg: AngleFilterConfig = field(default_factory=AngleFilterConfig)
    _trackers: dict[str, AngleTracker] = field(default_factory=dict)

    def _tracker(self, name: str) -> AngleTracker:
        t = self._trackers.get(name)
        if t is None:
            t = AngleTracker(cfg=self.cfg)
            self._trackers[name] = t
        return t

    def update(self, t: float, metrics, workout: str = "arms",
               rates: dict[str, float | None] | None = None) -> FilteredMetrics:
        # `workout` is retained for call-site compatibility; there is only one.
        """Filter every channel of one metric set.

        rates -- optional per-channel rate observations from an INDEPENDENT
                 sensor (a real glove gyro). Omit for vision-only operation.
        """
        rates = rates or {}
        names = _ARM_CHANNELS

        out: dict[str, FilteredAngle] = {}
        updates: dict[str, float | None] = {}
        for name in names:
            raw = getattr(metrics, name, None)
            ch = self._tracker(name).update(t, raw, rates.get(name))
            out[name] = ch
            # Preserve the rounding convention the metrics module uses, so a
            # filtered value formats identically to a raw one.
            updates[name] = None if ch.value is None else round(ch.value, 2)

        # `valid` describes whether this frame's geometry is usable, and a briefly
        # coasted value IS usable -- that is the entire point of coasting. Without
        # this, coach_app's arm path (`elbow_deg if metrics.valid else None`) would
        # throw away every coasted frame and the dropout bridging would do nothing.
        # The reason string records that the value came from the filter, so the
        # distinction is never lost, only handled.
        coasted = any(ch.stale and ch.ok for ch in out.values())
        if coasted and not getattr(metrics, "valid", False):
            updates["valid"] = True
            updates["reason"] = f"coasted ({getattr(metrics, 'reason', '')})"

        return FilteredMetrics(metrics=replace(metrics, **updates),
                               channels=out)

    def reset(self) -> None:
        for t in self._trackers.values():
            t.reset()
