"""Actuator torque-speed model for the sim2sim recorders.

Two laws, both JOINT-side (the space mjlab clips in; the DHAV-1 knee, 2:1 after
the actuator, has 2x the motor torque at half the motor speed):

``quadratic`` -- the measured leg curve (xTerra torque-sensor data, P50 fit,
motoring side), as ``xterra_loco/mjlab/actuator/quadratic_dc_actuator.py``::

    drive    = clamp(c0 - c1 |dq| - c2 dq^2, 0, effort_limit)
    tau in [-drive, drive]

Braking follows the motoring curve flipped about the speed axis (xTerra's
instruction). Checkpoints trained before 2026-11-30 had braking at the full
effort_limit at any speed; deploy.yaml does not record which, so ``trained``
replays them with the flipped curve too. ``--brake-law flat`` restores the old
braking side (motoring keeps the curve)::

    dq >= 0: tau in [-effort_limit, drive]
    dq <  0: tau in [-drive, effort_limit]

``linear`` -- mjlab's ``DcMotorActuator`` (``dc_motor_clip``), bit-for-bit::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)

``linear`` is asymmetric: at speed the motor can still BRAKE at full torque
but can DRIVE less. ``quadratic`` is symmetric: |tau| <= drive(|dq|).

``--actuator-model``:
  measured (default)  leg joints use the measured curve, whatever the checkpoint
                      was trained with -- it is the real robot. Wheels as
                      ``trained``.
  trained             replay the checkpoint's own law from deploy.yaml. It
                      writes every curve as kind dc_motor; a leg joint whose
                      (saturation_effort, velocity_limit) equal the measured
                      plateau and zero-torque speed gets the measured curve,
                      any other the linear law (built-in table when the yaml
                      has no "actuator" block).
  ideal               flat effort cap, no droop.
"""

from __future__ import annotations

import argparse

import numpy as np

# Measured leg curve, mirroring dhav1w_constants.py (LEG_TVS_*), hip/thigh
# JOINT-side: tau = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2).
_LEG_COEFFS = (53.34, 0.9759, 0.04997)
_LEG_PLATEAU = 38.71
_KNEE_REDUCTION = 2.0
_KNEE_COEFFS = (_LEG_COEFFS[0] * _KNEE_REDUCTION, _LEG_COEFFS[1] * _KNEE_REDUCTION**2,
                _LEG_COEFFS[2] * _KNEE_REDUCTION**3)
# Keyed by a substring of the joint name: (c0, c1, c2, plateau).
_MEASURED = {
    "_hip_joint": (*_LEG_COEFFS, _LEG_PLATEAU),
    "_thigh_joint": (*_LEG_COEFFS, _LEG_PLATEAU),
    "_calf_joint": (*_KNEE_COEFFS, _LEG_PLATEAU * _KNEE_REDUCTION),
}

# Fallback table for old checkpoints whose deploy.yaml predates the "actuator"
# block: the linear law they were trained with. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # 40 N.m gear-10 leg actuator (old dhav1w_constants.py)
    "_hip_joint": (40.0, 19.0315),
    "_thigh_joint": (40.0, 19.0315),
    "_calf_joint": (80.0, 9.5157),  # 2:1 reduction after the motor
    # 14 N.m stall is measured, the 45 rad/s no-load speed is pinned to the
    # wheel command clip.
    "_wheel_joint": (14.0, 45.0),
}


def _quad_root(c0, c1, c2, level=0.0):
    """Positive speed where c0 - c1 w - c2 w^2 == level."""
    c = c0 - level
    if c2 == 0.0:
        return c / c1
    return (-c1 + np.sqrt(c1 * c1 + 4.0 * c2 * c)) / (2.0 * c2)


def _measured_for(jn, sat, v_nl):
    """The measured curve for joint jn if (sat, v_nl) are its plateau and
    zero-torque speed (a run trained on it), else None."""
    if sat is None or v_nl is None:
        return None
    hit = next((v for k, v in _MEASURED.items() if k in jn), None)
    if hit is None:
        return None
    if np.isclose(float(sat), hit[3], rtol=1e-3) and np.isclose(
            float(v_nl), _quad_root(*hit[:3]), rtol=1e-3):
        return hit
    return None


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("measured", "trained", "ideal"), default="measured",
        help="Torque limit law. 'measured' (default): the measured leg "
             "torque-speed curve for every checkpoint (the real robot); wheels "
             "as 'trained'. 'trained': the law in the checkpoint's deploy.yaml "
             "(linear DC motor for runs before the measured curve). 'ideal': "
             "flat effort cap.")
    parser.add_argument(
        "--brake-law", choices=("curve", "flat"), default="curve",
        help="Braking side of the quadratic (measured) leg law. 'curve' (default): "
             "the motoring curve flipped about the speed axis. 'flat': full "
             "effort cap at any speed (training before 2026-11-30); motoring "
             "keeps the curve. No effect on linear or flat-cap joints.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


def add_wheel_speed_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wheel-max-speed", type=float, default=None,
        help="Wheel free-spin ceiling [rad/s]. Sets the wheel joint damping so the wheel "
             "motor's driving torque at this speed just covers the joint's losses, "
             "drive(W) = frictionloss + damping x W (the derivation in dhav1w.xml). "
             "Default: the XML's damping (40 rad/s). Only the simulated plant changes; "
             "the policy, its deploy.yaml and the wheel action clip do not.")


def _wheel_drive(actuator, i, w):
    """Driving torque the wheel motor i can give at speed w >= 0."""
    eff = actuator.effort[i]
    if actuator.law[i] == "linear":
        return min(actuator.sat[i] * (1.0 - w / actuator.v_nl[i]), eff)
    if actuator.law[i] == "quadratic":
        c0, c1, c2 = actuator.coef[i]
        return float(np.clip(c0 - c1 * w - c2 * w * w, 0.0, eff))
    return eff


def _wheel_free_spin(actuator, i, friction, damping):
    """Speed where the wheel motor's drive equals frictionloss + damping x w."""
    lo, hi = 0.0, 1000.0
    if _wheel_drive(actuator, i, lo) <= friction:
        return 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _wheel_drive(actuator, i, mid) > friction + damping * mid:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def apply_wheel_max_speed(model, actuator, w_max=None) -> None:
    """Set the wheel free-spin ceiling of a loaded MuJoCo model (``--wheel-max-speed``).

    With ``w_max`` the wheel joint damping becomes (drive(w_max) - frictionloss) / w_max,
    drive from the wheel law ``actuator`` clips with. Either way the resulting ceiling is
    stored as ``actuator.wheel_max_speed`` (rad/s), for the eval metrics and plots. Call
    it once per model, before any change to the wheel frictionloss (stage-1 wheel lock)
    or ``actuator.scale_torque``."""
    import mujoco

    speeds = []
    for i, jn in enumerate(actuator.names):
        if "_wheel_joint" not in jn:
            continue
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise ValueError(f"wheel joint {jn!r} not in the MuJoCo model")
        dof = model.jnt_dofadr[jid]
        friction = float(model.dof_frictionloss[dof])
        if w_max is not None:
            damping = (_wheel_drive(actuator, i, w_max) - friction) / w_max
            if damping < 0.0:
                raise ValueError(
                    f"--wheel-max-speed {w_max:g}: the {jn} motor gives only "
                    f"{_wheel_drive(actuator, i, w_max):.3f} N m there, less than its "
                    f"frictionloss {friction:g} N m, so no damping reaches that speed")
            old = float(model.dof_damping[dof])
            model.dof_damping[dof] = damping
        speeds.append(_wheel_free_spin(actuator, i, friction, float(model.dof_damping[dof])))
    if not speeds:
        return
    actuator.wheel_max_speed = float(np.mean(speeds))
    if w_max is not None:
        print(f"[INFO] --wheel-max-speed {w_max:g} rad/s ({w_max * 0.086:.3f} m/s at r 0.086 m): "
              f"wheel joint damping {old:.8f} -> {damping:.8f}")
    else:
        print(f"[INFO] wheel free-spin ceiling {actuator.wheel_max_speed:.2f} rad/s "
              f"(XML damping)")


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order.

    ``law[i]`` is "linear", "quadratic" or "none" (flat cap)."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.coef = np.full((n, 3), np.nan)
        self.law = ["none"] * n
        self.source = ["none"] * n
        # wheel free-spin ceiling [rad/s], set by apply_wheel_max_speed()
        self.wheel_max_speed = None
        # braking side of the quadratic law: "curve" (flipped) or "flat" (effort cap)
        self.brake_law = getattr(args, "brake_law", "curve")

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []
        d_coef = block.get("torque_speed_coeffs") or []

        def _at(lst, i):
            return lst[i] if i < len(lst) else None

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            # 1. measured leg curve
            if args.actuator_model == "measured":
                hit = next((v for k, v in _MEASURED.items() if k in jn), None)
                if hit is not None:
                    c0, c1, c2, plateau = hit
                    self._set_quad(i, (c0, c1, c2), plateau, "measured")
                    continue
            # 2. the checkpoint's own descriptor
            kind = _at(d_kind, i)
            sat, vnl, coef = _at(d_sat, i), _at(d_vnl, i), _at(d_coef, i)
            if kind == "dc_motor_quadratic" and coef is not None:
                self._set_quad(i, coef, self.effort[i], "deploy.yaml")
                continue
            # deploy.yaml writes the measured curve as plain dc_motor (same
            # fields as before); its (sat, v_nl) identifies it.
            meas = _measured_for(jn, sat, vnl) if kind == "dc_motor" else None
            if meas is not None:
                self._set_quad(i, meas[:3], meas[3], "deploy.yaml")
                continue
            if kind == "dc_motor" and sat is not None and vnl is not None:
                self._set_linear(i, sat, vnl, "deploy.yaml")
                continue
            # 3. fallback table (old linear law)
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self._set_linear(i, s, v, "fallback")
                    break

    def _set_linear(self, i, sat, v_nl, src):
        self.sat[i], self.v_nl[i] = float(sat), float(v_nl)
        self.law[i], self.source[i] = "linear", src

    def _set_quad(self, i, coef, plateau, src):
        c0, c1, c2 = (float(c) for c in coef)
        self.coef[i] = (c0, c1, c2)
        self.effort[i] = float(plateau)
        self.sat[i] = float(plateau)
        self.v_nl[i] = _quad_root(c0, c1, c2)
        self.law[i], self.source[i] = "quadratic", src

    @property
    def active(self) -> np.ndarray:
        """Joints with a torque-speed curve (not a flat cap)."""
        return np.array([law != "none" for law in self.law])

    @property
    def v_corner(self) -> np.ndarray:
        """Speed where the motoring curve leaves the effort cap (inf: flat cap)."""
        out = np.full(len(self.names), np.inf)
        for i, law in enumerate(self.law):
            if law == "linear":
                out[i] = self.v_nl[i] * (1.0 - self.effort[i] / self.sat[i]) \
                    if self.sat[i] > self.effort[i] else 0.0
            elif law == "quadratic":
                c0, c1, c2 = self.coef[i]
                out[i] = max(_quad_root(c0, c1, c2, self.effort[i]), 0.0)
        return out

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def scale_torque(self, k: float) -> None:
        """Scale every torque bound by k (curves included)."""
        self.effort = self.effort * k
        self.sat = self.sat * k
        self.coef = self.coef * k

    def _bounds(self, i, dq):
        """(tau_min, tau_max) of joint i over an array of speeds dq."""
        dq = np.asarray(dq, dtype=np.float64)
        eff = self.effort[i]
        law = self.law[i]
        if law == "linear":
            sat, v_nl = self.sat[i], self.v_nl[i]
            vc = v_nl * (1.0 + eff / sat)
            v_c = np.clip(dq, -vc, vc)
            return (np.maximum(sat * (-1.0 - v_c / v_nl), -eff),
                    np.minimum(sat * (1.0 - v_c / v_nl), eff))
        if law == "quadratic":
            c0, c1, c2 = self.coef[i]
            s = np.abs(dq)
            drive = np.clip(c0 - c1 * s - c2 * s * s, 0.0, eff)
            if self.brake_law == "flat":
                fwd = dq >= 0.0
                return np.where(fwd, -eff, -drive), np.where(fwd, drive, eff)
            return -drive, drive
        return np.full_like(dq, -eff), np.full_like(dq, eff)

    def envelope(self, i, dq):
        """Achievable (tau_min, tau_max) of joint i over an array of speeds."""
        return self._bounds(i, dq)

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        lo, hi = np.empty_like(dq), np.empty_like(dq)
        for i in range(len(self.names)):
            lo[i], hi[i] = self._bounds(i, dq[i])
        return lo, hi

    def clip(self, tau_desired, dq):
        """Apply the torque-speed limit. Returns (tau_applied, tau_min, tau_max)."""
        lo, hi = self.limits(dq)
        return np.clip(np.asarray(tau_desired, dtype=np.float64), lo, hi), lo, hi

    def describe(self) -> str:
        if not self.any_dc:
            return ("[INFO] Actuator model: ideal PD (flat effort cap), "
                    "no torque-speed droop.")
        srcs = sorted({s for s in self.source if s != "none"})
        brake = ("flat effort cap" if self.brake_law == "flat"
                 else "motoring curve flipped")
        lines = [f"[INFO] Actuator model: torque-speed curves "
                 f"({'+'.join(srcs)}); quadratic braking: {brake}; "
                 f"per-joint JOINT-side parameters:"]
        groups: dict[tuple, list[str]] = {}
        v_corner = self.v_corner
        for i, jn in enumerate(self.names):
            key = (self.law[i], round(float(self.effort[i]), 3),
                   round(float(self.sat[i]), 3), round(float(self.v_nl[i]), 4),
                   round(float(v_corner[i]), 3), self.source[i])
            groups.setdefault(key, []).append(jn)
        for (law, eff, sat, v_nl, vc, src), members in groups.items():
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if law == "none":
                lines.append(
                    f"         {label:<20s} tau_lim={eff:6.2f} N.m  (flat cap, no curve)")
            else:
                lines.append(
                    f"         {label:<20s} {law:<9s} tau_lim={eff:6.2f} N.m  "
                    f"v_corner={vc:6.2f}  zero-torque={v_nl:6.2f} rad/s  [{src}]")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table.")
        return "\n".join(lines)
