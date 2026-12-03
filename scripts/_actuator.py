"""Actuator torque-speed model for the sim2sim recorders.

Reproduces mjlab's ``DcMotorActuator`` law bit-for-bit, from
``mjlab/actuator/dc_actuator.py::dc_motor_clip``::

    v_corner = v_nl * (1 + effort_limit / sat)
    v_c      = clamp(dq, -v_corner, +v_corner)
    tau_max  = min( sat * ( 1 - v_c / v_nl),  effort_limit)
    tau_min  = max( sat * (-1 - v_c / v_nl), -effort_limit)
    tau      = clamp(tau_desired, tau_min, tau_max)

The law is asymmetric, so a symmetric magnitude cap cannot express it: at the
no-load speed the motor can still BRAKE at full torque but can no longer DRIVE
at all. The achievable region in (dq, tau) is a parallelogram clipped by
+-effort_limit, not a rectangle.

Everything here is JOINT-side -- the space mjlab clips in. A geared joint such
as the DHAV-1 knee (2:1 after the actuator) reports 2x the motor torque and
half the motor speed.
"""

from __future__ import annotations

import argparse

import numpy as np

# Fallback table, mirroring xterra_loco/mjlab/assets/*/‌*_constants.py, used only
# when the checkpoint's deploy.yaml predates the "actuator" block. Keyed by a
# substring of the joint name. Values are JOINT-side (sat, v_nl).
_FALLBACK_DC = {
    # 40 N.m gear-10 leg actuator (dhav1w_constants.py)
    "_hip_joint": (40.0, 19.0315),
    "_thigh_joint": (40.0, 19.0315),
    "_calf_joint": (80.0, 9.5157),  # 2:1 reduction after the motor
    # PLACEHOLDER until the DHAV-1W actuator report lands: 14 N.m stall is
    # measured, the 45 rad/s no-load speed is pinned to the wheel command clip.
    "_wheel_joint": (14.0, 45.0),
}

# xTerra's measured leg-motor curve (dyno, 21 Nov 2026; dhav1w_constants.MEASURED_LEG_*),
# motor side: tau(w) = min(PLATEAU, C0 - C1 w - C2 w^2), clipped at 0. Joint side for a
# reduction r after the motor (knee r = 2): tau_j(w_j) = r * tau(r * w_j). The judge
# evaluates with it and checks joint speed against its zero-torque speed (24.3 / 12.15).
_MEASURED_CURVE = (38.71, 53.34, 0.9759, 0.04997)
_MEASURED_ZERO_SPEED = 24.3
_MEASURED_RATIO = {"_hip_joint": 1.0, "_thigh_joint": 1.0, "_calf_joint": 2.0}


def measured_motor_limit(speed, ratio):
    """Joint-side motoring torque of the measured curve at joint speed |speed|."""
    plateau, c0, c1, c2 = _MEASURED_CURVE
    w = ratio * np.abs(speed)
    return ratio * np.clip(np.minimum(plateau, c0 - c1 * w - c2 * w * w), 0.0, None)


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("auto", "dcmotor", "ideal", "measured"), default="auto",
        help="Torque limit law. 'auto' (default) uses the DC motor torque-speed "
             "curve whenever the checkpoint or the fallback table defines one, "
             "else the flat effort cap. 'ideal' forces the flat cap, which is "
             "what runs before 2026-07-23 used -- pass it to reproduce them. "
             "'measured' puts the hip / thigh / knee on xTerra's measured curve "
             "(motoring; braking keeps the full effort limit, no data yet) and "
             "their no-load speed at its zero (24.3 / 12.15 rad/s); wheels as 'auto'.")
    parser.add_argument(
        "--brake-flip", action="store_true",
        help="With --actuator-model measured: the measured leg curve also limits BRAKING torque "
             "(review meet: 'flip the curve'), as eval_critic_dhav1w.py --brake-flip.")
    parser.add_argument(
        "--actuator-report", action="store_true",
        help="Print the resolved per-joint torque-speed parameters and exit "
             "codes for how each was sourced.")


class ActuatorModel:
    """Per-joint torque clipping, vectorised over the policy joint order."""

    def __init__(self, joint_names, effort_limit, deploy_cfg, args) -> None:
        n = len(joint_names)
        self.names = list(joint_names)
        self.effort = np.asarray(effort_limit, dtype=np.float64).copy()
        self.sat = np.full(n, np.nan)
        self.v_nl = np.full(n, np.nan)
        self.source = ["none"] * n
        self.curve_ratio = np.full(n, np.nan)  # measured-curve leg joints
        self.brake_flip = bool(getattr(args, "brake_flip", False))

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
                continue
            if args.actuator_model == "measured":
                r = next((v for k, v in _MEASURED_RATIO.items() if k in jn), None)
                if r is not None:
                    self.curve_ratio[i] = r
                    self.sat[i] = r * _MEASURED_CURVE[0]
                    self.v_nl[i] = _MEASURED_ZERO_SPEED / r
                    self.source[i] = "measured"
                    continue
            # 1. the checkpoint's own descriptor
            if (i < len(d_kind) and d_kind[i] == "dc_motor"
                    and i < len(d_sat) and d_sat[i] is not None
                    and i < len(d_vnl) and d_vnl[i] is not None):
                self.sat[i], self.v_nl[i] = float(d_sat[i]), float(d_vnl[i])
                self.source[i] = "deploy.yaml"
                continue
            # 2. fallback table
            for key, (s, v) in _FALLBACK_DC.items():
                if key in jn:
                    self.sat[i], self.v_nl[i] = s, v
                    self.source[i] = "fallback"
                    break

        self.active = np.isfinite(self.sat) & np.isfinite(self.v_nl)
        # Corner speed where the sloped curve meets the continuous cap.
        with np.errstate(invalid="ignore", divide="ignore"):
            self.v_corner = np.where(
                self.active, self.v_nl * (1.0 + self.effort / self.sat), np.inf)

    @property
    def any_dc(self) -> bool:
        return bool(self.active.any())

    def limits(self, dq):
        """(tau_min, tau_max) for the current joint velocities."""
        dq = np.asarray(dq, dtype=np.float64)
        hi = self.effort.copy()
        lo = -self.effort.copy()
        if self.any_dc:
            a = self.active
            v_c = np.clip(dq[a], -self.v_corner[a], self.v_corner[a])
            top = self.sat[a] * (1.0 - v_c / self.v_nl[a])
            bot = self.sat[a] * (-1.0 - v_c / self.v_nl[a])
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
        m = np.isfinite(self.curve_ratio)
        if m.any():
            motor = np.minimum(measured_motor_limit(dq[m], self.curve_ratio[m]), self.effort[m])
            if self.brake_flip:
                # flipped curve: braking is limited by the same measured curve as motoring
                hi[m], lo[m] = motor, -motor
            else:
                # positive torque motors when dq >= 0; braking keeps the full effort limit
                hi[m] = np.where(dq[m] >= 0.0, motor, self.effort[m])
                lo[m] = -np.where(dq[m] <= 0.0, motor, self.effort[m])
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
        lines = [f"[INFO] Actuator model: DC motor torque-speed curve "
                 f"({'+'.join(srcs)}); per-joint JOINT-side parameters:"]
        # Collapse identical rows, naming every joint they cover.
        groups: dict[tuple, list[str]] = {}
        for i, jn in enumerate(self.names):
            key = (round(float(self.effort[i]), 3), round(float(self.sat[i]), 3),
                   round(float(self.v_nl[i]), 4), self.source[i])
            groups.setdefault(key, []).append(jn)
        for (eff, sat, v_nl, src), members in groups.items():
            # Strip the leg prefix: FL/FR/RL/RR_hip_joint -> hip
            kinds = sorted({m.split("_", 1)[1].replace("_joint", "") for m in members})
            label = "/".join(kinds) + f" x{len(members)}"
            if src == "measured":
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  measured curve, plateau={sat:5.1f}  "
                    f"zero-torque speed={v_nl:6.2f} rad/s  "
                    f"{'braking on the flipped curve' if self.brake_flip else 'braking at the full limit'}  [measured]")
            elif np.isfinite(sat):
                v_corner = v_nl * (1.0 + eff / sat)
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)
