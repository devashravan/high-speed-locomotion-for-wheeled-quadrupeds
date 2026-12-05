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

import os as _os
_XT_BRAKE_ENV = _os.environ.get("XT_LEG_BRAKE", "")
if not _XT_BRAKE_ENV:
    try:
        with open(_os.path.expanduser("~/train_root/LEG_BRAKE_DEFAULT")) as _f:
            _XT_BRAKE_ENV = _f.read().strip()
    except OSError:
        pass
_XT_BRAKE_MIRROR = _XT_BRAKE_ENV == "mirror"
if _XT_BRAKE_MIRROR:
    print("[INFO] XT_LEG_BRAKE=mirror: leg braking limited by the motoring curve", flush=True)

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


# Measured leg-actuator curve (judge, Discord 21 Nov; repo docs/judge_discord.md,
# figure docs/figures/leg_actuator_torque_speed_p50.png): P50 fit of a dyno
# sweep of all 12 leg units, MOTORING side, joint side, hip / thigh:
#     tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s
# (plateau 38.7 N.m to the 9.9 rad/s corner, zero at 24.3 rad/s = no-load).
# Knee (2:1 after the motor): torque x2, speed /2. No braking-side data yet.
MEASURED_LEG_PLATEAU = 38.71
MEASURED_LEG_POLY = (53.34, -0.9759, -0.04997)   # c0 + c1 w + c2 w^2
MEASURED_LEG_NO_LOAD = 24.33                      # rad/s, zero of the polynomial
_MEASURED_LEG_GEAR = {"_hip_joint": 1.0, "_thigh_joint": 1.0, "_calf_joint": 2.0}


def measured_leg_drive_limit(w, gear=1.0):
    """Measured motoring torque limit [N.m, joint side] at joint speed |w|
    (array), for a joint with ``gear`` reduction after the motor (knee 2)."""
    wm = np.abs(np.asarray(w, dtype=np.float64)) * gear      # motor-unit speed
    c0, c1, c2 = MEASURED_LEG_POLY
    t = np.minimum(MEASURED_LEG_PLATEAU, c0 + c1 * wm + c2 * wm * wm)
    t = np.where(wm >= MEASURED_LEG_NO_LOAD, 0.0, np.maximum(t, 0.0))
    return gear * t


def add_actuator_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--actuator-model", choices=("auto", "dcmotor", "ideal"), default="auto",
        help="Torque limit law. 'auto' (default) uses the DC motor torque-speed "
             "curve whenever the checkpoint or the fallback table defines one, "
             "else the flat effort cap. 'ideal' forces the flat cap, which is "
             "what runs before 2026-07-23 used -- pass it to reproduce them.")
    parser.add_argument(
        "--leg-curve", choices=("linear", "measured"), default="linear",
        help="Leg (hip / thigh / calf) torque-speed law. 'linear' (default): the DC "
             "motor line above (dhav1w_constants, what mjlab trains with). 'measured': "
             "the judge's dyno P50 curve (21 Nov) on the motoring side; braking keeps "
             "the plateau torque (no braking data yet). --torque-scale scales it too.")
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

        block = (deploy_cfg or {}).get("actuator") or {}
        d_kind = block.get("kind") or []
        d_sat = block.get("saturation_effort") or []
        d_vnl = block.get("velocity_limit") or []

        for i, jn in enumerate(self.names):
            if args.actuator_model == "ideal":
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

        # Measured leg curve: replaces the line on hip / thigh / calf.
        self.measured = np.zeros(n, dtype=bool)
        self.gear = np.ones(n)
        if getattr(args, "leg_curve", "linear") == "measured":
            for i, jn in enumerate(self.names):
                for key, g in _MEASURED_LEG_GEAR.items():
                    if key in jn:
                        self.measured[i], self.gear[i] = True, g
                        # For reporting and the speed metrics (v / no-load speed).
                        self.sat[i] = MEASURED_LEG_PLATEAU * g
                        self.v_nl[i] = MEASURED_LEG_NO_LOAD / g
                        self.source[i] = "measured"
                        break
        # --torque-scale multiplies effort (and sat) after construction; the
        # measured curve follows the same ratio.
        self._effort0 = self.effort.copy()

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
            _vs = float(_os.environ.get("XT_VSAG", "") or 1.0)   # 4 Dec: battery sag, no-load speed x s
            v_c = np.clip(dq[a], -self.v_corner[a] * _vs, self.v_corner[a] * _vs)
            top = self.sat[a] * (1.0 - v_c / (self.v_nl[a] * _vs))
            bot = self.sat[a] * (-1.0 - v_c / (self.v_nl[a] * _vs))
            hi[a] = np.minimum(top, self.effort[a])
            lo[a] = np.maximum(bot, -self.effort[a])
        if self.measured.any():
            m = self.measured
            with np.errstate(invalid="ignore", divide="ignore"):
                scale = np.where(self._effort0[m] > 0, self.effort[m] / self._effort0[m], 1.0)
            _vs2 = float(_os.environ.get("XT_VSAG", "") or 1.0)
            drive = measured_leg_drive_limit(dq[m] / _vs2, self.gear[m]) * scale
            brake = MEASURED_LEG_PLATEAU * self.gear[m] * scale
            if _XT_BRAKE_MIRROR:
                brake = drive
            pos = dq[m] >= 0.0
            # Motoring (torque along the motion) follows the curve; braking keeps the plateau.
            hi[m] = np.where(pos, drive, brake)
            lo[m] = np.where(pos, -brake, -drive)
            _os_spec = _os.environ.get("XT_OVERSPEED", "")
            if _os_spec:
                _al = float(_os_spec.split(";")[0])
                _nm = [v for v in (_os_spec.split(";")[1].split(",") if ";" in _os_spec else []) if v]
                idx = np.flatnonzero(m)
                for k, i in enumerate(idx):
                    if _nm and not any(n in self.names[i] for n in _nm):
                        continue
                    g = self.gear[i]; w = float(dq[i]); w0 = MEASURED_LEG_NO_LOAD * _vs2 / g   # sag-matched (design review 264)
                    if abs(w) <= w0:
                        continue
                    cap = MEASURED_LEG_PLATEAU * g * float(scale[k])
                    sl = g * g * MEASURED_LEG_PLATEAU * float(scale[k]) / ((MEASURED_LEG_NO_LOAD - 9.94) * _vs2)
                    B = _al * min(cap, sl * (abs(w) - w0))
                    if w > 0:
                        lo[i], hi[i] = -cap, -B
                    else:
                        lo[i], hi[i] = B, cap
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
                    f"         {label:<20s} measured curve: plateau={sat:5.1f} N.m  "
                    f"no-load={v_nl:6.2f} rad/s  corner={9.94 / (2.0 if 'calf' in label else 1.0):5.2f} rad/s  [measured]")
            elif np.isfinite(sat):
                v_corner = v_nl * (1.0 + eff / sat)
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  sat={sat:5.1f}  "
                    f"v_nl={v_nl:6.2f} rad/s  v_corner={v_corner:6.2f}  [{src}]")
            else:
                lines.append(
                    f"         {label:<20s} tau_lim={eff:5.1f} N.m  (flat cap, no curve)")
        if "measured" in srcs:
            lines.append("         measured legs: judge's dyno P50 curve (21 Nov), motoring side "
                         "38.7 N.m to 9.9 rad/s, zero at 24.3 (knee x2 torque, /2 speed); "
                         "braking at the plateau (no data). sat / v_nl above = plateau / no-load.")
        if "fallback" in srcs:
            lines.append("         NOTE: this checkpoint's deploy.yaml predates the "
                         "'actuator' block; parameters came from the built-in table. "
                         "Re-export to embed them.")
        return "\n".join(lines)
