"""Leg actuator that trains on BOTH leg motor laws: the linear DC line of
``dhav1w_constants`` (what the official simulation uses) and the judge's measured
dyno curve (Discord, 21 Nov; ``docs/judge_discord.md``), chosen per env at reset.

Why: Robust3 ``model_1000`` is clean on the linear law it trained on and fails the
hardware-like ladder under the measured curve (6 / 24 falls, self-contact in
19-22 / 24 runs, calf 0.18-0.23 rad past its stop; collab folder, 23 Nov). The real
legs are 2-4x stronger above ~10 rad/s, so the same actions drive the legs further.

Measured law (joint side), same as ``scripts/_actuator.py`` (``--leg-curve measured``):

    motor-unit speed      wm = |qdot| * gear / speed_scale          (gear 1 hip/thigh, 2 knee)
    drive(wm)             max(0, min(38.71, 53.34 - 0.9759 wm - 0.04997 wm^2) + offset), 0 from wm >= 24.33
    motoring limit        gear * torque_scale * drive(wm)
    braking limit         gear * torque_scale * max(brake_frac * (38.71 + offset), drive(wm))

``torque_scale`` / ``speed_scale`` are read from the per-env ``saturation_effort`` /
``velocity_limit_motor`` against their nominal values, so the existing motor-strength
and motor-characterisation events scale this law exactly as they scale the linear one.

Braking side: NO DATA from the judge. ``scripts/_actuator.py`` keeps the plateau
(brake_frac 1.0). Training brackets it with brake_frac in [0.7, 1.0] (a guess,
agreed in design review); braking never drops below the (scattered) motoring limit at that
speed, so a joint at rest is symmetric for any offset.

Native clamp: mjlab writes ``effort_limit`` into the MuJoCo motor's force range, which
would cut the measured law's positive scatter and the motor-strength scaling at 40 / 80
N.m (design review Nov). The measured-capable legs get a native range of
``native_range_scale`` x effort_limit; the linear branch clamps itself at the stock cap
(``saturation_effort``, = effort_limit x the motor-strength scale), so it is unchanged.

Derating (judge 10 / 17 Nov: hardware lowers kp at a joint limit): on envs with
``derate_kp < 1``, kp is multiplied by it within ``derate_margin`` rad of either
joint limit, as ``scripts/eval_scenario_dhav1w.py --derate-*`` does on the CPU.

Deployment is unchanged: gains, limits and deploy.yaml stay the official values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco_warp as mjwarp
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg, dc_motor_clip
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

MEASURED_LEG_PLATEAU = 38.71
MEASURED_LEG_POLY = (53.34, -0.9759, -0.04997)   # c0 + c1 w + c2 w^2, motor-unit speed
MEASURED_LEG_NO_LOAD = 24.33                      # rad/s, zero of the polynomial


def measured_leg_curve(wm: torch.Tensor) -> torch.Tensor:
    """Measured motoring torque [N.m, motor units] at motor-unit speed ``wm`` >= 0."""
    c0, c1, c2 = MEASURED_LEG_POLY
    t = torch.clamp(c0 + c1 * wm + c2 * wm * wm, min=0.0, max=MEASURED_LEG_PLATEAU)
    return torch.where(wm >= MEASURED_LEG_NO_LOAD, torch.zeros_like(t), t)


def measured_leg_limits(vel, gear, torque_scale, speed_scale, offset, brake_frac, os_alpha=None):
    """(lo, hi) joint-side torque limits of the measured law. All tensors broadcast."""
    wm = vel.abs() * gear / speed_scale
    curve = measured_leg_curve(wm)
    drive = torch.where(wm >= MEASURED_LEG_NO_LOAD, torch.zeros_like(curve),
                        torch.clamp(curve + offset, min=0.0))
    brake = torch.maximum(brake_frac * torch.clamp(MEASURED_LEG_PLATEAU + offset, min=0.0), drive)
    drive = gear * torque_scale * drive
    brake = gear * torque_scale * brake
    pos = vel >= 0.0
    hi = torch.where(pos, drive, brake)
    lo = torch.where(pos, -brake, -drive)
    if os_alpha is not None:                    # m37: braking floor above no-load speed (0 = unchanged)
        cap = gear * torque_scale * MEASURED_LEG_PLATEAU
        w0 = MEASURED_LEG_NO_LOAD * speed_scale / gear
        sl = gear * gear * torque_scale * MEASURED_LEG_PLATEAU / (MEASURED_LEG_NO_LOAD - 9.94) / speed_scale
        flo = os_alpha * torch.minimum(cap, sl * torch.clamp(vel.abs() - w0, min=0.0))
        over = (os_alpha > 0.0) & (vel.abs() > w0)
        hi = torch.where(over & pos, -flo, torch.where(over, cap, hi))
        lo = torch.where(over & pos, -cap, torch.where(over, flo, lo))
    return lo, hi


@dataclass(kw_only=True)
class MeasuredLegActuatorCfg(DcMotorActuatorCfg):
    """``DcMotorActuatorCfg`` whose clip is chosen per env: linear (default) or measured."""

    gear: float = 1.0
    """Reduction after the motor: 1 for hip / thigh, 2 for the knee."""

    native_range_scale: float = 1.25
    """MuJoCo motor force range = this x effort_limit (room for scatter and strength scaling)."""

    def build(self, entity: Entity, target_ids: list[int], target_names: list[str]) -> MeasuredLegActuator:
        return MeasuredLegActuator(self, entity, target_ids, target_names)


class MeasuredLegActuator(DcMotorActuator[MeasuredLegActuatorCfg]):
    """DC motor actuator with a per-env switch to the measured leg law and derating."""

    param_names = (
        *DcMotorActuator.param_names,
        "law_measured",       # 1.0 = measured curve, 0.0 = linear DC line
        "sat_nominal",        # nominal saturation effort (torque_scale = saturation_effort / this)
        "vel_nominal",        # nominal no-load speed (speed_scale = velocity_limit_motor / this)
        "gear",
        "drive_offset",       # motor-side N.m added to the motoring curve (unit scatter)
        "brake_frac",         # braking limit / plateau (no data; bracketed)
        "derate_kp",          # kp multiplier near a joint limit (1.0 = off)
        "derate_margin",      # rad
        "pos_lo",
        "pos_hi",
        "os_alpha",           # m37: overspeed braking floor (0 = off)
    )

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        lo_j, hi_j, m = params["pos_lo"], params["pos_hi"], params["derate_margin"]
        near = (cmd.pos < lo_j + m) | (cmd.pos > hi_j - m)
        kp = params["stiffness"] * torch.where(near, params["derate_kp"], torch.ones_like(m))
        torque = (kp * (cmd.position_target - cmd.pos)
                  + params["damping"] * (cmd.velocity_target - cmd.vel) + cmd.effort_target)
        # Stock DC law. Its continuous cap is the (scaled) saturation effort, which equals the
        # stock force_limit for these motors (effort_limit == saturation_effort).
        cap = torch.minimum(params["force_limit"], params["saturation_effort"])
        linear = dc_motor_clip(torque, params["saturation_effort"], params["velocity_limit_motor"],
                               cap, cmd.vel)
        lo, hi = measured_leg_limits(
            cmd.vel, params["gear"],
            params["saturation_effort"] / params["sat_nominal"],
            params["velocity_limit_motor"] / params["vel_nominal"],
            params["drive_offset"], params["brake_frac"], params["os_alpha"])
        measured = torch.clamp(torque, min=lo, max=hi)
        return torch.where(params["law_measured"] > 0.5, measured, linear)

    def __init__(self, cfg: MeasuredLegActuatorCfg, entity: Entity, target_ids: list[int],
                 target_names: list[str]) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        for name in MeasuredLegActuator.param_names[len(DcMotorActuator.param_names):]:
            setattr(self, name, None)

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        super().edit_spec(spec, target_names)
        r = float(self.cfg.effort_limit) * float(self.cfg.native_range_scale)
        for act in self._mjs_actuators[-len(target_names):]:
            act.forcerange[:] = (-r, r)
            act.ctrlrange[:] = (-r, r)

    def initialize(self, mj_model: mujoco.MjModel, model: mjwarp.Model, data: mjwarp.Data,
                   device: str) -> None:
        super().initialize(mj_model, model, data, device)
        n_env, n_j = data.nworld, len(self._target_names)

        def full(v: float) -> torch.Tensor:
            return torch.full((n_env, n_j), float(v), dtype=torch.float, device=device)

        self.law_measured = full(0.0)
        self.sat_nominal = full(self.cfg.saturation_effort)
        self.vel_nominal = full(self.cfg.velocity_limit)
        self.gear = full(self.cfg.gear)
        self.drive_offset = full(0.0)
        self.brake_frac = full(1.0)
        self.derate_kp = full(1.0)
        self.derate_margin = full(0.0)
        self.os_alpha = full(0.0)
        lo, hi = [], []
        names = [mj_model.joint(i).name for i in range(mj_model.njnt)]
        for t in self._target_names:
            hits = [i for i, n in enumerate(names) if n == t or n.endswith("/" + t)]
            assert len(hits) == 1, (t, hits)
            j = hits[0]
            if mj_model.jnt_limited[j]:
                lo.append(float(mj_model.jnt_range[j, 0]))
                hi.append(float(mj_model.jnt_range[j, 1]))
            else:
                lo.append(-1e6)
                hi.append(1e6)
        self.pos_lo = torch.tensor(lo, dtype=torch.float, device=device).repeat(n_env, 1)
        self.pos_hi = torch.tensor(hi, dtype=torch.float, device=device).repeat(n_env, 1)


def measured_leg_law(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    measured_frac: float = 0.5,
    exact_frac: float = 0.25,
    offset_nm: float = 3.0,
    brake_range: tuple[float, float] = (0.7, 1.0),
    derate_frac: float = 0.25,
    derate_kp: float = 0.3,
    derate_margin: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset event: per env, pick the leg motor law and its perturbations.

    - law: measured with probability ``measured_frac`` (same law for every leg joint of an env);
    - ``exact_frac`` of the envs run the exact NOMINAL motor of their law: offset 0, brake_frac 1.0,
      nominal stall torque / cap / no-load speed (undoing the motor-strength and lane-motor events,
      which therefore must run before this one) and no derating; the others draw a per-joint motor-side offset U(-offset_nm, offset_nm) and a per-env
      brake_frac U(brake_range) (both only act on the measured law);
    - derating on ``derate_frac`` of the envs (either law): kp x ``derate_kp`` within
      ``derate_margin`` rad of a joint limit.
    Draws are fixed until the env's next reset. Use with ``mode="reset"``.
    """
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    n = env_ids.numel()
    if n == 0:
        return
    dev = env.device
    law = (torch.rand(n, device=dev) < measured_frac).float()
    exact = torch.rand(n, device=dev) < exact_frac
    brake = brake_range[0] + torch.rand(n, device=dev) * (brake_range[1] - brake_range[0])
    brake = torch.where(exact, torch.ones_like(brake), brake)
    derate = (torch.rand(n, device=dev) < derate_frac) & ~exact
    for a in asset.actuators:
        if not isinstance(a, MeasuredLegActuator):
            continue
        nj = a.law_measured.shape[1]
        off = (torch.rand(n, nj, device=dev) * 2.0 - 1.0) * offset_nm
        off = torch.where(exact[:, None], torch.zeros_like(off), off)
        a.law_measured[env_ids] = law[:, None].expand(n, nj)
        a.drive_offset[env_ids] = off
        a.brake_frac[env_ids] = brake[:, None].expand(n, nj)
        a.derate_kp[env_ids] = torch.where(derate, derate_kp, 1.0)[:, None].expand(n, nj)
        a.derate_margin[env_ids] = torch.where(derate, derate_margin, 0.0)[:, None].expand(n, nj)
        ex = env_ids[exact]
        if ex.numel():
            a.saturation_effort[ex] = a.sat_nominal[ex]
            a.velocity_limit_motor[ex] = a.vel_nominal[ex]
            a.set_effort_limit(ex, effort_limit=a.default_force_limit[ex])
    counts = getattr(env, "_xt_leg_law_counts", None)
    if counts is None:
        counts = env._xt_leg_law_counts = torch.zeros(2, 2, dtype=torch.long, device=dev)
    for li in (0, 1):
        for ei in (0, 1):
            counts[li, ei] += int(((law == li) & (exact == bool(ei))).sum())
