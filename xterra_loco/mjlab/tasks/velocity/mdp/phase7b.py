"""Phase7b: gait clock, bound-gait prior, heading training, yaw-integral tracking.

Why: the Phase7 policy (model_3000) locked its legs (action change rate 0.01
against P5's 0.27) and rolled at ~3.1 m/s, and it drifted 45 m / 63 deg over a
100 m dash. Wheels alone top out at ~3.9 m/s, so anything faster has to come
from the legs, and no run so far found a leg-push gait on its own.

1. Gait clock (CPG phase; SYNLOCO-VE, the IROS-2025 wheel-legged CPG
   coordinator, ATFMNet's FTG): one phase per env,
       phi += 2 pi f dt,   f = clip(f0 + k * vx_observed, f_min, f_max)
   advanced in the command term's ``_update_metrics`` (before any resample, i.e.
   with the command the policy just observed), reset to 0 at episode start.
   The policy sees ``[sin phi, cos phi]`` through the ``gait_phase`` obs group.
   The deployed TorchScript carries the same clock internally (see
   ``rl/phase7b_model.py``), so deploy.yaml and the 60 x 24 input are unchanged.

2. ``bound_gait_clock`` reward: a BOUND contact schedule (front pair together,
   rear pair half a cycle later; duty ``swing`` in the air) matched against
   the wheels' contact forces, gated by the target speed (0 below ``v_on``,
   full at ``v_full``). Bound only: it is left-right symmetric, so the mirror
   augmentation stays exact (a trot's diagonal pairs swap under mirroring).
   Below ``v_on`` nothing asks the legs to move: the robot may roll.

3. Heading training: heading-controlled envs get a per-env gain k in
   ``heading_gain_range`` (mjlab's fixed 0.5 was a lazy path follower), and the
   heading target jumps by +-``heading_jump`` rad every few seconds (a path
   follower correcting an offset). ``yaw_integral_tracking`` rewards keeping
   the leaky integral of (wz_target - wz) small: a 0.03 rad/s bias, invisible to
   the rate-tracking kernel, costs ~30 % of this term.

4. Full-stick lane only off the flat column (``fullstick_exclude``), so flat
   ground is never "full stick means go slower".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.utils.lab_api.math import wrap_to_pi

from .phase7_commands import Phase7VelocityCommand, Phase7VelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# Gait-clock constants, shared with the exported model (rl/phase7b_model.py).
GAIT_F0, GAIT_K, GAIT_F_MIN, GAIT_F_MAX = 1.5, 0.35, 1.5, 3.5   # Hz, Hz per m/s
BOUND_OFFSETS = (0.0, 0.0, 0.5, 0.5)                             # FL, FR, RL, RR (cycles)


def gait_frequency(vx: torch.Tensor) -> torch.Tensor:
    return (GAIT_F0 + GAIT_K * vx.abs()).clamp(GAIT_F_MIN, GAIT_F_MAX)


class Phase7bVelocityCommand(Phase7VelocityCommand):
    cfg: "Phase7bVelocityCommandCfg"

    def __init__(self, cfg: "Phase7bVelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.gait_phase = torch.zeros(n, device=dev)
        self.heading_gain = torch.full((n,), float(cfg.heading_control_stiffness), device=dev)
        self.heading_jump_t = torch.zeros(n, device=dev)
        self._exclude_cols: torch.Tensor | None = None

    # ---------------------------------------------------------- gait clock
    def gait_freq(self, vx: torch.Tensor) -> torch.Tensor:
        """Clock frequency [Hz] for an observed forward command (Phase8 overrides)."""
        return gait_frequency(vx)

    def _update_metrics(self) -> None:
        # Advance with the command the policy observed this step (before resample),
        # exactly as the exported model does on its next call.
        dt = float(self._env.step_dt)
        f = self.gait_freq(self.command[:, 0])
        self.gait_phase = torch.remainder(self.gait_phase + 2.0 * math.pi * f * dt, 2.0 * math.pi)
        super()._update_metrics()

    # -------------------------------------------------------------- resample
    def _excluded(self, env_ids: torch.Tensor) -> torch.Tensor:
        names = tuple(self.cfg.fullstick_exclude)
        terrain = getattr(self._env.scene, "terrain", None)
        gen = getattr(getattr(self._env.cfg.scene, "terrain", None), "terrain_generator", None)
        if not names or terrain is None or gen is None or getattr(terrain, "terrain_types", None) is None:
            return torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        if self._exclude_cols is None:
            cols = [i for i, k in enumerate(gen.sub_terrains.keys()) if k in names]
            self._exclude_cols = torch.tensor(cols, dtype=torch.long, device=self.device)
        if self._exclude_cols.numel() == 0:
            return torch.zeros(env_ids.numel(), dtype=torch.bool, device=self.device)
        return torch.isin(terrain.terrain_types[env_ids].long(), self._exclude_cols)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        fresh = self.command_counter[env_ids] == 0
        super()._resample_command(env_ids)
        self.gait_phase[env_ids[fresh]] = 0.0
        # full-stick lane off the excluded columns: observed command back to the target
        if env_ids.numel():
            ex = self._excluded(env_ids) & self.is_fullstick_env[env_ids]
            self.is_fullstick_env[env_ids[ex]] = False
            lo, hi = self.cfg.heading_gain_range
            self.heading_gain[env_ids] = lo + torch.rand(env_ids.numel(), device=self.device) * (hi - lo)
            self.heading_jump_t[env_ids] = self._jump_wait(env_ids.numel())

    def _jump_wait(self, m: int) -> torch.Tensor:
        lo, hi = self.cfg.heading_jump_every_s
        return lo + torch.rand(m, device=self.device) * (hi - lo)

    # --------------------------------------------------------------- update
    def _update_command(self) -> None:
        if self.cfg.heading_command and float(self.cfg.heading_jump) > 0.0:
            self.heading_jump_t -= float(self._env.step_dt)
            jump = (self.heading_jump_t <= 0.0) & self.is_heading_env
            if bool(jump.any()):
                ids = jump.nonzero(as_tuple=False).flatten()
                a = float(self.cfg.heading_jump)
                self.heading_target[ids] = wrap_to_pi(
                    self.heading_target[ids] + (torch.rand(ids.numel(), device=self.device) * 2 - 1) * a)
                self.heading_jump_t[ids] = self._jump_wait(ids.numel())
        super()._update_command()
        if self.cfg.heading_command:
            ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            if ids.numel():
                self.vel_command_b[ids, 2] = torch.clip(
                    self.heading_gain[ids] * self.heading_error[ids],
                    min=self.cfg.ranges.ang_vel_z[0], max=self.cfg.ranges.ang_vel_z[1])


@dataclass(kw_only=True)
class Phase7bVelocityCommandCfg(Phase7VelocityCommandCfg):
    fullstick_exclude: tuple[str, ...] = ("flat",)
    heading_gain_range: tuple[float, float] = (0.8, 2.5)
    heading_jump: float = 0.6
    """Max heading-target jump [rad] (uniform +-); 0 disables."""
    heading_jump_every_s: tuple[float, float] = (2.0, 5.0)

    def build(self, env: "ManagerBasedRlEnv") -> Phase7bVelocityCommand:
        return Phase7bVelocityCommand(self, env)


def upgrade_to_phase7b_command(env_cfg, **overrides) -> Phase7bVelocityCommandCfg:
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase7bVelocityCommandCfg)}
    new = Phase7bVelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new


# ------------------------------------------------------------------ observation
def gait_phase_obs(env: "ManagerBasedRlEnv", command_name: str = "twist") -> torch.Tensor:
    ph = env.command_manager.get_term(command_name).gait_phase
    return torch.stack((torch.sin(ph), torch.cos(ph)), dim=-1)


# ---------------------------------------------------------------------- rewards
def _smooth_window(x: torch.Tensor, width: float, k: float = 40.0) -> torch.Tensor:
    """~1 for x in [0, width) on the unit circle, ~0 elsewhere (smooth edges)."""
    x = torch.remainder(x, 1.0)
    return torch.sigmoid(k * x) * torch.sigmoid(k * (width - x)) + torch.sigmoid(k * (x - 1.0))


def bound_gait_clock(
    env: "ManagerBasedRlEnv",
    target_command: str,
    clock_command: str = "twist",
    sensor_name: str = "wheels_ground_contact",
    swing: float = 0.35,
    force_scale: float = 30.0,
    v_on: float = 3.2,
    v_full: float = 4.2,
) -> torch.Tensor:
    """Mean over the 4 wheels of [swing -> unloaded, stance -> loaded], gated by target speed."""
    term = env.command_manager.get_term(clock_command)
    cyc = (term.gait_phase / (2.0 * math.pi)).unsqueeze(-1)
    offs = torch.tensor(BOUND_OFFSETS, device=env.device)
    in_swing = _smooth_window(cyc + offs, swing)                     # [N, 4]
    f = env.scene[sensor_name].data.force
    fz = f.reshape(f.shape[0], -1, 3)[:, :4, 2].abs()
    loaded = 1.0 - torch.exp(-fz / force_scale)
    match = in_swing * (1.0 - loaded) + (1.0 - in_swing) * loaded
    v = env.command_manager.get_command(target_command)[:, 0]
    gate = ((v - v_on) / max(v_full - v_on, 1e-6)).clamp(0.0, 1.0)
    return match.mean(dim=-1) * gate


def yaw_integral_tracking(
    env: "ManagerBasedRlEnv",
    command_name: str,
    tau_s: float = 2.0,
    std: float = 0.1,
    v_min: float = 0.5,
) -> torch.Tensor:
    """exp(-(e/std)^2), e = leaky integral of (wz_cmd - wz) [rad], while moving."""
    robot = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)
    err = cmd[:, 2] - robot.data.root_link_ang_vel_b[:, 2]
    e = getattr(env, "_xt_yaw_int", None)
    if e is None or e.shape[0] != env.num_envs:
        e = torch.zeros(env.num_envs, device=env.device)
    dt = float(env.step_dt)
    e = e * math.exp(-dt / tau_s) + err * dt
    e = torch.where(env.episode_length_buf <= 1, torch.zeros_like(e), e)
    env._xt_yaw_int = e.detach()
    moving = torch.linalg.norm(cmd[:, :2], dim=-1) > v_min
    return torch.exp(-(e / std).square()) * moving.float()
