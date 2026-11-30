"""Phase7 twist command: the policy sees "full stick", rewards track the safe speed.

The evaluator drives the robot with the top of ``deploy.yaml``'s ``lin_vel_x``
on EVERY scene. Phase6's per-cell grid did the opposite in training: a robot on
10 cm blocks was only ever commanded that cell's (lower) cap, so "5 m/s
command on blocks" was out of distribution exactly where the robot fell.

:class:`Phase7VelocityCommand` keeps Phase6's sampler, lanes, grid and exam
untouched (they all read ``vel_command_b``) and adds an OBSERVED command:

* ``vel_command_b``   -- the TARGET: what the robot should actually do. The speed
                         exam, the terrain curriculum and (through
                         ``twist_target``) every reward read this.
* ``command``         -- what ``generated_commands`` puts in the actor
                         observation. Equal to the target, except in the
                         full-stick lane, where forward is raised to
                         ``U[cap_env, fleet_cap + margin]`` while the target is
                         pinned to the env's own cell cap.

So "stick above what this ground allows" means "go as fast as this ground
allows", and the robot has to infer the ground from proprioception, since it
is blind. On easy flat cells cap_env ~ fleet cap and the two agree.

Sweep lane: a share of forward segments gets a sinusoidal yaw-rate command,
``wz = A sin(2 pi f t + phi)``, the "sweep" scene the policy fell on. Its
observed and target commands both carry the sweep.

:class:`TargetCommand` is a read-only view (``twist_target``) of the twist
term's target, for rewards and events.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from .phase6_commands import Phase6VelocityCommand, Phase6VelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class Phase7VelocityCommand(Phase6VelocityCommand):
    cfg: "Phase7VelocityCommandCfg"

    def __init__(self, cfg: "Phase7VelocityCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.obs_x = torch.zeros(n, device=dev)
        self.is_fullstick_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.is_sweep_env = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sweep_amp = torch.zeros(n, device=dev)
        self.sweep_freq = torch.zeros(n, device=dev)
        self.sweep_phase = torch.zeros(n, device=dev)
        self.sweep_t = torch.zeros(n, device=dev)
        self.metrics["fullstick_frac"] = torch.zeros(n, device=dev)
        self.metrics["obs_minus_target_x"] = torch.zeros(n, device=dev)

    # ------------------------------------------------------------- outputs
    @property
    def command(self) -> torch.Tensor:
        """Observed command (actor obs). Rewards use :attr:`target_command`."""
        c = self.vel_command_b.clone()
        c[:, 0] = torch.where(self.is_fullstick_env, self.obs_x, c[:, 0])
        return c

    @property
    def target_command(self) -> torch.Tensor:
        return self.vel_command_b

    def fleet_cap_x(self) -> float:
        return float(self.cfg.ranges.lin_vel_x[1])

    # ------------------------------------------------------------ resample
    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        self._fullstick_lane(env_ids)
        self._sweep_lane(env_ids)

    def _fullstick_lane(self, env_ids: torch.Tensor) -> None:
        self.is_fullstick_env[env_ids] = False
        frac = float(self.cfg.rel_fullstick_envs)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        fwd = self.vel_command_b[env_ids, 0] > float(self.cfg.fullstick_min_x)
        # World-frame envs re-derive the body command from vel_command_w every step.
        sel = fwd & ~self.is_probe_env[env_ids] & ~self.is_standing_env[env_ids] & ~self.is_world_env[env_ids]
        sel &= torch.rand(env_ids.numel(), device=self.device) < frac
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        cap = self.env_caps_x()[ids]
        hi = torch.full_like(cap, self.fleet_cap_x() + float(self.cfg.fullstick_margin))
        lo = torch.minimum(cap, hi)
        # target: this cell's cap; observed: anything from there to beyond the fleet cap
        self.vel_command_b[ids, 0] = cap
        self.vel_command_w[ids, 0] = cap
        self.obs_x[ids] = lo + torch.rand_like(lo) * (hi - lo)
        self.is_atcap_env[ids] = True
        self.is_fullstick_env[ids] = True

    def _sweep_lane(self, env_ids: torch.Tensor) -> None:
        self.is_sweep_env[env_ids] = False
        frac = float(self.cfg.rel_sweep_envs)
        if frac <= 0.0 or env_ids.numel() == 0:
            return
        moving = self.vel_command_b[env_ids, 0].abs() > 0.3
        sel = moving & ~self.is_standing_env[env_ids] & ~self.is_probe_env[env_ids]
        sel &= torch.rand(env_ids.numel(), device=self.device) < frac
        ids = env_ids[sel]
        if ids.numel() == 0:
            return
        m = ids.numel()
        cap_yaw = float(self.cfg.ranges.ang_vel_z[1])
        a_lo, a_hi = self.cfg.sweep_amp_frac
        f_lo, f_hi = self.cfg.sweep_freq_hz
        self.sweep_amp[ids] = cap_yaw * (a_lo + torch.rand(m, device=self.device) * (a_hi - a_lo))
        self.sweep_freq[ids] = f_lo + torch.rand(m, device=self.device) * (f_hi - f_lo)
        self.sweep_phase[ids] = torch.rand(m, device=self.device) * 2.0 * math.pi
        self.sweep_t[ids] = 0.0
        self.is_heading_env[ids] = False      # the yaw rate is commanded directly
        self.is_sweep_env[ids] = True

    # -------------------------------------------------------------- update
    def _update_command(self) -> None:
        super()._update_command()
        if not bool(self.is_sweep_env.any()):
            return
        self.sweep_t += float(self._env.step_dt)
        wz = self.sweep_amp * torch.sin(2.0 * math.pi * self.sweep_freq * self.sweep_t + self.sweep_phase)
        self.vel_command_b[:, 2] = torch.where(self.is_sweep_env, wz, self.vel_command_b[:, 2])

    def _update_metrics(self) -> None:
        super()._update_metrics()
        n = max(int(self._env.max_episode_length), 1)
        self.metrics["fullstick_frac"] += self.is_fullstick_env.float() / n
        gap = torch.where(self.is_fullstick_env, self.obs_x - self.vel_command_b[:, 0], torch.zeros_like(self.obs_x))
        self.metrics["obs_minus_target_x"] += gap / n


@dataclass(kw_only=True)
class Phase7VelocityCommandCfg(Phase6VelocityCommandCfg):
    rel_fullstick_envs: float = 0.0
    """Share of forward segments whose OBSERVED forward command is raised above
    the env's cap (target stays at the cap). 0 disables."""
    fullstick_min_x: float = 0.3
    """Only segments already commanding more than this [m/s] enter the lane."""
    fullstick_margin: float = 0.5
    """Observed command reaches up to fleet cap + margin [m/s]."""
    rel_sweep_envs: float = 0.0
    """Share of moving segments with a sinusoidal yaw-rate sweep. 0 disables."""
    sweep_amp_frac: tuple[float, float] = (0.3, 1.0)
    """Sweep amplitude as a fraction of the yaw cap."""
    sweep_freq_hz: tuple[float, float] = (0.2, 0.8)

    def build(self, env: "ManagerBasedRlEnv") -> Phase7VelocityCommand:
        return Phase7VelocityCommand(self, env)


def upgrade_to_phase7_command(env_cfg, **overrides) -> Phase7VelocityCommandCfg:
    """Swap the twist term for :class:`Phase7VelocityCommandCfg`, keeping every field."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in _dc.fields(old)}
    kw.update(overrides)
    names = {f.name for f in _dc.fields(Phase7VelocityCommandCfg)}
    new = Phase7VelocityCommandCfg(**{k: v for k, v in kw.items() if k in names})
    env_cfg.commands["twist"] = new
    return new


# ----------------------------------------------------------------- target view
class TargetCommand(CommandTerm):
    """Read-only view of a :class:`Phase7VelocityCommand`'s target."""

    cfg: "TargetCommandCfg"

    def __init__(self, cfg: "TargetCommandCfg", env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)

    def _src(self) -> Phase7VelocityCommand:
        return self._env.command_manager.get_term(self.cfg.source)

    @property
    def command(self) -> torch.Tensor:
        return self._src().target_command

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self) -> None:
        pass


@dataclass(kw_only=True)
class TargetCommandCfg(CommandTermCfg):
    source: str = "twist"
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)

    def build(self, env: "ManagerBasedRlEnv") -> TargetCommand:
        return TargetCommand(self, env)
