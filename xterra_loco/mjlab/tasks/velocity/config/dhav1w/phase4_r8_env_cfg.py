"""rl_ownfast stage r8s (1 Dec 2026): the r6b slope env with fast slope commands on a per-env speed curriculum.

Owner (1 Dec): the target on slopes is speed, up to 25 deg; slope commands start at 3 m/s and rise to 6 m/s in a
curriculum, no low speeds. Measured on the base (r7t2 @70, 2 m ramps): it crosses 20 - 30 deg at 3 - 5 m/s commands
without falling, but climbs 25 deg at 1.7 / 2.1 m/s for a 3 / 4 m/s command, with the wheel motors at the torque they
can give and the rims slipping; so more climb speed has to come from the legs, which the policy must learn.

Changes on top of r6b (launcher: XT_R6B_DEG=20,25, so every slope row is inside the target grades):
  command     moving slope rows draw vx U(XT_R8_V0, cap of this env), vy = wz = 0; standing draws stay.
  curriculum  every slope env has its own cap, starting at XT_R8_V0 (3). At its reset: + XT_R8_STEP (0.25) up to
              XT_R8_V1 (6) if the episode did not fail and its mean forward speed over its CLIMBING steps was at
              least XT_R8_UP (0.6) of the mean command there; - XT_R8_STEP if it failed or stayed below XT_R8_DOWN
              (0.4). Climbing = body rising faster than 0.3 m/s; the descent is left out because its speed would mask
              a weak climb, and the base climbs at 0.57 - 0.67 of a 3 m/s command (Codex review, plan 23). Episodes
              with fewer than 50 climbing steps and no failure change nothing. (Per-env levels as mjlab's terrain
              curriculum; command range grown on tracking as in Margolis et al., "Rapid Locomotion via RL", 2022.)
  reward      ``r8_progress``: on moving slope envs, forward speed capped at the command, divided by the command
              (0 .. 1), weight XT_R8_W_PROG. r6b's overspeed penalty stays.
The state is not saved in checkpoints: a resumed or warm-started run starts every cap at XT_R8_V0 again.
"""

from __future__ import annotations

import os

import torch
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg

from . import phase4_r6b_env_cfg as r6b

R8_V0 = float(os.environ.get("XT_R8_V0", 3.0))
R8_V1 = float(os.environ.get("XT_R8_V1", 6.0))
R8_STEP = float(os.environ.get("XT_R8_STEP", 0.25))
R8_UP = float(os.environ.get("XT_R8_UP", 0.6))
R8_DOWN = float(os.environ.get("XT_R8_DOWN", 0.4))
R8_W_PROG = float(os.environ.get("XT_R8_W_PROG", 1.0))
R8_MIN_STEPS = 50
R8_CLIMB_VZ = 0.3


def _cap(env) -> torch.Tensor:
    c = env.__dict__.get("_xt_r8_cap")
    if c is None:
        c = env._xt_r8_cap = torch.full((env.num_envs,), R8_V0, device=env.device)
        env._xt_r8_acc = torch.zeros(env.num_envs, 3, device=env.device)      # climbing: sum speed, sum command, steps
    return c


def _moving(env):
    """(moving slope envs [N] bool, forward speed [N], forward command [N])."""
    c = env.command_manager.get_command("twist")[:, 0]
    v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    return r6b._mask(env) & (c > 0.3), v, c


def _r8_acc_term(env):
    """Every policy step: per-env sums over the climbing steps for the speed curriculum. Terminates nothing."""
    _cap(env)
    m, v, c = _moving(env)
    m = m & (env.scene["robot"].data.root_link_lin_vel_w[:, 2] > R8_CLIMB_VZ)
    env._xt_r8_acc += torch.stack((v, c, torch.ones_like(v)), dim=1) * m.unsqueeze(1)
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r8_progress(env):
    m, v, c = _moving(env)
    return torch.where(m, torch.minimum(v.clamp_min(0.0), c) / c.clamp_min(0.3), torch.zeros_like(v))


def r8_update_caps(cap, acc, failed, ids):
    """New caps for the resetting slope envs ``ids`` (in place); returns (number raised, number lowered)."""
    judged = acc[ids, 2] >= R8_MIN_STEPS
    ratio = acc[ids, 0] / acc[ids, 1].clamp_min(1e-6)
    up = judged & ~failed & (ratio >= R8_UP)
    down = failed | (judged & (ratio < R8_DOWN))
    cap[ids] = (cap[ids] + R8_STEP * (up.float() - down.float())).clamp(R8_V0, R8_V1)
    acc[ids] = 0.0
    return int(up.sum()), int(down.sum())


def _r8_stats(env, env_ids):
    out = r6b._r6b_stats(env, env_ids)
    cap = _cap(env)
    sl = r6b._mask(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids[sl[env_ids]]
    if ids.numel():
        r8_update_caps(cap, env._xt_r8_acc, env.termination_manager.terminated[ids], ids)
    if bool(sl.any()):
        out["r8_cap_mean"] = float(cap[sl].mean())
        out["r8_cap_max"] = float(cap[sl].max())
        out["r8_cap_top_share"] = float((cap[sl] >= R8_V1 - 1e-6).float().mean())
    return out


def _r8_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R8CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R8Command(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)       # r6b: slope rows straight, standing draws kept
                    if env_ids.numel() == 0:
                        return
                    ids = env_ids[r6b._mask(self._env)[env_ids] & ~self.is_standing_env[env_ids]]
                    m = ids.numel()
                    if m == 0:
                        return
                    dev = self.device
                    vx = R8_V0 + torch.rand(m, device=dev) * (_cap(self._env)[ids] - R8_V0)
                    self._r1_set(ids, vx, torch.zeros(m, device=dev), self.time_left[ids].clone(), 0)

            cmd.__class__ = R8Command
            return cmd

    return R8CommandCfg


def r8_env_cfg(play: bool = False):
    cfg = r6b.r6b_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.terrain_speed_caps = {**tw.terrain_speed_caps, **{n: R8_V1 for n in r6b.SLOPES}}
    cfg.commands["twist"] = _r8_cmd_cfg(tw)(**vars(tw))
    cfg.terminations["r8_acc"] = TerminationTermCfg(func=_r8_acc_term)
    if R8_W_PROG > 0.0:
        cfg.rewards["r8_progress"] = RewardTermCfg(func=_r8_progress, weight=R8_W_PROG)
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r8_stats)
    return cfg


def r8s_runner_cfg():
    cfg = r6b.r6b_runner_cfg()
    cfg.run_name = "r8s"
    return cfg
