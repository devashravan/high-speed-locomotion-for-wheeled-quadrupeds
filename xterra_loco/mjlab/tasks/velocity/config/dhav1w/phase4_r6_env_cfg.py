"""rl_ownfast stage r6a (30 Nov 2026): the r3 env plus a lateral command cohort (agreed plan 17).

D2's command draw zeroes the lateral command on every flat row, so recent stages never commanded sideways motion.
At a command resample, an ordinary flat, unloaded row (no dash / sprint cohort / exam / standing / paired r1 manoeuvre
/ stance-creep sequence) becomes a lateral row with probability ``XT_R6_LAT_P`` (0.5). Measured at 2048 envs: such
rows are only 1.5 % of all rows (flat = 36 %: dash 17.8, exam 10.8, payload 9.7, sprint cohort 6.9), so the lateral
share is about 0.75 % of rows - the size of r2a2's low-speed teacher set (0.95 %), which moved 0.5 m/s tracking
from 0.24 to 0.47. Dash, exam, payload and sprint-cohort rows are not touched.
  vy = +-U(XT_R6_LAT_VY), vx = 0 (half) or U(0, 2), wz = 0, held U(4, 6) s, D2 kind 0 (none of D2's straight / turn
  terms apply). The trainer (rl/r6_bc.py) finds these rows from the commanded vy in the observation.
r6a3: ``XT_R6_REV_FRAC`` of those picked rows become reverse rows instead (vx = -U(0.3, 1.0), vy = wz = 0, D2 kind 1),
for the reverse teacher of rl/r6_bc.py. 0 (default) = none.
The hip-hold teacher needs nothing from the env. Logged as ``Curriculum/r2_stats/r6_*``.
"""

from __future__ import annotations

import os

import torch

from . import phase4_r2a2_env_cfg as q
from . import phase4_r3_env_cfg as r3

R6_LAT_P = float(os.environ.get("XT_R6_LAT_P", 0.5))
R6_REV_FRAC = float(os.environ.get("XT_R6_REV_FRAC", 0.0))
R6_LAT_VY = tuple(float(v) for v in os.environ.get("XT_R6_LAT_VY", "0.1,0.5").split(","))


def _r6_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R6CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R6Command(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e, dev = self._env, self.device
                    if env_ids.numel() == 0:
                        return
                    stage = e._xt_r2q_stage
                    _, col = self.current_tiles()
                    ok = (stage[env_ids] == 0) & (col[env_ids] == self.flat_col) & ~self.is_dash_env[env_ids] \
                        & ~self.is_standing_env[env_ids]
                    for f in (getattr(self, "is_sprint_cohort", None), getattr(e, "_xt_loaded", None),
                              getattr(e, "_xt_arm10_exam", None)):
                        if f is not None:
                            ok &= ~f[env_ids]
                    r1s = getattr(e, "_xt_r1_stage", None)
                    if r1s is not None:
                        ok &= r1s[env_ids] == 0
                    pick = env_ids[ok & (torch.rand(env_ids.numel(), device=dev) < R6_LAT_P)]
                    cnt = e.__dict__.setdefault("_xt_r6_cnt", torch.zeros(3, device=dev))
                    cnt += torch.tensor([float(env_ids.numel()), float(ok.sum()), float(pick.numel())], device=dev)
                    m = pick.numel()
                    if m == 0:
                        return
                    vx = torch.where(torch.rand(m, device=dev) < 0.5, torch.zeros(m, device=dev), q._u(m, 0.0, 2.0, dev))
                    sg = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
                    vy = sg * q._u(m, R6_LAT_VY[0], R6_LAT_VY[1], dev)
                    self._r1_set(pick, vx, torch.zeros(m, device=dev), q._u(m, 4.0, 6.0, dev), 0)
                    self.vel_command_b[pick, 1] = vy.to(self.vel_command_b.dtype)
                    self.vel_command_w[pick] = self.vel_command_b[pick]
                    self._d2_set[pick] = self.vel_command_b[pick, :3].float()
                    if R6_REV_FRAC > 0.0:                      # part of the cohort backs up instead
                        rv = pick[torch.rand(m, device=dev) < R6_REV_FRAC]
                        k = rv.numel()
                        if k:
                            self._r1_set(rv, -q._u(k, 0.3, 1.0, dev), torch.zeros(k, device=dev), q._u(k, 4.0, 6.0, dev), 1)

            cmd.__class__ = R6Command
            return cmd

    return R6CommandCfg


def _r6_stats(env, env_ids):
    out = r3._r3_stats(env, env_ids)
    cnt = getattr(env, "_xt_r6_cnt", None)
    if cnt is not None and float(cnt[0]) > 0:
        out["r6_lat_eligible_frac"] = float(cnt[1] / cnt[0])
        out["r6_lat_started_frac"] = float(cnt[2] / cnt[0])
        cnt.zero_()
    cmd = env.command_manager.get_term("twist").vel_command_b
    out["r6_lat_active_frac"] = float((cmd[:, 1].abs() > 0.05).float().mean())
    return out


def r6_env_cfg(play: bool = False):
    cfg = r3.r3_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _r6_cmd_cfg(tw)(**vars(tw))
    from mjlab.managers import CurriculumTermCfg
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r6_stats)
    return cfg


def r6a_runner_cfg():
    cfg = r3.r3_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r6_bc:R6BCPPO"
    cfg.run_name = "r6a"
    return cfg
