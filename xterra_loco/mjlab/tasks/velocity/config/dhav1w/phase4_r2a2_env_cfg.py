"""rl_ownfast stage r2a2 (30 Nov 2026): r2a plus stance-creep episodes (exposure); the teachers live in rl/r2a2_bc.py.

Agreed plan ``plans/rl_ownfast/10_agreed_plan_r2a2.md``. ``XT_R2A2_QUOTA`` (0.2) of the new episodes on a flat tile,
unloaded and outside the dash / sprint-cohort / exam rows (and not already a paired r1 manoeuvre) become stance-creep
episodes with a held command sequence:
  zero U(2.5, 3.5) s -> move U(3.5, 4.5) s -> zero U(4.5, 5.5) s, then ordinary commands;
  move = forward (half) from {0.25, 0.5, 1.0, 1.5} or U(0.2, 2.0), or reverse from {-0.25, -0.5} or U(-0.5, -0.2);
  1 in 5 of these episodes is a zero-only hold of U(10, 12) s.
Stage logged as ``Curriculum/r2_stats/q_*``.
"""

from __future__ import annotations

import os

import torch
from mjlab.managers import EventTermCfg

from . import phase4_r2_env_cfg as r2

R2A2_QUOTA = float(os.environ.get("XT_R2A2_QUOTA", 0.2))
FWD_SET, REV_SET = (0.25, 0.5, 1.0, 1.5), (-0.25, -0.5)


def _r2a2_mark_fresh(env, env_ids):
    fresh = env.__dict__.setdefault("_xt_r2q_fresh", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    if env_ids is None:
        fresh[:] = True
    else:
        fresh[env_ids.to(env.device, dtype=torch.long)] = True


def _u(n, lo, hi, dev):
    return lo + torch.rand(n, device=dev) * (hi - lo)


def _r2a2_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R2A2CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R2A2Command(cls):
                def _resample_command(self, env_ids):
                    super()._resample_command(env_ids)
                    e, dev = self._env, self.device
                    n_all = e.num_envs
                    stage = e.__dict__.setdefault("_xt_r2q_stage", torch.zeros(n_all, dtype=torch.long, device=dev))
                    move = e.__dict__.setdefault("_xt_r2q_move", torch.zeros(n_all, device=dev))
                    fresh = e.__dict__.setdefault("_xt_r2q_fresh", torch.zeros(n_all, dtype=torch.bool, device=dev))
                    cnt = e.__dict__.setdefault("_xt_r2q_cnt", torch.zeros(5, device=dev))
                    if env_ids.numel() == 0:
                        return
                    is_fresh = fresh[env_ids]
                    fresh[env_ids] = False
                    st = torch.where(is_fresh, torch.zeros_like(stage[env_ids]), stage[env_ids])
                    stage[env_ids] = st

                    def hold(ids, vx, lo, hi, kind, nxt):
                        z = torch.zeros(ids.numel(), device=dev)
                        self._r1_set(ids, vx, z, _u(ids.numel(), lo, hi, dev), kind)
                        stage[ids] = nxt

                    # stage 1 (first zero) -> 2 (move)
                    s1 = env_ids[st == 1]
                    if s1.numel():
                        v = move[s1]
                        kind = torch.where(v < 0, 1, torch.where(v < 1.2, 2, 3))
                        hold(s1, v, 3.5, 4.5, kind, 2)
                    # stage 2 (move) -> 3 (second zero)
                    s2 = env_ids[st == 2]
                    if s2.numel():
                        hold(s2, torch.zeros(s2.numel(), device=dev), 4.5, 5.5, 7, 3)
                    # stage 3 -> ordinary commands (super() already drew them)
                    stage[env_ids[st == 3]] = 0
                    # new episodes: draw the quota
                    cand = env_ids[is_fresh]
                    if cand.numel() == 0:
                        return
                    _, col = self.current_tiles()
                    loaded = getattr(e, "_xt_loaded", None)
                    ok = (col[cand] == self.flat_col) & ~self.is_dash_env[cand]
                    if loaded is not None:
                        ok &= ~loaded[cand]
                    for attr in ("is_sprint_cohort",):
                        f = getattr(self, attr, None)
                        if f is not None:
                            ok &= ~f[cand]
                    exam = getattr(e, "_xt_arm10_exam", None)
                    if exam is not None:
                        ok &= ~exam[cand]
                    r1s = getattr(e, "_xt_r1_stage", None)
                    if r1s is not None:
                        ok &= r1s[cand] == 0
                    cnt[0] += cand.numel()
                    cnt[1] += ok.float().sum()
                    pick = cand[ok & (torch.rand(cand.numel(), device=dev) < R2A2_QUOTA)]
                    m = pick.numel()
                    if m == 0:
                        return
                    zero_only = torch.rand(m, device=dev) < 0.2
                    fwd = torch.rand(m, device=dev) < 0.5
                    from_set = torch.rand(m, device=dev) < 0.5
                    fs = torch.tensor(FWD_SET, device=dev)[torch.randint(len(FWD_SET), (m,), device=dev)]
                    rs = torch.tensor(REV_SET, device=dev)[torch.randint(len(REV_SET), (m,), device=dev)]
                    v = torch.where(fwd, torch.where(from_set, fs, _u(m, 0.2, 2.0, dev)),
                                    torch.where(from_set, rs, _u(m, -0.5, -0.2, dev)))
                    move[pick] = v
                    zo, mv = pick[zero_only], pick[~zero_only]
                    if zo.numel():
                        hold(zo, torch.zeros(zo.numel(), device=dev), 10.0, 12.0, 7, 3)
                    if mv.numel():
                        hold(mv, torch.zeros(mv.numel(), device=dev), 2.5, 3.5, 7, 1)
                    cnt[2] += m
                    cnt[3] += zo.numel()
                    cnt[4] += (fwd & ~zero_only).float().sum()

            cmd.__class__ = R2A2Command
            return cmd

    return R2A2CommandCfg


def _r2a2_stats(env, env_ids):
    out = r2._r2_stats(env, env_ids)
    cnt = getattr(env, "_xt_r2q_cnt", None)
    if cnt is not None and float(cnt[0]) > 0:
        out["q_eligible_frac"] = float(cnt[1] / cnt[0])
        out["q_assigned_frac"] = float(cnt[2] / cnt[0])
        out["q_zero_only_frac"] = float(cnt[3] / cnt[2].clamp(min=1.0))
        out["q_forward_frac"] = float(cnt[4] / cnt[2].clamp(min=1.0))
        cnt.zero_()
    st = getattr(env, "_xt_r2q_stage", None)
    if st is not None:
        out["q_active_frac"] = float((st > 0).float().mean())
    return out


def r2a2_env_cfg(play: bool = False):
    cfg = r2.r2a_env_cfg(play)
    if play:
        return cfg
    cfg.events["r2a2_mark_fresh"] = EventTermCfg(func=_r2a2_mark_fresh, mode="reset")
    tw = cfg.commands["twist"]
    cfg.commands["twist"] = _r2a2_cmd_cfg(tw)(**vars(tw))
    from mjlab.managers import CurriculumTermCfg
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r2a2_stats)
    return cfg


def r2a2_runner_cfg():
    cfg = r2.r2a_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r2a2_bc:R2A2BCPPO"
    cfg.run_name = "r2a2"
    return cfg
