"""rl_ownfast round r3 (30 Nov 2026): r2a2 + more standing + stance-creep sequences at any command change.

Plan ``plans/rl_ownfast/11_claude_plan_r3.md`` (Codex review folded in). On top of ``r2a2_env_cfg``:
1. ``rel_standing_envs`` -> ``XT_R3_STAND_SHARE`` (0.25; owner, 30 Nov; was 0.15).
2. A stance-creep sequence (r2a2's stage machine) may also start at an ordinary command resample, with probability
   ``XT_R3_SEQ_P`` (0.10), on flat, unloaded rows that are not dash / sprint-cohort / exam / standing rows, carry no
   paired r1 manoeuvre or running sequence, and move slower than 0.3 m/s (a sequence starts at zero).
   A running sequence is dropped (back to ordinary commands) if the parent draw at a resample made the row a dash or
   sprint-cohort row, so no protected-cohort flag is left set under a sequence command.
The sprint wheel-overspeed threshold (``XT_S_WTH``) and the sprint BC release are set by the launcher / trainer.
"""

from __future__ import annotations

import os

import torch

from . import phase4_r2a2_env_cfg as q

R3_STAND_SHARE = float(os.environ.get("XT_R3_STAND_SHARE", 0.25))
R3_SEQ_P = float(os.environ.get("XT_R3_SEQ_P", 0.10))


def _r3_cmd_cfg(base):
    from dataclasses import dataclass

    @dataclass(kw_only=True)
    class R3CommandCfg(type(base)):
        def build(self, env):
            cmd = super().build(env)
            cls = type(cmd)

            class R3Command(cls):
                def _resample_command(self, env_ids):
                    e, dev = self._env, self.device
                    stage = e.__dict__.get("_xt_r2q_stage")
                    before = None if stage is None else stage[env_ids].clone()
                    super()._resample_command(env_ids)
                    stage = e._xt_r2q_stage
                    if env_ids.numel() == 0:
                        return
                    cohort = getattr(self, "is_sprint_cohort", None)
                    protected = self.is_dash_env[env_ids].clone()
                    if cohort is not None:
                        protected |= cohort[env_ids]
                    # a running sequence whose row became protected at this draw: drop it
                    drop = env_ids[(stage[env_ids] > 0) & protected]
                    stage[drop] = 0
                    # new starts at an ordinary resample (episode starts are handled by r2a2's quota)
                    if before is None:
                        return
                    ordinary = (before == 0) & (stage[env_ids] == 0)
                    _, col = self.current_tiles()
                    loaded = getattr(e, "_xt_loaded", None)
                    v = e.scene["robot"].data.root_link_lin_vel_b[env_ids, :2].norm(dim=1)
                    ok = ordinary & (col[env_ids] == self.flat_col) & ~protected & ~self.is_standing_env[env_ids] & (v < 0.3)
                    if loaded is not None:
                        ok &= ~loaded[env_ids]
                    exam = getattr(e, "_xt_arm10_exam", None)
                    if exam is not None:
                        ok &= ~exam[env_ids]
                    r1s = getattr(e, "_xt_r1_stage", None)
                    if r1s is not None:
                        ok &= r1s[env_ids] == 0
                    pick = env_ids[ok & (torch.rand(env_ids.numel(), device=dev) < R3_SEQ_P)]
                    m = pick.numel()
                    cnt = e.__dict__.setdefault("_xt_r3_cnt", torch.zeros(3, device=dev))
                    cnt[0] += env_ids.numel()
                    cnt[1] += ok.float().sum()
                    cnt[2] += m
                    if m == 0:
                        return
                    fwd = torch.rand(m, device=dev) < 0.5
                    from_set = torch.rand(m, device=dev) < 0.5
                    fs = torch.tensor(q.FWD_SET, device=dev)[torch.randint(len(q.FWD_SET), (m,), device=dev)]
                    rs = torch.tensor(q.REV_SET, device=dev)[torch.randint(len(q.REV_SET), (m,), device=dev)]
                    e._xt_r2q_move[pick] = torch.where(fwd, torch.where(from_set, fs, q._u(m, 0.2, 2.0, dev)),
                                                       torch.where(from_set, rs, q._u(m, -0.5, -0.2, dev)))
                    z = torch.zeros(m, device=dev)
                    self._r1_set(pick, z, z, q._u(m, 2.5, 3.5, dev), 7)
                    stage[pick] = 1

            cmd.__class__ = R3Command
            return cmd

    return R3CommandCfg


def _r3_stats(env, env_ids):
    out = q._r2a2_stats(env, env_ids)
    cnt = getattr(env, "_xt_r3_cnt", None)
    if cnt is not None and float(cnt[0]) > 0:
        out["r3_seq_eligible_frac"] = float(cnt[1] / cnt[0])
        out["r3_seq_started_frac"] = float(cnt[2] / cnt[0])
        cnt.zero_()
    return out


def r3_env_cfg(play: bool = False):
    cfg = q.r2a2_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.rel_standing_envs = R3_STAND_SHARE
    cfg.commands["twist"] = _r3_cmd_cfg(tw)(**vars(tw))
    from mjlab.managers import CurriculumTermCfg
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r3_stats)
    return cfg


def r3_runner_cfg():
    cfg = q.r2a2_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r3_bc:R3BCPPO"
    cfg.run_name = "r3"
    return cfg


def r4s_runner_cfg():
    """Stage r4s: the r3 env with the sprint-teacher trainer (rl/r4_bc.py)."""
    cfg = r3_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r4_bc:R4BCPPO"
    cfg.run_name = "r4s"
    return cfg
