"""Arm 17 (24 Nov, ChatGPT rounds 11 / 11b): stand-to-launch for the loaded cohorts.

Findings (collab/tools/a16_replay.py, settle_sum.py): the evaluator stands the robot at zero command for --settle-s (default
1 s) and then steps the command; training launched from the reset pose at t = 0. With the forward-high 10 kg the robot cannot
hold still, in the training sim (|vx| 0.27 m/s while standing, +9 deg / +0.46 m/s creep at 3 s) and in the evaluator
(+10 deg / +0.54 m/s at 3 s), and the launch from that state dives further. Training never asked a loaded robot to stand.

Arm 17 (from 16b or 15b @250, full resume): both loaded cohorts first stand at zero command (vx, vy, wz all 0) for
25 % exactly 1 s, 25 % exactly 3 s, 50 % U(0.5, 3) s, then the step to their command, no reset in between. Launch cohort:
full forward-high load always, commands 50 % U(3, 4.5) / 25 % 5.0 / 25 % 6.0 (arm 16). Uneven cohort frozen at its level,
the eval line hold after the stand. No posture cost; standing is rewarded only by the existing terms (tracking zero).
Logged per finished loaded episode: standing |vx| mean, standing |pitch| max, displacement over the stand, and the peak
pitch in the 3 s after command onset per 5.0 / 6.0 command.
"""

import math
from dataclasses import dataclass, replace

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from .phase4_arm15_env_cfg import Arm15CommandCfg, arm15b_env_cfg, arm15b_runner_cfg
from .phase4_arm16_env_cfg import Arm16Command
from .phase4_arm16b_env_cfg import add_wheel_margin

STAND_FIXED = (1.0, 3.0)                 # the evaluator's default settle and a long stand
STAND_RANGE = (0.5, 3.0)
LAUNCH_PEAK_WINDOW_S = 3.0
STATS_WINDOW = 200


def sample_stand_time(u, coin):
    """25 % exactly 1 s, 25 % exactly 3 s, 50 % U(0.5, 3) s."""
    uniform = STAND_RANGE[0] + u * (STAND_RANGE[1] - STAND_RANGE[0])
    return torch.where(coin < 0.25, torch.full_like(u, STAND_FIXED[0]),
                       torch.where(coin < 0.5, torch.full_like(u, STAND_FIXED[1]), uniform))


def standing(t, stand_time, loaded):
    return loaded & (t < stand_time)


def _buf(env, name, fill):
    full = getattr(env, name, None)
    if full is None:
        full = torch.full((env.num_envs,), float(fill), device=env.device)
        setattr(env, name, full)
    return full


class StandPhaseMixin:
    """The loaded cohorts stand at zero command for a sampled time, then step to their command (arm 17, reused by arm 18).
    Put it before the command class in the bases so its _update_command runs after the parent's (line hold included)."""

    def _fixed_dash_speed(self, ids, u):
        out = super()._fixed_dash_speed(ids, u)
        stand = _buf(self._env, "_xt_a17_stand", 0.0)
        stand[ids] = sample_stand_time(torch.rand_like(u), torch.rand_like(u))
        return out

    def _update_command(self):
        super()._update_command()
        env = self._env
        launch = getattr(env, "_xt_a15_launch", None)
        if launch is None:
            return
        loaded = launch | env._xt_a15_uneven
        t = env.episode_length_buf.float() * env.step_dt
        stand_t = _buf(env, "_xt_a17_stand", 0.0)
        st = standing(t, stand_t, loaded)
        self.vel_command_b[st] = 0.0
        after = loaded & ~st & self.is_dash_env
        self.vel_command_b[after, 0] = self._dash_cmd[after, 0]
        # statistics (device tensors, no host sync)
        data = self.robot.data
        vx = data.root_link_lin_vel_b[:, 0].abs()
        pitch = torch.rad2deg(torch.asin(data.projected_gravity_b[:, 0].clamp(-1.0, 1.0)))
        steps = _buf(env, "_xt_a17_stand_steps", 0.0)
        vxsum = _buf(env, "_xt_a17_stand_vx", 0.0)
        pmax = _buf(env, "_xt_a17_stand_pitch", 0.0)
        disp = _buf(env, "_xt_a17_stand_disp", 0.0)
        peak = _buf(env, "_xt_a17_launch_peak", -180.0)
        steps += st.float()
        vxsum += torch.where(st, vx, torch.zeros_like(vx))
        pmax.copy_(torch.where(st, torch.maximum(pmax, pitch.abs()), pmax))
        pos = data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        disp.copy_(torch.where(st, pos.norm(dim=1), disp))
        win = loaded & (t >= stand_t) & (t < stand_t + LAUNCH_PEAK_WINDOW_S)
        peak.copy_(torch.where(win, torch.maximum(peak, pitch), peak))


class Arm17Command(StandPhaseMixin, Arm16Command):
    launch_frozen = True


@dataclass(kw_only=True)
class Arm17CommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm17Command(self, env)


def _a17_stand_stats(env, env_ids):
    """Before the reset: finished loaded episodes that completed their stand and 3 s of launch go into per-command windows;
    then the per-env buffers of env_ids are cleared."""
    out = {}
    launch = getattr(env, "_xt_a15_launch", None)
    if launch is None or not hasattr(env, "_xt_a17_stand_steps"):
        return out
    t = env.episode_length_buf.float() * env.step_dt
    stand_t = env._xt_a17_stand
    if env.common_step_counter > 0:
        loaded = (launch | env._xt_a15_uneven)[env_ids]
        done = loaded & (t[env_ids] >= stand_t[env_ids] + LAUNCH_PEAK_WINDOW_S)
        if done.any():
            ids = env_ids[done]
            cmd = env.command_manager.get_term("twist")._dash_cmd[ids, 0]
            row = {
                "stand_abs_vx": env._xt_a17_stand_vx[ids] / env._xt_a17_stand_steps[ids].clamp_min(1.0),
                "stand_abs_pitch_max_deg": env._xt_a17_stand_pitch[ids],
                "stand_disp_m": env._xt_a17_stand_disp[ids],
                "launch_peak_deg": env._xt_a17_launch_peak[ids],
            }
            st = env.__dict__.setdefault("_xt_a17_stats", {})
            is_launch = launch[ids]
            groups = {"launch5": is_launch & ((cmd - 5.0).abs() < 1e-3), "launch6": is_launch & ((cmd - 6.0).abs() < 1e-3),
                      "launch": is_launch, "uneven": ~is_launch}
            for g, m in groups.items():
                if m.any():
                    w = st.setdefault(g, {k: [] for k in row})
                    for k, v in row.items():
                        w[k] = (w[k] + v[m].tolist())[-STATS_WINDOW:]
        for g, w in getattr(env, "_xt_a17_stats", {}).items():
            for k, v in w.items():
                if v and (g in ("launch", "uneven") or k == "launch_peak_deg"):
                    out[f"{g}_{k}"] = sum(v) / len(v)
    for name, fill in (("_xt_a17_stand_steps", 0.0), ("_xt_a17_stand_vx", 0.0), ("_xt_a17_stand_pitch", 0.0),
                       ("_xt_a17_stand_disp", 0.0), ("_xt_a17_launch_peak", -180.0)):
        getattr(env, name)[env_ids] = fill
    return out


def _a17_time_out(env):
    """The usual horizon, plus the sampled stand time for loaded episodes (ChatGPT 11b): standing must not eat locomotion."""
    base = env.episode_length_buf >= env.max_episode_length
    launch = getattr(env, "_xt_a15_launch", None)
    stand = getattr(env, "_xt_a17_stand", None)
    if launch is None or stand is None:
        return base
    extra = torch.round(stand / env.step_dt).long()
    loaded = launch | env._xt_a15_uneven
    return torch.where(loaded, env.episode_length_buf >= env.max_episode_length + extra, base)


def arm17_env_cfg(play=False, margin=True):
    cfg = arm15b_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["time_out"] = replace(cfg.terminations["time_out"], func=_a17_time_out)   # a copy: other tasks keep theirs
    cfg.commands["twist"] = Arm17CommandCfg(**vars(cfg.commands["twist"]))
    if margin:
        add_wheel_margin(cfg)
    cfg.curriculum["a17_stand_stats"] = CurriculumTermCfg(func=_a17_stand_stats)
    return cfg


def arm17_nomargin_env_cfg(play=False):
    return arm17_env_cfg(play, margin=False)


def arm17_runner_cfg():
    cfg = arm15b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm17"
    cfg.max_iterations = 100
    cfg.save_interval = 5
    return cfg


del math
