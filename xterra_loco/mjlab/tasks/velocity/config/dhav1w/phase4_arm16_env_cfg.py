"""Arm 16 (24 Nov, ChatGPT round 9): loaded launch posture.

Finding (launch bisect, forward-high 10 kg at 5.0 / 6.0 m/s, measured law): every checkpoint from 15b @250 to 15c2 @300
dives 38-42 deg nose-down about 1.4 s into the launch (unloaded: 13 deg). Some recover, some touch the trunk at 4-5 m. The
arm 15 curriculum counted the dive as success (10 m without a fall), and no pitch term acts on the arm 15 cohorts (arm 12's
nose-down term only fires on the random_rough column).

From 15b @250 (full resume), 100 updates, a checkpoint every 5:
- launch cohort always at full load (no rehearsal), commands 50 % U(3.0, 4.5), 25 % exactly 5.0, 25 % exactly 6.0;
- one new reward on that cohort for the first 3 s: -0.5 w_v clip((pitch - 0.20) / 0.20, 0, 4), pitch + = nose down,
  w_v = |track_lin_vel_x weight|; clip 4 so the 40 deg dive is not saturated;
- launch success (logged, per 5.0 / 6.0 command) = peak pitch <= 20 deg in the first 3 s AND 10 m within 8 s without a
  fall; peak pitch over the first 10 m logged too, so delaying the acceleration past 3 s shows up;
- uneven cohort frozen at L1 (A15_START_UNEVEN=1), the eval line hold kept; everything else unchanged.
"""

import math
from dataclasses import dataclass

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_arm15_env_cfg import Arm15bCommand, Arm15CommandCfg, arm15b_env_cfg, arm15b_runner_cfg

PITCH0, PITCH_SCALE, PITCH_CLIP = 0.20, 0.20, 4.0
LAUNCH_WINDOW_S = 3.0
POSTURE_WEIGHT_FRAC = 0.5
SUCCESS_PITCH_DEG, SUCCESS_DIST_M, SUCCESS_TIME_S = 20.0, 10.0, 8.0
STATS_WINDOW = 200


def sample_launch_speed(u, coin):
    """50 % U(3.0, 4.5), 25 % exactly 5.0, 25 % exactly 6.0 (coin decides, u draws the uniform part)."""
    uniform = 3.0 + u * 1.5
    return torch.where(coin < 0.5, uniform, torch.where(coin < 0.75, torch.full_like(u, 5.0), torch.full_like(u, 6.0)))


def launch_posture_cost(pitch):
    return ((pitch - PITCH0) / PITCH_SCALE).clamp(0.0, PITCH_CLIP)


def launch_success(peak3, t10, fell):
    return (peak3 <= math.radians(SUCCESS_PITCH_DEG)) & (t10 <= SUCCESS_TIME_S) & ~fell


def _pitch(env):
    g = env.scene["robot"].data.projected_gravity_b[:, 0]
    return torch.asin(g.clamp(-1.0, 1.0))                     # + = nose down (same as arm 12 and the evaluator)


def _buffers(env):
    if not hasattr(env, "_xt_a16_peak3"):
        n, dev = env.num_envs, env.device
        env._xt_a16_peak3 = torch.full((n,), -math.pi, device=dev)
        env._xt_a16_peak10 = torch.full((n,), -math.pi, device=dev)
        env._xt_a16_t10 = torch.full((n,), float("inf"), device=dev)
    return env._xt_a16_peak3, env._xt_a16_peak10, env._xt_a16_t10


def _a16_launch_posture(env):
    """Cost for the loaded launch cohort in its first 3 s; also keeps the per-episode launch statistics."""
    launch = getattr(env, "_xt_a15_launch", None)
    if launch is None:
        return torch.zeros(env.num_envs, device=env.device)
    peak3, peak10, t10 = _buffers(env)
    t = env.episode_length_buf.float() * env.step_dt
    pitch = _pitch(env)
    early = launch & (t < LAUNCH_WINDOW_S)
    pos = env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    dist = pos.norm(dim=1)
    before10 = launch & torch.isinf(t10)
    env._xt_a16_peak3 = torch.where(early, torch.maximum(peak3, pitch), peak3)
    env._xt_a16_peak10 = torch.where(before10, torch.maximum(peak10, pitch), peak10)
    env._xt_a16_t10 = torch.where(before10 & (dist >= SUCCESS_DIST_M), t, t10)
    return torch.where(early, launch_posture_cost(pitch), torch.zeros_like(pitch))


def _a16_launch_stats(env, env_ids):
    """Before the reset: score finished launch episodes per command (5.0 / 6.0 / uniform), then clear their buffers."""
    peak3, peak10, t10 = _buffers(env)
    out = {}
    launch = getattr(env, "_xt_a15_launch", None)
    if env.common_step_counter > 0 and launch is not None:
        tm = env.termination_manager
        done = launch[env_ids]
        if done.any():
            ids = env_ids[done]
            fell = (tm.get_term("fell_over") | tm.get_term("base_contact"))[ids]
            ok = launch_success(peak3[ids], t10[ids], fell)
            cmd = env.command_manager.get_term("twist")._dash_cmd[ids, 0]
            st = env.__dict__.setdefault("_xt_a16_stats", {})
            for tag, m in (("5", (cmd - 5.0).abs() < 1e-3), ("6", (cmd - 6.0).abs() < 1e-3), ("u", cmd < 4.51)):
                if m.any():
                    w = st.setdefault(tag, {"ok": [], "peak3": [], "peak10": []})
                    w["ok"] = (w["ok"] + ok[m].tolist())[-STATS_WINDOW:]
                    w["peak3"] = (w["peak3"] + torch.rad2deg(peak3[ids][m]).tolist())[-STATS_WINDOW:]
                    w["peak10"] = (w["peak10"] + torch.rad2deg(peak10[ids][m]).tolist())[-STATS_WINDOW:]
        for tag, w in getattr(env, "_xt_a16_stats", {}).items():
            if w["ok"]:
                out[f"success_{tag}"] = sum(w["ok"]) / len(w["ok"])
                out[f"peak3_deg_{tag}"] = sum(w["peak3"]) / len(w["peak3"])
                out[f"peak10_deg_{tag}"] = sum(w["peak10"]) / len(w["peak10"])
    peak3[env_ids] = -math.pi
    peak10[env_ids] = -math.pi
    t10[env_ids] = float("inf")
    return out


class Arm16Command(Arm15bCommand):
    uneven_frozen = True
    launch_rehearsal = False

    def _fixed_dash_speed(self, ids, u):
        out = super()._fixed_dash_speed(ids, u)
        launch = getattr(self._env, "_xt_a15_launch", None)
        if launch is None:
            return out
        v = sample_launch_speed(u, torch.rand_like(u))
        return torch.where(launch[ids], v.to(out.dtype), out)


@dataclass(kw_only=True)
class Arm16CommandCfg(Arm15CommandCfg):
    def build(self, env):
        return Arm16Command(self, env)


def arm16_env_cfg(play=False):
    cfg = arm15b_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"] = Arm16CommandCfg(**vars(cfg.commands["twist"]))
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    cfg.rewards["a16_launch_posture"] = RewardTermCfg(func=_a16_launch_posture, weight=-POSTURE_WEIGHT_FRAC * w_v)
    cfg.curriculum["a16_launch_stats"] = CurriculumTermCfg(func=_a16_launch_stats)
    return cfg


def arm16_runner_cfg():
    cfg = arm15b_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm16"
    cfg.max_iterations = 100
    cfg.save_interval = 5
    return cfg
