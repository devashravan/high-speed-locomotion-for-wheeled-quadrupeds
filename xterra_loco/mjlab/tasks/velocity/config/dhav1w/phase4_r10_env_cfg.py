"""rl_ownfast stage r10 (1 Dec 2026): football-ground field cohort on r7t2's env (plans/rl_ownfast/31_*, 33_*).

Agreed plan (33): 25 % of all envs (XT_R10_SHARE), taken from the flat terrain column and fixed for the run, form a field
cohort; the other envs are unchanged. Inside the cohort, by env index: surface firm / turf / long (equal thirds) and grip
dry / wet (halves).
  surface (startup): wheel contact solref and rolling friction: firm (0.02, 1) / 0.01 (the MJCF), turf (0.04, 1.5) /
          0.015, long (0.04, 1.5) / 0.02 (the evaluator's grass battery v2, eval_critic/run_grass_battery.py). The wheel
          geoms carry contact priority, so their values decide the wheel-ground contact.
  grip (every reset, after the run-wide foot_friction): wheel sliding friction dry U[0.5, 0.8], wet U[0.3, 0.55].
extras["r10_turf"] [N] = 1 on the turf / long cohort envs (trainer-only metadata for the r10 teacher rows; no network
input changes). Logged (Curriculum/r2_stats/r10_*): per surface class the moving cohort steps, the share of them with a
same-side wheel centre distance under 0.20 m (wheel diameter 0.172), the mean of the per-step minimum distance, and the
terminated share of finished episodes, and the share of them with a front knee extending faster than 12.15 rad/s (the
calf no-load speed: zero braking torque under the flipped law; plan 33 forensics: 99 % of turf near-contacts follow it).
Round 2 (33, Codex): optional front-knee overspeed penalty on the TURF / LONG cohort envs only, XT_R10_W_KNEE x sum over
FL / FR calf of ((extension speed - XT_R10_KNEE_V0) / 2)_+^2, V0 = 12 rad/s (offline on r9tb: fires before 99 % of turf
near-contacts, on 19 % of clean turf strides, 3.6 % of firm, 0 % of flat-gate dash strides; 10 rad/s fired on 75 % of
clean turf strides); 0 = off (the control arm).
"""

from __future__ import annotations

import os

import torch
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.envs.mdp.dr.geom import geom_friction
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import phase4_r6_env_cfg as r6
from .phase4_arm20a_env_cfg import WHEELS, _wheel_ids
from .phase4_r7_env_cfg import r7_env_cfg, r7t_runner_cfg

SHARE = float(os.environ.get("XT_R10_SHARE", "0.25"))
SURF = (("firm", (0.02, 1.0), 0.01), ("turf", (0.04, 1.5), 0.015), ("long", (0.04, 1.5), 0.02))
GRIP = ((0.5, 0.8), (0.3, 0.55))                         # dry, wet
_WHEEL_CFG = SceneEntityCfg("robot", geom_names=WHEELS)
W_KNEE = float(os.environ.get("XT_R10_W_KNEE", "0"))
KNEE_V0 = float(os.environ.get("XT_R10_KNEE_V0", "12.0"))
KNEE_NL = 12.15                                            # calf no-load speed, measured curve (joint side, rad/s)


def _front_calf_vel(env):
    r = env.scene["robot"]
    ids = env.__dict__.get("_xt_r10_fc")
    if ids is None:
        ids = env._xt_r10_fc = r.find_joints(["FL_calf_joint", "FR_calf_joint"], preserve_order=True)[0]
    return r.data.joint_vel[:, ids]                        # + = extension (knee straightens)


def _r10_knee_over(env):
    """Penalty term (weight -XT_R10_W_KNEE): sum over the front calves of ((extension speed - V0) / 2)_+^2, turf / long
    cohort envs only."""
    _, surf, _ = _cohort(env)
    v = (((_front_calf_vel(env) - KNEE_V0) / 2.0).clamp(min=0.0, max=5.0) ** 2).sum(dim=1)
    return torch.where(surf >= 1, v, torch.zeros_like(v))


def _cohort(env):
    """(ids [K] of the cohort envs, surface class [N] in {-1, 0, 1, 2}, grip class [N] in {-1, 0, 1}); fixed for the run."""
    c = env.__dict__.get("_xt_r10")
    if c is None:
        names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
        flat = (env.scene.terrain.terrain_types.to(env.device) == names.index("flat")).nonzero().squeeze(1)
        k = min(int(round(SHARE * env.num_envs)), int(flat.numel()))
        ids = flat[torch.randperm(flat.numel(), generator=torch.Generator().manual_seed(10))[:k].to(env.device)].sort().values
        surf = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        grip = torch.full_like(surf, -1)
        j = torch.arange(k, device=env.device)
        surf[ids] = j % 3
        grip[ids] = (j // 3) % 2
        c = env._xt_r10 = (ids, surf, grip)
    return c


@requires_model_fields("geom_solref", "geom_friction")
def _r10_surface(env, env_ids):
    """Startup: wheel solref and rolling friction of the cohort envs by surface class."""
    ids, surf, _ = _cohort(env)
    for s, (_, (tc, dr), roll) in enumerate(SURF):
        e = ids[surf[ids] == s]
        if e.numel():
            _randomize_model_field(env, e, "geom_solref", entity_type="geom", ranges={0: (tc, tc), 1: (dr, dr)},
                                   asset_cfg=_WHEEL_CFG, operation="abs", axes=[0, 1])
            geom_friction(env, e, ranges=(roll, roll), asset_cfg=_WHEEL_CFG, operation="abs", axes=[2])


def _r10_grip(env, env_ids):
    """Reset: wheel sliding friction of the resetting cohort envs, dry U[0.5, 0.8] / wet U[0.3, 0.55], same on all wheels."""
    _, _, grip = _cohort(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    for g, rng in enumerate(GRIP):
        e = env_ids[grip[env_ids] == g]
        if e.numel():
            geom_friction(env, e, ranges=rng, asset_cfg=_WHEEL_CFG, operation="abs", shared_random=True)


def _r10_logs(env):
    """Every policy step (termination slot, terminates nothing): extras flag and cohort contact statistics."""
    ids, surf, _ = _cohort(env)
    turf = surf >= 1
    env.extras["r10_turf"] = turf.float()
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]
    d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), 1).amin(1)   # WHEELS = FL RL FR RR
    cx = env.command_manager.get_command("twist")[:, 0]
    mv = cx > 3.0
    over = (_front_calf_vel(env) > KNEE_NL).any(dim=1)
    acc = env.__dict__.setdefault("_xt_r10_acc", torch.zeros(3, 4, device=env.device))
    for s in range(3):
        m = mv & (surf == s)
        acc[s] += torch.stack((m.float().sum(), (m & (d < 0.20)).float().sum(), torch.where(m, d, 0.0).sum(),
                               (m & over).float().sum()))
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _r10_stats(env, env_ids):
    out = r6._r6_stats(env, env_ids)
    acc = env.__dict__.get("_xt_r10_acc")
    if acc is not None:
        for s, (name, _, _) in enumerate(SURF):
            n = float(acc[s, 0])
            out[f"r10_{name}_steps"] = n
            if n > 0:
                out[f"r10_{name}_gap_lt20_frac"] = float(acc[s, 1]) / n
                out[f"r10_{name}_gap_min_mean"] = float(acc[s, 2]) / n
                out[f"r10_{name}_knee_over_frac"] = float(acc[s, 3]) / n
        acc.zero_()
    if env_ids is not None and env_ids.numel():
        _, surf, _ = _cohort(env)
        term = env.termination_manager.terminated
        for s, (name, _, _) in enumerate(SURF):
            e = env_ids[surf[env_ids] == s]
            if e.numel():
                out[f"r10_{name}_term_frac"] = float(term[e].float().mean())
    return out


def r10_env_cfg(play: bool = False):
    cfg = r7_env_cfg(play)
    if play:
        return cfg
    cfg.events["r10_surface"] = EventTermCfg(func=_r10_surface, mode="startup", params={})
    cfg.events["r10_grip"] = EventTermCfg(func=_r10_grip, mode="reset", params={})
    cfg.terminations["r10_logs"] = TerminationTermCfg(func=_r10_logs)
    cfg.curriculum.pop("r2_stats", None)
    cfg.curriculum["r2_stats"] = CurriculumTermCfg(func=_r10_stats)
    if W_KNEE > 0:
        cfg.rewards["r10_knee_over"] = RewardTermCfg(func=_r10_knee_over, weight=-W_KNEE)
    return cfg


def r10_runner_cfg():
    cfg = r7t_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r10_bc:R10BCPPO"
    cfg.run_name = "r10"
    return cfg
