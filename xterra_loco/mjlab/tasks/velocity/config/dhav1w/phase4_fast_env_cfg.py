"""dhav1w ``phase4_fast`` envs: the speed recipe agreed by Claude and Codex overnight (23 Nov,
``D:/inter iit/own-fast/CODEX_ROUND11.md``, ``D:/inter iit/collab/12_claude_round12_impl.md``).

Base: ``Phase4-MPen`` (Track2 + both leg motor laws + derating + exact 10 kg cases; limb contacts are
a per-step penalty, falls and trunk-ground contact terminate). On top, the reward terms Codex's audit
found working against speed are corrected:
- dashes: half of the flat starts dash (Track2: a quarter), at the stage's range, independent of the cap;
- ``wheel_brake`` (rim speed from the wheel joint alone: charges false skid while the leg sweeps) is
  replaced by ``wheel_brake_abs_spin`` (rim = wheel + thigh + calf spin) at -0.001;
- ``ground_reaction_force_moving`` -2e-5 -> -5e-6 (it taxed every loaded wheel above 400 N);
- ``base_height`` speed relaxation 0.5 -> 0.9 and ``joint_torques`` x0.2 (Codex: x0.2 of the height and
  torque-magnitude costs at speed);
- added: ``motor_operating_region`` -0.5 (Shin et al. 2023, Hound: stay inside the torque-speed envelope
  of the env's current leg law) and one-sided ``touchdown_rim_match`` -1 (teammate's Speed6 term: the
  rim must not be slower than the ground at touchdown).
Stages: ``Fast`` 5.0-5.75 m/s dashes, ``FastV65`` 5.5-6.5, ``FastV70`` 6.0-7.0, ``FastV75`` 6.5-7.5, promoted
by hand from evaluator results (Margolis et al. 2022's principle: widen the command range only where
the policy already tracks).
"""

import math

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.events import reset_root_state_uniform
from mjlab.managers.reward_manager import RewardTermCfg

from .phase4_motor_env_cfg import _motor_env_cfg, _runner

FAST_STAGES = {"": (5.0, 5.75), "V65": (5.5, 6.5), "V70": (6.0, 7.0), "V75": (6.5, 7.5)}
DASH_FRAC = 0.5
LATE_DASH_FRAC = 0.75
ACTOR_FREEZE = 50
MIXED_FINISH_FRAC = 0.20
"""Share of flat-column resets aimed so that a straight run reaches the random_rough column
(+y neighbour, 12 m from the flat tile centre) after ~90 m: the PS sprint's uneven finish."""
_MIXED_FINISH_YAW = math.asin(12.0 / 90.0)
MIXED_FINISH_STAGES = ("V70", "V75")
LATE_DESIRED_KL = 0.0075   # Codex round 16: V70 / V75 (resumed stages), was 0.01


def _reset_mixed_finish(env, env_ids, pose_range, velocity_range):
    """``reset_root_state_uniform``, except that MIXED_FINISH_FRAC of the robots spawned on the flat
    column (terrain type 0; curriculum generator = one column per sub-terrain, random_rough is
    column 1 at +y) start at y = tile centre, heading +-x tilted 7.7 deg toward +y (Codex round 16).
    Robots in the -x half head +x, the others -x, so the 90 m stays on the grid."""
    flat = env.scene.terrain.terrain_types[env_ids] == 0
    aimed = flat & (torch.rand(env_ids.shape, device=env.device) < MIXED_FINISH_FRAC)
    east = env.scene.env_origins[env_ids, 0] < 0
    for mask, yaw in ((~aimed, None), (aimed & east, _MIXED_FINISH_YAW),
                      (aimed & ~east, math.pi - _MIXED_FINISH_YAW)):
        ids = env_ids[mask]
        if ids.numel():
            pose = pose_range if yaw is None else dict(pose_range, y=(0.0, 0.0), yaw=(yaw, yaw))
            reset_root_state_uniform(env, ids, pose, velocity_range)


def _speed_terms():
    """The ported reward functions, or None while they are not available yet."""
    from xterra_loco.mjlab.tasks.velocity.mdp import speed_rewards as sr   # fail loudly (Codex round 13)
    return sr


def _fast_env_cfg(play: bool, dash: tuple[float, float]) -> ManagerBasedRlEnvCfg:
    cfg = _motor_env_cfg(play, pen=True, dash=None if play else dash)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    # V70 / V75: 0.75 of flat starts dash (Claude 06:25: at 0.5 only ~20 % of the fleet dashes and
    # FastV65 raised the fleet reward while BOTH donors' dash speed stayed flat or fell).
    late = dash in tuple(FAST_STAGES[s] for s in MIXED_FINISH_STAGES)
    tw.rel_dash_envs = LATE_DASH_FRAC if late else DASH_FRAC
    tw.dash_cap_band = 0.0
    tw.dash_range = dash
    if dash in tuple(FAST_STAGES[s] for s in MIXED_FINISH_STAGES):
        assert cfg.events["reset_base"].func is reset_root_state_uniform, cfg.events["reset_base"].func
        cfg.events["reset_base"].func = _reset_mixed_finish

    R = cfg.rewards
    R["ground_reaction_force_moving"].weight = -5e-6
    bh = R["base_height"]
    bh.params = {**bh.params, "_relax": 0.9}
    R["joint_torques"].weight = R["joint_torques"].weight * 0.2

    sr = _speed_terms()
    brake = R.pop("wheel_brake")
    if sr is not None:
        p = dict(brake.params)
        R["wheel_brake"] = RewardTermCfg(func=sr.wheel_brake_abs_spin, weight=-0.001, params=p)
        R["motor_operating_region"] = RewardTermCfg(func=sr.motor_operating_region, weight=-0.5,
                                                    params=dict(sr.MOR_PARAMS))
        R["touchdown_rim_match"] = RewardTermCfg(func=sr.touchdown_rim_match, weight=-1.0,
                                                 params=dict(sr.RIM_MATCH_PARAMS))
    return cfg


def phase4_fast_tasks():
    out = []
    for stage, dash in FAST_STAGES.items():
        suffix = f"Fast{stage}"

        def env_fn(play: bool = False, _dash=dash):
            return _fast_env_cfg(play, _dash)

        def rl_fn(_s=suffix):
            cfg = _runner(f"phase4_{_s.lower()}")
            cfg.max_iterations = 400
            # Warm-start protection (all earlier warm starts of this lineage lost the gait in the first
            # ~5-15 updates): critic-only updates first, then small steps (Codex's Phase 5 values).
            # Freeze only where a stage starts from a DIFFERENT task's checkpoint (warm start); later
            # stages resume the same reward set, whose critic is already fitted.
            cfg.algorithm.actor_freeze_updates = ACTOR_FREEZE if _s == "Fast" else 0
            cfg.algorithm.learning_rate = 1e-4
            # 0.005 drove the adaptive rate to its 1e-5 floor within 5 updates of the thaw (192 envs give
            # noisy KL estimates); the lineage's usual 0.01 with twice the rollout per update instead.
            cfg.algorithm.desired_kl = LATE_DESIRED_KL if _s in ("FastV70", "FastV75") else 0.01
            cfg.num_steps_per_env = 48
            return cfg

        out.append((suffix, env_fn, rl_fn))

    # FastV70R (Claude 06:40): V70 + dashes also start on the obstacles column (5-12 cm). The battery's
    # steps_fast (5-10 cm steps at the cap) shows a same-side wheel clash at speed and training never
    # commanded a dash over obstacles (that column's target cap, 1.5-4 m/s, still sets the reward
    # target there: the policy may slow down on obstacles, which the PS grades as fine). Reward set
    # unchanged, so a V70 checkpoint resumes with its fitted critic.
    def env_fn_r(play: bool = False):
        cfg = _fast_env_cfg(play, FAST_STAGES["V70"])
        if not play:
            cfg.commands["twist"].dash_terrains = ("flat", "obstacles")
        return cfg

    def rl_fn_r():
        return out[[s for s, _, _ in out].index("FastV70")][2]()   # same runner settings as V70

    out.append(("FastV70R", env_fn_r, rl_fn_r))

    # FastV70S (Claude 07:10): V70 + directional_progress weight x2 (the only term that pays speed, capped
    # at 1.05 x command). Every Fast stage left dash speed flat or lower while the fleet reward rose: the
    # optimum sits where ~20 penalty terms balance a weight-1 speed income. A reward change: resume at
    # lr 1e-5; the critic's under-estimate of fast states biases advantages toward speed (wanted).
    def env_fn_s(play: bool = False):
        cfg = _fast_env_cfg(play, FAST_STAGES["V70"])
        if not play:
            cfg.rewards["directional_progress"].weight = 2.0 * cfg.rewards["directional_progress"].weight
        return cfg

    out.append(("FastV70S", env_fn_s, rl_fn_r))
    return out
