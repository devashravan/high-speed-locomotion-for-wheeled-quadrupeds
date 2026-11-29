"""dhav1w ``phase4_polish``: one short polish of Stab2-250 on the FastV65 speed env (Codex round 37, chosen by
the team lead on 23 Nov; ``D:/inter iit/collab/CODEX_ROUND37.md``, ``37_claude_ramp_results.md``).

Why. xTerra's review meet (``collab/XTERRA_REVIEW_MEET.md``) ranks a deployability gate before speed. The
rubric audit of Stab2-250 (``collab/tools/deploy_audit.py``, measured leg law) found:
- a leg-joint acceleration spike of 132 / 185 / 240 rad/s^2 in the first 0.5 s after a stepped 2 / 4 / 6 m/s
  command (the teammate's Robust3: 26 / 27 / 322); a 1 s command ramp alone brings it to 6 / 46 / 82;
- a 12-14 deg nose-down dip while launching (16 deg with 10 kg 7 cm forward), the same with or without a ramp;
- with 10 kg 7 cm forward and the command ramped over 1 s, a fall on 3 of 3 seeds: the robot rolls to 2.8 m/s
  and only then starts its standing-start launch move. Training dashes always start standing with a step;
- 8.8 deg of heading drift in a 0.5 m/s strafe.
Every fine-tune of this lineage on the Stab envs lost the sprint after ~100 updates (Stab5, 6, 7); FastV65 is
the only env where it gained speed. So: FastV65 unchanged (dashes on half of the flat resets, goal 5.5-6.5 m/s,
both leg laws 50 / 50, exact 10 kg cases on 10 % of resets), plus
1. LAUNCH PROFILES: dashes split 50 / 25 / 25 into the usual step, a 1 s standing ramp, and a rolling launch
   (0.5 s to 3 m/s, 1 s hold, 1 s ramp to the goal). The policy observes the shaped command; the rewards
   score it (``commands.dash_profile_value``).
2. LAUNCH COHORT: 25 % of the ramped and rolling launches carry exactly 10 kg with the whole-robot COM at
   (0, 0, +14 cm) or (+7, 0, +14 cm) (``polish_rewards.launch_cohort``).
3. Three bounded penalties: ``onset_leg_accel`` -0.04, ``launch_nose_down`` -0.10, ``strafe_heading_error``
   -0.04 (``mdp/polish_rewards.py``).
Runner: 25 critic-only updates, then 50 live at a fixed PPO and estimator rate of 1e-5; 48 steps per env; no
anchor. rsl_rl labels checkpoints by the zero-based iteration (Codex round 38): ``model_25`` / ``model_50`` hold
26 / 51 updates and the final ``model_74`` holds all 75 (25 critic-only + 50 live). Judge ``model_50`` and
``model_74``; keep Stab2-250 if both fail.

Round 38 (code review) fixes folded in: the launch clock counts executed control steps (the first action of a
ramp sees 0 m/s); the resample clock that ``heading_hold`` reads is not touched (the exams use a separate launch
mask); the 1 s averaged-velocity tracking term treats a shaped dash as one segment and averages its target the
same way; launch ticks and their falls stay out of the tile exam; ``onset_leg_accel`` counts the first control
step after a reset; the strafe reference is the heading before the first strafe action.
Round 39 (run ``polish2``; ``polish1`` ran without these): a held ramped / rolling dash keeps the heading-hold
reference through its 4.5 s resamples; the launch clock is an integer tick count; the tile exam judges exposure
and falls by the same tick; pooled launch statistics (``curriculums.launch_stats``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .phase4_fast_env_cfg import FAST_STAGES, _fast_env_cfg
from .phase4_motor_env_cfg import _runner

POLISH_PROFILES = (0.5, 0.25, 0.25)       # step, standing ramp, rolling launch
POLISH_LOADED_FRAC = 0.25
POLISH_ONSET_W = -0.04
POLISH_NOSE_W = -0.10
POLISH_STRAFE_W = -0.04
POLISH_FREEZE = 25
POLISH_ITERATIONS = 75
POLISH_LR = 1e-5


def _polish_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr

    cfg = _fast_env_cfg(play, FAST_STAGES["V65"])
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.dash_profile_probs = POLISH_PROFILES

    events = dict(cfg.events)
    order = list(events)
    i = order.index("payload_full_cases")
    asset = events["payload_full_cases"].params["asset_cfg"]
    new = EventTermCfg(func=pr.launch_cohort, mode="reset",
                       params={"command_name": "twist", "loaded_frac": POLISH_LOADED_FRAC,
                               "cases": pr.LAUNCH_CASES, "asset_cfg": asset})
    cfg.events = {k: events[k] for k in order[: i + 1]} | {"launch_cohort": new} | \
                 {k: events[k] for k in order[i + 1:]}

    R = cfg.rewards
    assert "twist_target" in cfg.commands, sorted(cfg.commands)
    R["onset_leg_accel"] = RewardTermCfg(
        func=pr.onset_leg_accel, weight=POLISH_ONSET_W,
        params={"command_name": "twist", "window_s": 0.5, "min_step": 0.3, "norm": 120.0, "clip": 2.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=pr.LEG_JOINT_NAMES)})
    R["launch_nose_down"] = RewardTermCfg(
        func=pr.launch_nose_down, weight=POLISH_NOSE_W,
        params={"command_name": "twist", "target_name": "twist_target", "free_deg": 5.0, "norm_deg": 10.0,
                "clip": 3.0, "min_step": 0.3, "after_s": 1.0, "lead": 0.3})
    R["strafe_heading_error"] = RewardTermCfg(
        func=pr.strafe_heading_error, weight=POLISH_STRAFE_W,
        params={"command_name": "twist", "norm_deg": 10.0, "clip": 3.0})

    from mjlab.managers import CurriculumTermCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import launch_stats
    cfg.curriculum["launch_stats"] = CurriculumTermCfg(func=launch_stats, params={"command_name": "twist"})
    return cfg


def phase4_polish_tasks():
    def rl_fn():
        cfg = _runner("phase4_polish")
        cfg.max_iterations = POLISH_ITERATIONS
        cfg.save_interval = 25
        cfg.num_steps_per_env = 48
        cfg.algorithm.actor_freeze_updates = POLISH_FREEZE
        cfg.algorithm.schedule = "fixed"
        cfg.algorithm.learning_rate = POLISH_LR
        cfg.algorithm.estimator_learning_rate = POLISH_LR
        cfg.algorithm.anchor_lambda = 0.0
        cfg.algorithm.anchor_lambda_end = 0.0
        return cfg

    return [("Polish", lambda play=False: _polish_env_cfg(play), rl_fn)]
