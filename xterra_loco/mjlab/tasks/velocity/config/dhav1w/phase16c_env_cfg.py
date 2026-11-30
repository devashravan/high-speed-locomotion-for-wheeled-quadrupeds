"""dhav1w ``phase16c`` env: p16b_2700 continued -- WALK with the legs at low speed, roll only to gain
speed. See ``docs/phase16c.md``, ``mdp/phase16c.py`` and ``rl/phase16c_model.py``.

Built on the Phase16b env (wheel cap 38 rad/s, posture, yaw lane, 5 m/s ceiling), so p16b_2700's
network, terrains and speed grid carry over. Changes:

1. The policy caps its wheel targets by the commanded speed (3 rad/s up to 2 m/s -> 38 rad/s at
   3.5 m/s), blended in over 800 iterations (``WalkPPO``); ``wheel_walk_excess`` prices measured
   wheel speed above that cap, so the robot cannot coast.
2. The trot reference's wheel share follows the cap: real walking strides at 1-2 m/s; lift 5 cm;
   gait terms on from 0.3 m/s (or 0.3 rad/s of turning).
3. Foot air time paid from 0.3 m/s, weight 2; contact clock weight 1.5.
4. A 25 % low-speed lane (0.3-2.5 m/s) so walking is trained, not only sprinting.
5. Speed ceiling 6.5 m/s on EVERY terrain (Phase16b: 5.0 flat, 4.5 elsewhere); deploy lin_vel_x 6.5.
   Stability is guarded by the per-tile speed exam: a tile's ceiling rises only while robots on it
   pass without falls, so rough tiles climb toward 6.5 only as fast as they stay stable. Above
   ~3.3 m/s the speed has to come from the legs (wheels capped at 38 rad/s).
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16c as p16c

from .phase10_env_cfg import WHEELS
from .phase16b_env_cfg import dhav1w_phase16b_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


VX_MAX_16C = 6.5            # m/s, every terrain (deploy lin_vel_x)


def dhav1w_phase16c_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16b_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    wheels = SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)
    ramp = _f("XT16C_WALK_RAMP", p16c.WALK_RAMP_ITERS)
    v_on, v_full = _f("XT16C_GAIT_V0", 0.3), _f("XT16C_GAIT_V1", 0.6)

    # 1. no coasting above the walking cap
    R["wheel_walk_excess"] = RewardTermCfg(
        func=p16c.wheel_walk_excess, weight=_f("XT16C_WALK_W", -1.0),
        params={"wheel_cfg": wheels, "command_name": "twist", "margin": 2.0, "scale": 4.0, "ramp_iters": ramp})

    # 2. walking-stride reference, gait on from 0.3
    R["gait_imitation"] = RewardTermCfg(
        func=p16c.gait_imitation16c, weight=_f("XT16C_IMIT_W", 1.5),
        params={"ref_command": "twist_ref", "clock_command": "twist", "motion_command": "twist_target",
                "v_on": v_on, "v_full": v_full, "lift_min": _f("XT16C_LIFT", 0.05), "ramp_iters": ramp})
    if "gait_clock_contact" in R:
        R["gait_clock_contact"].weight = _f("XT16C_CLOCK_W", 1.5)
        R["gait_clock_contact"].params = {**R["gait_clock_contact"].params, "v_on": v_on, "v_full": v_full}
    for name, t in R.items():                      # Phase16b's motion-gated penalty relaxations
        if t.func.__name__ == "motion_relaxed":
            t.params = {**t.params, "v_on": v_on, "v_full": max(t.params.get("v_full", 1.0) - 0.4, v_full)}

    # 3. foot air time from 0.3 m/s
    if "wheel_air_time" in R:
        R["wheel_air_time"].weight = _f("XT16C_AIR_W", 2.0)
        R["wheel_air_time"].params = {**R["wheel_air_time"].params, "v0": 0.3, "v1": 0.6}

    # 4. walking speeds are trained
    tw = cfg.commands["twist"]
    if not play:
        tw.rel_lowspeed_envs = _f("XT16C_LOWSPEED", 0.25)
        tw.lowspeed_range = (0.3, 2.5)

    # 5. 6.5 m/s ceiling on every terrain (the per-tile exam still decides how far each tile goes)
    vx_max = _f("XT16C_VX_MAX", VX_MAX_16C)
    if not play:
        tw.stick_max = vx_max + 0.5
        speed = cfg.curriculum["speed_levels"]
        speed.params = {**speed.params, "x_max_by_terrain": {"*": vx_max}}
    return cfg
