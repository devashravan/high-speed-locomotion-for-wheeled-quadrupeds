"""dhav1w ``highspeed_stride3_gait_sprint10_speedx`` envs (SpeedX): the speed
specialist for 8.5 m/s. Speed6's world (no lanes, no anchor), with the reward
terms that work against top speed removed and the thigh's PD damping lowered.
Warm start Speed6 ``model_1000`` (Tall: the same checkpoint moved with
``scripts/mjlab/shift_default_pose.py --to tall``).

Registered as
``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10SpeedX-Dhav1w-Phase3``,
``...SpeedXKd1-...`` and ``...SpeedXTall-...``
(``highspeed_stride3_gait_sprint10_speedx_rl_cfg.py``). Reasons: project doc
``claude/logic-audit-17nov.md``, section B.

D. DROP SPEED-HOSTILE TERMS.
   * ``leg_saturation`` (-0.3): charged torque saturation while cruising; the
     swing thigh has to saturate to go faster.
   * ``energy_eff_run`` (+0.5): paid low CoT at speed; the gait is power-bound
     (820-890 W of leg power on every checkpoint since Speed3).
   * ``front_touchdown_ahead`` (-5.0), ``front_stance_pitch_up`` (-0.5): aimed at
     a cause the 16 Nov diagnosis rejected (§48; Speed6 moved neither).
K. THIGH kd 1.0 -> 0.5 (hip and calf unchanged). The stance lasts < 2 policy
   steps, so the leg PD is the stance controller; at 10-13 rad/s the thigh's
   damping puts 10-13 N.m against the sweep whenever the PD is not saturated.
   Damping ratio with kp 40 and ~0.18 kg.m2 about the hip: 0.19 -> 0.09
   (more ringing in swing). Judge item 4 allows it; xTerra has only tested
   40 / 1.0 on hardware, so this is a declared ablation. ``deploy.yaml``
   carries the new gain (the writer reads it per joint). ``Kd1`` keeps 1.0:
   the reward change alone.
T. TALL: Sprint9's ``TALL_POSE`` on top of D + K, nominal height, spawn height
   and ``stance_leg_height`` moved as in the Speed6Tall probe.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride3_gait_sprint10_speed6_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg
from .highspeed_stride3_gait_sprint10_structure_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg

# D
_DROP = ("leg_saturation", "energy_eff_run", "front_touchdown_ahead", "front_stance_pitch_up")
# K
_HIP_THIGH_EXPR = (".*_hip_joint", ".*_thigh_joint")
THIGH_KD = 0.5
_KD0 = 1.0


def _drop_speed_hostile(cfg: ManagerBasedRlEnvCfg) -> None:
    for name in _DROP:
        assert name in cfg.rewards, (name, sorted(cfg.rewards))
        del cfg.rewards[name]


def _set_thigh_kd(cfg: ManagerBasedRlEnvCfg, kd: float) -> None:
    """Split the shared hip / thigh actuator into two and give the thigh ``kd``."""
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts, n = [], 0
    for a in art.actuators:
        if tuple(a.target_names_expr) == _HIP_THIGH_EXPR:
            assert a.damping == _KD0, a.damping
            acts.append(dataclasses.replace(a, target_names_expr=(".*_hip_joint",)))
            acts.append(dataclasses.replace(a, target_names_expr=(".*_thigh_joint",), damping=kd))
            n += 1
        else:
            acts.append(a)
    assert n == 1, [x.target_names_expr for x in art.actuators]
    # New objects: the parent chain can share an articulation between cfgs.
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=tuple(acts)))


def dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg(play: bool = False, thigh_kd: float = THIGH_KD,
                                                          tall: bool = False) -> ManagerBasedRlEnvCfg:
    if tall:
        cfg = dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg(play=play)
    else:
        cfg = dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=play)
    if thigh_kd != _KD0:
        _set_thigh_kd(cfg, thigh_kd)
    _drop_speed_hostile(cfg)
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_speedx_kd1_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg(play=play, thigh_kd=_KD0)


def dhav1w_highspeed_stride3_gait_sprint10_speedx_tall_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_highspeed_stride3_gait_sprint10_speedx_env_cfg(play=play, tall=True)
