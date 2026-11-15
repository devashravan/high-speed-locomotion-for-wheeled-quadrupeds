"""dhav1w ``highspeed_stride3_gait_sprint10_speed6`` with ONE structural change:
two speed probes that test where the 7.6-7.8 m/s plateau comes from. Both
warm-start from Speed6 ``model_1000`` and keep Speed6's world and rewards, so
a held-speed change is the structural change's doing.

Registered as
``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6Knee70-Dhav1w-Phase3`` and
``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed6Tall-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_structure_rl_cfg.py``).
Reasons: repo ``docs/doc.md`` section 50, project doc
``claude/speed-plateau-diagnosis-and-reforms.md``.

K. KNEE70 (question: is the stance limited by the knee's PD?). The stance
   lasts 37 ms, under two policy steps, so the leg PD is the stance
   controller. The knee has the 2:1 reduction (80 N.m) and runs at 98 %
   torque in stance; at kp 40 it sags under the landing load and the leg
   stays at 0.38 m. Calf kp 40 -> 70, kd 1.0 -> 2.0 (same ~0.03 kd/kp
   ratio); hip / thigh and wheels unchanged. Judge item 4 allows it; xTerra
   has only tested 40 / 1.0 on hardware, so a gain from this is a declared
   ablation until xTerra agrees. ``deploy.yaml`` carries the new gains.
T. TALL (question: is the stance limited by leg geometry?). Default pose
   ``TALL_POSE`` of Sprint9 (hip-to-axle 0.355 -> 0.389 m, base 0.4405 ->
   0.4749 m, rear calf 0.19 rad from the -0.94 training stop), nominal
   height and spawn height with it. Warm start from a checkpoint moved with
   ``scripts/mjlab/shift_default_pose.py --to tall`` (same joint targets on
   the same state, so iteration 0 is S6 1000's policy). Sprint9 Tall stalled
   with the full worst-case world switched on at once; here it is Speed6's
   world. Judge items 3 / 8 allow it; the README start is in ``INIT_STATE``
   (the policy lurches into its stance at the start: check the launch).
   ``stance_leg_height`` 0.36-0.41 -> 0.38-0.42 m: the old ramp is already
   paid at the tall default (0.389 m); 0.42 m stays inside the calf stop
   (0.428 m).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride3_gait_sprint9_env_cfg import TALL_NOMINAL_HEIGHT, TALL_POSE, _TALL_SPAWN_Z
from .highspeed_stride3_gait_sprint10_speed6_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg

# T
_TALL_LEG_H0, _TALL_LEG_H1 = 0.38, 0.42
# K
KNEE_KP, KNEE_KD = 70.0, 2.0
_KP0, _KD0 = 40.0, 1.0


def dhav1w_highspeed_stride3_gait_sprint10_speed6_knee70_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts, n = [], 0
    for a in art.actuators:
        if a.target_names_expr == (".*_calf_joint",):
            assert (a.stiffness, a.damping) == (_KP0, _KD0), (a.stiffness, a.damping)
            a = dataclasses.replace(a, stiffness=KNEE_KP, damping=KNEE_KD)
            n += 1
        acts.append(a)
    assert n == 1, [x.target_names_expr for x in art.actuators]
    # New objects: the parent chain can share an articulation between cfgs.
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=tuple(acts)))
    return cfg


def dhav1w_highspeed_stride3_gait_sprint10_speed6_tall_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    jp = dict(robot.init_state.joint_pos)
    for leg, (thigh, calf) in TALL_POSE.items():
        assert f"{leg}_thigh_joint" in jp and f"{leg}_calf_joint" in jp, sorted(jp)
        jp[f"{leg}_thigh_joint"] = thigh
        jp[f"{leg}_calf_joint"] = calf
    pos = (robot.init_state.pos[0], robot.init_state.pos[1], _TALL_SPAWN_Z)
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, init_state=dataclasses.replace(robot.init_state, joint_pos=jp, pos=pos))
    pose = cfg.commands["base_pose"]
    assert abs(pose.default_height - 0.44049) < 1e-4, pose.default_height
    pose.default_height = TALL_NOMINAL_HEIGHT
    h = cfg.rewards["stance_leg_height"]
    assert (h.params["h0"], h.params["h1"]) == (0.36, 0.41), h.params
    h.params = {**h.params, "h0": _TALL_LEG_H0, "h1": _TALL_LEG_H1}
    return cfg
