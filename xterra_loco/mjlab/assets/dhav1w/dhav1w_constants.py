"""xTerra DHAV-1W (wheeled) robot constants and configuration for MJLab.

DHAV 1.3 body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the gear-10 actuator (measured torque-speed
curve, 38.71 N.m plateau), plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from xterra_loco.mjlab.actuator import QuadraticDcMotorActuatorCfg, quadratic_zero_speed

DHAV1W_XML: Path = Path(__file__).parent / "xmls" / "dhav1w.xml"
assert DHAV1W_XML.exists(), f"DHAV1W XML not found at {DHAV1W_XML}"


def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(DHAV1W_XML))


GEAR_RATIO = 10.0
KNEE_REDUCTION = 2.0

# Leg actuator torque-speed curve, measured by xTerra (torque sensor, all 12
# units, P50 fit, motoring side only), JOINT-side for the hip and thigh:
#     tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s
# Plateau 38.71 N m up to 9.94 rad/s, zero torque at 24.33 rad/s. The knee
# (2:1 after the actuator) has 2x the torque at half the speed:
#     tau_knee(w) = 2 tau(2 w).
# Braking follows the same curve flipped about the speed axis (xTerra's
# instruction, 2026-11-30; QuadraticDcMotorActuator).
LEG_TVS_COEFFS = (53.34, 0.9759, 0.04997)
LEG_TVS_PLATEAU = 38.71

STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0
EFFORT_HIP = LEG_TVS_PLATEAU
HIP_TVS_COEFFS = LEG_TVS_COEFFS
HIP_NO_LOAD_SPEED = quadratic_zero_speed(*HIP_TVS_COEFFS)  # 24.335

STIFFNESS_KNEE = 40.0
DAMPING_KNEE = 1.0
EFFORT_KNEE = EFFORT_HIP * KNEE_REDUCTION
KNEE_TVS_COEFFS = (
    LEG_TVS_COEFFS[0] * KNEE_REDUCTION,
    LEG_TVS_COEFFS[1] * KNEE_REDUCTION**2,
    LEG_TVS_COEFFS[2] * KNEE_REDUCTION**3,
)
KNEE_NO_LOAD_SPEED = quadratic_zero_speed(*KNEE_TVS_COEFFS)  # 12.167

ARMATURE_LEG = 0.013841
ARMATURE_WHEEL = 0.01

WHEEL_DAMPING = 0.5
EFFORT_WHEEL = 14.0
WHEEL_SATURATION_EFFORT = EFFORT_WHEEL

# Both wheel speeds are operator spec, hence literals:
#   WHEEL_NO_LOAD_SPEED -- zero-torque intercept, carried by `velocity_limit` /
#     the action clip / deploy.yaml. Not reachable.
#   WHEEL_MAX_SPEED -- the speed the wheel actually reaches; sets the forward
#     ceiling (x DHAV1W_WHEEL_RADIUS 0.086 m = 3.44 m/s).
WHEEL_NO_LOAD_SPEED = 45.0
WHEEL_MAX_SPEED = 40.0
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 45 only 14*(1 - 40/45) = 1.5556 N.m is left at 40 rad/s, so losses
# must stay under that; the result is 0.0339.
# MUST MATCH `damping` on the `wheel` joint class in xmls/dhav1w.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    WHEEL_SATURATION_EFFORT * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

DHAV1W_HIP_ACTUATOR_CFG = QuadraticDcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    torque_speed_coeffs=HIP_TVS_COEFFS,
    armature=ARMATURE_LEG,
)
DHAV1W_KNEE_ACTUATOR_CFG = QuadraticDcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    torque_speed_coeffs=KNEE_TVS_COEFFS,
    armature=ARMATURE_LEG,
)
DHAV1W_WHEEL_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_wheel_joint",),
    stiffness=0.0,
    damping=WHEEL_DAMPING,
    effort_limit=EFFORT_WHEEL,
    saturation_effort=WHEEL_SATURATION_EFFORT,
    velocity_limit=WHEEL_NO_LOAD_SPEED,
    armature=ARMATURE_WHEEL,
)

DHAV1W_HIP_DELAYED_CFG = QuadraticDcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    torque_speed_coeffs=HIP_TVS_COEFFS,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)
DHAV1W_KNEE_DELAYED_CFG = QuadraticDcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    torque_speed_coeffs=KNEE_TVS_COEFFS,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.45),
    joint_pos={
        # Hip abduction 0.0: a commanded wide stance that ground friction
        # blocks shows up as static hip torque. Stance height is then
        # 0.44049 m (FK on the compiled model, all four wheels grounded).
        "FL_hip_joint": 0.0,
        "FR_hip_joint": 0.0,
        "RL_hip_joint": 0.0,
        "RR_hip_joint": 0.0,
        "FL_thigh_joint": 0.65,
        "FR_thigh_joint": 0.65,
        "RL_thigh_joint": 0.87,
        "RR_thigh_joint": 0.87,
        "FL_calf_joint": -1.44,
        "FR_calf_joint": -1.44,
        "RL_calf_joint": -1.37528,
        "RR_calf_joint": -1.37528,
        ".*_wheel_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)

_wheel_regex = "^[FR][LR]_wheel_collision$"

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_wheel_regex: 3, ".*_collision": 1},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: (0.6,)},
    solimp={_wheel_regex: (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=0,
)

# The evaluator's contact, copied from the MJCF it loads (xmls/dhav1w.xml):
# condim-6 wheels (sliding 0.8, torsional 0.02, rolling 0.01 m friction,
# solimp width 0.001), condim-3 body geoms, self-collision on. FULL_COLLISION
# (xTerra's starter code) has condim-3 wheels with no rolling resistance, so a
# policy trained on it meets ~12 % of body weight in rolling drag only when
# scored (model_9799: 5.79 m/s on FULL_COLLISION, 4.65 m/s in the evaluator).
# FULL_COLLISION stays as it was so older tasks and checkpoints are unchanged.
EVAL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_wheel_regex: 6, ".*_collision": 3},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: (0.8, 0.02, 0.01)},
    solimp={_wheel_regex: (0.9, 0.95, 0.001)},
    contype=1,
    conaffinity=1,
)

DHAV1W_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_ACTUATOR_CFG,
        DHAV1W_KNEE_ACTUATOR_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

DHAV1W_ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        DHAV1W_HIP_DELAYED_CFG,
        DHAV1W_KNEE_DELAYED_CFG,
        DHAV1W_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_dhav1w_robot_cfg(delayed: bool = False, eval_contact: bool = False) -> EntityCfg:
    """``eval_contact``: the evaluator's contact (EVAL_COLLISION) instead of FULL_COLLISION."""
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(EVAL_COLLISION if eval_contact else FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=DHAV1W_ARTICULATION_DELAYED if delayed else DHAV1W_ARTICULATION,
    )


DHAV1W_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}

DHAV1W_WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

DHAV1W_WHEEL_VEL_LIMIT = WHEEL_NO_LOAD_SPEED

DHAV1W_WHEEL_RADIUS = 0.086

# Lateral distance from the trunk centre to each wheel centre in the INIT_STATE
# stance (FK on xmls/dhav1w.xml: wheels at y = +-0.19762 m). Used as the
# skid-steer half track of the wheel feed-forward (rl/wheel_ff_vpies.py).
DHAV1W_WHEEL_HALF_TRACK = 0.1976

# Total robot mass (kg, compiled xmls/dhav1w.xml), no payload. Used to size the
# rolling resistance in the wheel feed-forward (rl/wheel_ff_vpies.py).
DHAV1W_MASS = 22.914


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_dhav1w_robot_cfg())
    viewer.launch(robot.spec.compile())
