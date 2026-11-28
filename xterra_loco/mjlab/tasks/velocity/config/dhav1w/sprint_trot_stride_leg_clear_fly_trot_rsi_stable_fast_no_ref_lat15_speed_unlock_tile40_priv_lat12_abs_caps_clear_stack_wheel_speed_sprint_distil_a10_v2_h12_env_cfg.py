"""...SprintDistilA10V2: the DistilA10 env (P4) with the corrections from P4's sweep (DISTIL_PROGRESS.md §7).

P4 (model_12400) reached A10's flat dash (17.21 s) but took A10's failures with it: 73/93 passes against
model_10800's 85, 20 self-collision runs (same-side wheel touches on bars, steps, blocks, 8 cm uneven, 30 ms
latency), leg torque saturation 0.45 of the flat dash (10800: 0.19) and the knee past its no-load speed. On the
env side (the algorithm side is in ``moe_distil_a10_v2_rl_cfg.py``):

1. **A10's region is the ground under the robot** (``distill_route(physical=True)``). P4 routed on the spawn
   column; at 6 m/s a robot leaves its 40 m tile within seconds (``offtile_frac`` 0.5-0.6), so flat-spawned
   robots took A10 labels on the neighbouring rough column.
2. **Over-asked commands on the capped columns** (``terrain_cap_overask_frac`` 0.3): the actor (and both
   teachers, which read the actor's input) sees the uncut command up to the fleet cap while rewards score the
   capped one. Every E case asks for the top speed on rough ground, a state P4 never trained (bars cap 1.0-1.25
   m/s), so it answered with its flat-sprint (A10) gait; now the retention teacher labels those states.
   Risk, from M.8 (PPO alone): over-asking made the blind policy slow down on flat ground too (fleet cap 6.1 ->
   5.2). Here A10's term anchors the flat sprint; watch ``speed_cap_x`` and ``distil/share_A``.
3. **Terrain caps never fall below model_10800's** (``floors``): in P4 the uneven cap fell 4.5 -> 1.0, so the
   rough columns stopped seeing fast commands at all.
4. **Torque margin on every motor**: ``leg_torque_soft_limit`` was thighs and calves only, relaxed to 97 % of
   the curve above 5 m/s and halved above 4.5 m/s; now 85 % of the speed-dependent torque on all 16 motors, at
   every speed (organisers derate motors driven past their limit). Motor scatter draws 0.85-1.05 of the torque,
   so the policy also meets a derated motor. The teachers' labels are clamped into the same 85 % bounds
   (``label_bounds`` group, :func:`...mdp.observations.label_torque_bounds`).
5. **Posture**: rear hips at most 0.03 rad inward (10800: 0.12-0.16), front thighs >= 0.45 rad and rear thighs
   <= 0.95 rad while moving (10800 starts a dash at 0.29 / 0.98 with the base at 0.43 m; A10 0.77 / 0.74, 0.47 m),
   and the moving base-height reward doubled.
6. **Latency**: outside stack episodes the actuator lag is drawn from 1-4 physics steps (5-20 ms, was 1-3); the
   A10 region takes lag <= 3 only, so the retention teacher labels the slower-latency states (P4 failed 30 ms).

Networks, actor observations and ``deploy.yaml`` are unchanged, so ``model_10800`` resumes into it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg,
)

TORQUE_MARGIN = 0.85
"""Share of the speed-dependent motor torque the reward and the teachers' labels stay under."""
TORQUE_MARGIN_WEIGHT = -8.0
MOTOR_TORQUE_SCATTER = (0.85, 1.05)
"""Was (0.92, 1.08): also trains against a motor derated by up to 15 %."""
OVERASK_FRAC = 0.3
TERRAIN_CAP_FLOORS = {
    "random_rough": 4.5, "obstacles": 4.75, "blocks": 2.75, "drop": 5.5, "uneven": 4.5, "bars": 1.0,
}
"""The column caps model_10800's checkpoint restores (TensorBoard, P4 at iteration 10800)."""
DEFAULT_MAX_LAG = 4  # physics steps (5 ms); was 3
REAR_HIP_MAX_INWARD = 0.03
FRONT_THIGH_MIN = 0.45
REAR_THIGH_MAX = 0.95
POSTURE_WEIGHTS = {"rear_hip_inward": -30.0, "front_thigh_low": -20.0, "rear_thigh_high": -20.0}
BASE_HEIGHT_MOVING_WEIGHT = 2.0  # was 1.0


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_h12_env_cfg(play=play)

    # 1. route on the tile under the base
    cfg.observations["distill_route"].terms["route"].params["physical"] = True

    # 4b. torque-safe label bounds (training-only group, like distill_route)
    cfg.observations["label_bounds"] = ObservationGroupCfg(
        terms={"bounds": ObservationTermCfg(func=xo.label_torque_bounds, params={"margin": TORQUE_MARGIN})},
        concatenate_terms=True,
        enable_corruption=False,
    )

    # 2. over-asked commands (training only: play has no curriculum caps)
    if not play:
        cfg.commands["twist"].terrain_cap_overask_frac = OVERASK_FRAC
        cfg.commands["twist"].terrain_cap_overask_margin = None

    # 3. column caps never below model_10800's
    caps = cfg.curriculum.get("terrain_speed_caps")
    if caps is not None:
        caps.params["floors"] = dict(TERRAIN_CAP_FLOORS)

    # 4a. torque margin on all 16 motors, at every speed
    cfg.rewards.pop("leg_torque_soft_limit")
    cfg.rewards["motor_torque_margin"] = RewardTermCfg(
        func=xr.leg_torque_soft_limit,
        weight=TORQUE_MARGIN_WEIGHT,
        params={"soft_limit": TORQUE_MARGIN, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    )
    cfg.events["motor_scatter"].params["torque_range"] = MOTOR_TORQUE_SCATTER

    # 5. posture
    cfg.rewards["rear_hip_inward"] = RewardTermCfg(
        func=xr.hip_inward,
        weight=POSTURE_WEIGHTS["rear_hip_inward"],
        params={"max_inward": REAR_HIP_MAX_INWARD, "asset_cfg": SceneEntityCfg("robot", joint_names=("RL_hip_joint", "RR_hip_joint"))},
    )
    cfg.rewards["front_thigh_low"] = RewardTermCfg(
        func=xr.joint_band,
        weight=POSTURE_WEIGHTS["front_thigh_low"],
        params={"lower": FRONT_THIGH_MIN, "asset_cfg": SceneEntityCfg("robot", joint_names=("FL_thigh_joint", "FR_thigh_joint"))},
    )
    cfg.rewards["rear_thigh_high"] = RewardTermCfg(
        func=xr.joint_band,
        weight=POSTURE_WEIGHTS["rear_thigh_high"],
        params={"upper": REAR_THIGH_MAX, "asset_cfg": SceneEntityCfg("robot", joint_names=("RL_thigh_joint", "RR_thigh_joint"))},
    )
    cfg.rewards["base_height_moving"].weight = BASE_HEIGHT_MOVING_WEIGHT

    # 6. latency
    cfg.events["actuator_latency"].params["default_max_lag"] = DEFAULT_MAX_LAG
    return cfg
