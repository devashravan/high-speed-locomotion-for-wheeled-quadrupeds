"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "stroke": the Phase 2
task with the gait reshaped from a pendulum swing into a longer, thigh-driven
stroke with more ground contact, and landings that do not brake.

Builds on :func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg`
(everything as Phase 2 unless listed). Train with
:func:`.split_vpies_stroke_rl_cfg.dhav1w_split_vpies_stroke_ppo_runner_cfg`
(Phase 2's network and PPO + CaT), warm-started from a Phase 2 checkpoint
(fallback: Phase 1 run 2026-11-17_03-52-53 ``model_4500.pt``). Rewards,
curriculum fall terms aside, observation groups for training and the
algorithm change; the actor, critic, actions, actuators, robot model and
deploy contract do not, so the strict warm start loads.

What the last run showed (docs/split_vpies_architecture.md §7, Phase 2
run 2026-11-18_13-34-29 model_1500, flat, 5 m/s command, 4.96 m/s):
  - body 4.95 = rim 2.57 + stance sweep 2.09 + slip 0.29 m/s;
  - duty 0.19-0.23, no wheel on the ground 42 % of the time, the legs swing
    like pendulums and land only at the bottom of the arc;
  - rear calves 9.1-9.9 rad/s against a 9.52 rad/s no-load speed, thighs
    6-8 of 19 rad/s; stroke ~9 cm at ~5 Hz (Phase 1: ~16 cm at ~4 Hz);
  - rear wheels dragged +0.4 m/s in stance.
With the wheels rolling, v_sweep = S f / duty (stroke S, stride rate f), so
more ground time at the same speed needs a longer stroke or a higher cadence;
the knee cannot give the cadence, the thigh (19 rad/s, 0.37 m lever) can give
the stroke.

Changes against Phase 2
  1. Flight pay capped: ``wheel_air_time`` max_air 0.25 -> 0.10 s and
     ``swing_clearance`` max_height 8 -> 4 cm on flat (8 cm on uneven, where
     a trip at speed is not a stall and the swing must clear 1-10 cm bumps;
     blocks / hurdles unchanged); stall swings keep 0.25 s / 8 cm.
  2. ``stance_duty_floor`` (-2): per-wheel ground-contact average (0.5 s)
     held above clip(0.75 / v_legs, 0.20, 0.40), gated on the legs' share.
     The floor falls with speed so it never asks for a stroke longer than the
     leg can make (0.75 m/s ~ 19 cm at 4 Hz; reset from a stride_diag of the
     donor if needed).
  3. CaT (Chane-Sane et al., IROS 2024) through the ``cat`` observation group
     (read by no network): calf speed above 0.9 x no-load (gated on the legs'
     share) and same-side wheel gap (rims predicted 30 ms ahead within 3 cm),
     p_max 0 -> 0.05 over the first 300 iterations.
  4. ``stance_thigh_power`` (+0.002 per W, front legs, no-slip gate): in-repo
     measurement (its docstring): +20 N m of front-thigh stance torque took a
     5.5 m/s command from 4.67 to 5.34 m/s.
  5. ``touchdown_rim_match`` (-3, one-sided, wheel spin measured in the
     world, also charged within 3 cm of touchdown): no braking landings.
     Branch rith-run: front touchdown spin 22 -> 35.7 rad/s, +0.36 m/s front
     and +0.17 m/s rear stance speed (its docs/doc.md §48).
  6. ``wheel_contact_slip`` -1 -> -0.5 and ``wheel_braking_slip`` (-0.002 per
     W, world spin): price only the braking slip, not the thrust slip (a
     symmetric slip charge cost rith-run 0.67 m/s per front stance); it also
     prices a wheel dragged along to count as contact for the duty floor.
  7. ``leg_negative_power`` (-0.001 per W, 12 leg joints, gated on the legs'
     share): prices torque spent braking the 11 kg of swinging legs (Tao,
     Jin et al., arXiv 2609.13290, 2026).
  8. ``termination`` -200 -> -500: rewards are scaled by dt, so -200 is only
     -4 per fall, about 1 s of tracking; with the new penalties a fall could
     pay. -500 is -10.
Kept: ``self_collision`` stays a curriculum fall term (team decision);
``trot_gait`` 1.5; commands, curriculum and randomisation as Phase 2.

Watch (stop at ~1000 iterations if): flat cap < 4.5 m/s or at-cap error
> 15 %; duty still ~0.2; ``Episode_Termination/self_collision`` > 1 % or
uneven falls > 10 %; leg std < 0.2; ``Loss/cat_delta_mean`` stuck at p_max;
stance slip or landing peak force rising.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, LEG_ORDER
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg
from .split_vpies_stroke_rl_cfg import dhav1w_split_vpies_stroke_ppo_runner_cfg

# ---- split: the leg head's share of vx starts here (m/s), from the actor ----
_SPLIT_SPEED = dhav1w_split_vpies_stroke_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- 1. flight pay ----
_MAX_AIR = 0.10  # s; Phase 2: 0.25
_STALL_MAX_AIR = 0.25  # s, swings from a stall (obstacle edges)
_MAX_HEIGHT = 0.04  # m on flat; Phase 2: 0.08 everywhere
_MAX_HEIGHT_BY_COLUMN = {"flat": 0.04, "uneven": 0.08}  # blocks / hurdles keep Phase 2's
_STALL_MAX_HEIGHT = 0.08  # m

# ---- 2. duty floor ----
_DUTY_WEIGHT = -2.0
_DUTY = {"k": 0.75, "floor_min": 0.20, "floor_max": 0.40, "tau": 0.5, "contact_force": 10.0}

# ---- 3. CaT ----
_CAT = {
    "p_max": 0.05,
    "ramp_steps": 300 * 24,  # 300 iterations x 24 steps per env
    "calf_u0": 0.9,
    "wheel_gap_margin": 0.03,
    "wheel_gap_lookahead": 0.03,
}

# ---- 4-8. rewards ----
_THIGH_POWER_WEIGHT = 0.002  # per W
_THIGH_POWER = {"wheels": (0, 1), "v0": 3.2, "v1": 4.2, "max_power": 150.0, "max_slip": 0.2}
_RIM_MATCH_WEIGHT = -3.0  # per m/s of braking mismatch, per landing
_RIM_MATCH = {"pre_contact_height": 0.03, "pre_weight": 0.5, "max_mismatch": 2.0}
_CONTACT_SLIP_WEIGHT = -0.5  # Phase 2: -1
_BRAKING_SLIP_WEIGHT = -0.002  # per W
_NEG_POWER_WEIGHT = -0.001  # per W
_NEG_POWER_MAX = 200.0  # W per joint
_TERMINATION_WEIGHT = -500.0  # x dt = -10 per fall; Phase 2: -200 (-4)

_GATE_LEGS = {"v0": 0.1, "v1": 0.3, "gate_on": "legs", "split_speed": _SPLIT_SPEED}


def dhav1w_phase2_split_vpies_stroke_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)

    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheel_bodies = SceneEntityCfg("robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER), preserve_order=True)
    wheel_joints = SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_wheel_joint" for leg in LEG_ORDER), preserve_order=True
    )
    thighs = SceneEntityCfg(
        "robot", joint_names=tuple(f"{leg}_thigh_joint" for leg in LEG_ORDER), preserve_order=True
    )
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)

    # ================= 1. flight pay =================
    air = cfg.rewards["wheel_air_time"]
    air.params = {**air.params, "max_air": _MAX_AIR, "stall_max_air": _STALL_MAX_AIR}
    clr = cfg.rewards["swing_clearance"]
    clr.params = {
        **clr.params,
        "max_height": _MAX_HEIGHT,
        "max_height_by_column": dict(_MAX_HEIGHT_BY_COLUMN),
        "stall_max_height": _STALL_MAX_HEIGHT,
    }

    # ================= 2-8. rewards =================
    R = RewardTermCfg
    cfg.rewards["stance_duty_floor"] = R(
        func=xr.stance_duty_floor,
        weight=_DUTY_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "split_speed": _SPLIT_SPEED,
            **_DUTY,
        },
    )
    cfg.rewards["stance_thigh_power"] = R(
        func=xr.stance_thigh_power,
        weight=_THIGH_POWER_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "joint_cfg": thighs,
            "command_name": "twist",
            "slip_site_cfg": axles,
            "slip_wheel_body_cfg": wheel_bodies,
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            **_THIGH_POWER,
        },
    )
    cfg.rewards["touchdown_rim_match"] = R(
        func=xr.touchdown_rim_match,
        weight=_RIM_MATCH_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "site_cfg": axles,
            "wheel_cfg": wheel_joints,
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            "height_sensor_name": "foot_terrain_patch",
            "absolute_spin": True,
            "one_sided": True,
            **_RIM_MATCH,
            **_GATE_LEGS,
        },
    )
    cfg.rewards["wheel_contact_slip"].weight = _CONTACT_SLIP_WEIGHT
    cfg.rewards["wheel_braking_slip"] = R(
        func=xr.wheel_braking_slip,
        weight=_BRAKING_SLIP_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": axles,
            "wheel_cfg": wheel_joints,
            "command_name": "twist",
            "v0": 0.1,
            "v1": 0.3,
            "wheel_radius": DHAV1W_WHEEL_RADIUS,
            "absolute_spin": True,
        },
    )
    cfg.rewards["leg_negative_power"] = R(
        func=xr.leg_negative_power,
        weight=_NEG_POWER_WEIGHT,
        params={
            "command_name": "twist",
            "split_speed": _SPLIT_SPEED,
            "asset_cfg": legs,
            "max_power": _NEG_POWER_MAX,
        },
    )
    cfg.rewards["termination"].weight = _TERMINATION_WEIGHT

    # ================= 3. CaT: its own observation group =================
    # Read by rl/split_vpies_cat_ppo.py only: not the actor, not the critic,
    # not deploy.yaml (which describes the actor group alone).
    cfg.observations["cat"] = ObservationGroupCfg(
        terms={
            "cat_delta": ObservationTermCfg(
                func=xo.cat_constraint_delta,
                params={
                    "command_name": "twist",
                    "split_speed": _SPLIT_SPEED,
                    "wheel_radius": DHAV1W_WHEEL_RADIUS,
                    **_CAT,
                },
            )
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    return cfg
