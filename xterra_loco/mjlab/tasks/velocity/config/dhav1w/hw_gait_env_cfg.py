"""dhav1w hardware-ready gait (hw-clean): track every speed 0 -> 6.5 m/s with a calm
gait, a good stance and yaw inside the safe envelope. Trained from scratch in
three stages, each a ``--warm_start`` of the previous one (same network):

=========  =====================  ==========================================
Stage      Task (``...-Dhav1w-``)  Speed ceiling (flat) and gait
=========  =====================  ==========================================
1 Roll     ``HwGaitRoll-Phase1``   3.2 m/s: pure rolling, 4 wheels down
2 Trot     ``HwGaitTrot-Phase2``   4.5 m/s: legs push, no flight
3 Skim     ``HwGaitSkim-Phase3``   6.5 m/s: short diagonal flights only
=========  =====================  ==========================================

The flight rules are the same function in every stage, keyed on the commanded
speed (``mdp.hw_rewards.flight_budget_excess``): <= 0.02 s airborne below
4.5 m/s, up to 0.10 s from 5.0 m/s on. A stage only changes the speed
ceilings and the domain randomisation. Plan: project doc
``claude/safe-gait-plan-0-6p5.md``; maths: ``docs/research/gait_maths_23nov.md``.

Built flat on the velocity-estimator starter env (actor contract unchanged,
12-frame history). Proven settings copied from Robust3 (``docs/history/
robust3_terms.md``): evaluator wheel contact with self-collisions on, the
base-clearance height sensor, the whole-robot payload, the push / yaw-moment
events, rolling resistance and contact softness, actuator latency.

Team rule (CLAUDE.md section 5): the default standing position is never
raised. The default joints are the robot's; the base-pose command is nominal
only; ``body_rise_excess`` (reward and CaT) caps the trunk 1.5 cm above it.
"""

from __future__ import annotations

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, TerminationTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, TerrainHeightSensorCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfRandomUniformTerrainCfg,
)

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import hw_commands as hc
from xterra_loco.mjlab.tasks.velocity.mdp import hw_curriculums as hcu
from xterra_loco.mjlab.tasks.velocity.mdp import hw_observations as ho
from xterra_loco.mjlab.tasks.velocity.mdp import hw_rewards as hw
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt

from .env_cfgs import AXLE_SITES, LEG_ORDER
from .velocity_estimator_env_cfg import dhav1w_velocity_estimator_env_cfg

CAT_GROUP = "cat"
ACTOR_HISTORY = 12

# ---------------------------------------------------------------- robot facts
NOMINAL_HEIGHT = 0.44049                       # base above the ground at the default pose (constants)
NOMINAL_AXLE_X = (0.2291, 0.2291, -0.3077, -0.3077)  # axle x vs the BASE origin (base frame), FL FR RL RR,
                                                     # default pose: hip x +-0.2235 plus 0.0056 / -0.0842 (Deva)
NOMINAL_TRACK = (0.3952, 0.3952)               # left-right axle distance, front / rear
WHEEL_RADIUS = 0.086
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
WHEEL_BODIES = tuple(f"{leg}_wheel" for leg in LEG_ORDER)
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")

# ---------------------------------------------------------------- speed bands
V_ROLL_FULL, V_ROLL_END = 2.8, 3.4   # rolling: all wheels down up to 2.8, free from 3.4
V_GAIT0, V_GAIT1 = 3.2, 3.8          # legs' gait terms ramp in
V_FLY0, V_FLY1 = 4.5, 5.0            # flight allowed (diagonal, short) from here
GROUND_MAX_S, FLY_MAX_S = 0.02, 0.10  # allowed whole-robot airtime per band [s]
LAT_ACC_MAX, WZ_ABS_MAX = 2.5, 1.5   # yaw envelope: |wz| <= min(1.5, 2.5 / |vx|)

# ---------------------------------------------------------------- terrain (24 m tiles, 20 rows)
_TERRAIN = {"flat": 0.45, "random_rough": 0.20, "obstacles": 0.15, "curbs": 0.10, "curbs_inv": 0.10}

# ---------------------------------------------------------------- stages
STAGES: dict[int, dict] = {
    1: {  # roll
        "ceil": {"flat": 3.2, "random_rough": 2.8, "obstacles": 2.0, "curbs": 1.5, "curbs_inv": 1.5},
        "friction": (0.4, 1.2), "payload_kg": (0.0, 10.0), "payload_ramp_steps": 24 * 1500,
        "push_n": (50.0, 150.0), "yaw_moment": (-1.0, 1.0), "max_lag": 4,
        "motor_torque": (0.9, 1.05), "motor_speed": (0.95, 1.05),
    },
    2: {  # trot, no flight
        "ceil": {"flat": 4.5, "random_rough": 4.0, "obstacles": 3.0, "curbs": 2.5, "curbs_inv": 2.5},
        "friction": (0.3, 1.2), "payload_kg": (0.0, 10.0), "payload_ramp_steps": 0,
        "push_n": (100.0, 250.0), "yaw_moment": (-1.5, 1.5), "max_lag": 8,
        "motor_torque": (0.85, 1.05), "motor_speed": (0.9, 1.05),
    },
    3: {  # skim: short diagonal flights above 4.5 m/s
        "ceil": {"flat": 6.5, "random_rough": 5.5, "obstacles": 4.0, "curbs": 3.0, "curbs_inv": 3.0},
        "friction": (0.3, 1.2), "payload_kg": (0.0, 10.0), "payload_ramp_steps": 0,
        "push_n": (100.0, 250.0), "yaw_moment": (-1.5, 1.5), "max_lag": 8,
        "motor_torque": (0.85, 1.05), "motor_speed": (0.9, 1.05),
    },
}


def _terrain(cfg: ManagerBasedRlEnvCfg) -> None:
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is None:
        return
    gen.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=_TERRAIN["flat"]),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=_TERRAIN["random_rough"], noise_range=(0.005, 0.08), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2, vertical_scale=0.005, scale_with_difficulty=True),
        "obstacles": HfDiscreteObstaclesTerrainCfg(
            proportion=_TERRAIN["obstacles"], obstacle_height_mode="choice", obstacle_width_range=(0.3, 1.0),
            obstacle_height_range=(0.02, 0.10), num_obstacles=150, platform_width=3.0,
            horizontal_scale=0.2, vertical_scale=0.005),
        "curbs": BoxPyramidStairsTerrainCfg(
            proportion=_TERRAIN["curbs"], step_height_range=(0.04, 0.10), step_width=1.0, platform_width=2.0),
        "curbs_inv": BoxInvertedPyramidStairsTerrainCfg(
            proportion=_TERRAIN["curbs_inv"], step_height_range=(0.04, 0.10), step_width=1.0, platform_width=2.0),
    }
    gen.num_rows, gen.num_cols, gen.size = 20, len(gen.sub_terrains), (24.0, 24.0)


def _sensors(cfg: ManagerBasedRlEnvCfg) -> None:
    sensors = [s for s in cfg.scene.sensors if s.name not in ("base_clearance", "self_contact", "leg_terrain_contact")]
    names = {s.name for s in sensors}
    assert "wheels_ground_contact" in names and "foot_terrain_patch" in names, names
    sensors += [
        # Height of the trunk above the terrain (mean of a 0.4 x 0.2 m grid below the base).
        TerrainHeightSensorCfg(
            name="base_clearance", frame=(ObjRef(type="body", name="base", entity="robot"),),
            pattern=xo.ElevatedPatternCfg(inner=GridPatternCfg(size=(0.4, 0.2), resolution=0.1), origin_height=2.0),
            max_distance=8.0, include_geom_groups=(0,), ray_alignment="yaw", reduction="mean"),
        ContactSensorCfg(
            name="leg_terrain_contact",
            primary=ContactMatch(mode="geom", entity="robot", pattern=r"(FL|FR|RL|RR)_(hip|thigh|calf)_collision\d*"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="netforce", num_slots=1, history_length=4),
        ContactSensorCfg(
            name="self_contact",
            primary=ContactMatch(mode="subtree", entity="robot", pattern=tuple(f"{l}_hip_link" for l in LEG_ORDER)),
            secondary=ContactMatch(mode="subtree", entity="robot", pattern="base"),
            fields=("found", "force"), reduce="netforce", num_slots=1, history_length=4),
    ]
    # Leg-to-leg contacts: mjlab allows one secondary subtree per sensor, so three
    # sensors cover all six leg pairs (Robust5 EYS).
    for name, (prim, sec) in {
        "leg_contact_rl": (("FL_hip_link", "FR_hip_link", "RR_hip_link"), "RL_hip_link"),
        "leg_contact_rr": (("FL_hip_link", "FR_hip_link"), "RR_hip_link"),
        "leg_contact_fr": (("FL_hip_link",), "FR_hip_link"),
    }.items():
        sensors.append(ContactSensorCfg(
            name=name, primary=ContactMatch(mode="subtree", entity="robot", pattern=prim),
            secondary=ContactMatch(mode="subtree", entity="robot", pattern=sec),
            fields=("found", "force"), reduce="netforce", num_slots=1, history_length=4))
    cfg.scene.sensors = tuple(sensors)


def _robot(cfg: ManagerBasedRlEnvCfg, max_lag: int) -> None:
    """Evaluator contact (wheels condim 6 with rolling resistance, self-collisions
    on) and an actuator delay buffer of ``max_lag`` physics steps (5 ms each).
    New objects: the entity cfg is shared with other tasks."""
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    if all(hasattr(a, "delay_max_lag") for a in art.actuators):
        art = dataclasses.replace(art, actuators=tuple(dataclasses.replace(a, delay_max_lag=max_lag)
                                                       for a in art.actuators))
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,), articulation=art)


def _commands(cfg: ManagerBasedRlEnvCfg) -> None:
    old = cfg.commands["twist"]
    kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old)}
    tw = hc.HwVelocityCommandCfg(**{k: v for k, v in kw.items()
                                    if k in {f.name for f in dataclasses.fields(hc.HwVelocityCommandCfg)}})
    tw.resampling_time_range = (4.0, 7.0)
    tw.heading_command = False
    tw.rel_heading_envs = 0.0
    tw.rel_standing_envs = 0.10
    tw.rel_forward_envs = 0.30          # straight: vy = wz = 0
    tw.rel_probe_envs = 0.05
    tw.rel_atcap_envs = 0.20
    tw.atcap_band_frac = 0.15
    tw.rel_axis_only_envs = 0.10
    tw.band_settle_s = 1.0
    tw.rel_dash_envs = 0.15
    tw.dash_hold_s = 10.0
    tw.settle_per_mps = 0.6
    tw.hold_after_settle_s = 3.0
    tw.ranges.lin_vel_x = (-0.5, 0.5)   # the speed grid widens it
    tw.ranges.lin_vel_y = (-0.5, 0.5)
    tw.ranges.ang_vel_z = (-WZ_ABS_MAX, WZ_ABS_MAX)
    tw.ranges.heading = None
    tw.lat_acc_max, tw.wz_abs_max, tw.over_envelope_frac = LAT_ACC_MAX, WZ_ABS_MAX, 0.15
    cfg.commands["twist"] = tw
    # What the tracking rewards follow: rate-limited, yaw inside the envelope.
    cfg.commands["twist_ref"] = hc.HwReferenceCommandCfg(
        source="twist", accel=3.0, decel=4.0, lat_rate=2.0, yaw_rate=4.0,
        lat_acc_max=LAT_ACC_MAX, wz_abs_max=WZ_ABS_MAX)
    # Pose command: nominal only (never above the default standing height).
    pose = cfg.commands["base_pose"]
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.default_height = NOMINAL_HEIGHT
    pose.rel_default_envs = 1.0
    pose.height_sensor_name = "base_clearance"


def _observations(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
    cfg.observations["actor"].history_length = ACTOR_HISTORY
    if play:
        return
    cfg.observations[CAT_GROUP] = ObservationGroupCfg(
        terms={"cat_delta": ObservationTermCfg(func=ho.hw_cat_delta, params={
            "p_max": 0.05,
            "base_params": {"use_wheel_gap": True, "wheel_gap_margin": 0.02, "wheel_gap_lookahead": 0.03,
                            "calf_stop_margin": 0.06, "tilt_deg": 30.0, "tilt_band_deg": 15.0},
            "flight_params": {"sensor_name": "wheels_ground_contact", "command_name": "twist_ref",
                              "v_fly0": V_FLY0, "v_fly1": V_FLY1, "ground_max_s": GROUND_MAX_S,
                              "fly_max_s": FLY_MAX_S, "band_s": 0.04},
            "rise_params": {"sensor_name": "wheels_ground_contact",
                            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
                            "wheel_radius": WHEEL_RADIUS, "margin": 0.0, "hop_max": 0.015, "band": 0.02},
        })},
        concatenate_terms=True,
        enable_corruption=False,
    )


def _rewards(cfg: ManagerBasedRlEnvCfg) -> None:
    old = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES)
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
    wc, ref, tw = "wheels_ground_contact", "twist_ref", "twist"
    R: dict[str, RewardTermCfg] = {}

    # ---- tracking: every speed, on the rate-limited reference; no raw-speed pay
    R["track_lin_vel_x"] = RewardTermCfg(func=xr.track_lin_vel_x_percmd_exp, weight=2.0,
                                         params={"command_name": ref, "k": 0.12, "std_min": 0.15, "std_max": 0.8})
    R["track_lin_vel_y"] = RewardTermCfg(func=xr.track_lin_vel_y_percmd_exp, weight=1.0,
                                         params={"command_name": ref, "k": 0.4, "std_min": 0.25, "std_max": 0.5})
    R["track_ang_vel_z"] = RewardTermCfg(func=xr.track_ang_vel_z_percmd_safe_exp, weight=1.5,
                                         params={"command_name": ref, "k": 0.4, "std_min": 0.1, "std_max": 0.5})
    R["overspeed"] = RewardTermCfg(func=xr.overspeed, weight=-1.0, params={"command_name": ref})
    # Straight lines (no heading controller in the hidden sim): 1 s mean offsets, on the
    # reference, so an over-asked yaw is charged only against its safe (envelope) part.
    R["track_bias_yaw"] = RewardTermCfg(func=hw.track_bias_avg, weight=-3.0,
                                        params={"command_name": ref, "axis": "yaw", "dead_zone": 0.01})
    R["track_bias_y"] = RewardTermCfg(func=hw.track_bias_avg, weight=-3.0,
                                      params={"command_name": ref, "axis": "y", "dead_zone": 0.02})

    # ---- posture and stance (never above the nominal height)
    for k in ("base_height", "flat_orientation", "lin_vel_z", "ang_vel_xy", "joint_deviation_hip",
              "joint_pos_penalty", "stand_still", "no_command_motion", "joint_torques",
              "action_rate", "smoothness", "wheel_action_rate", "wheel_action_smoothness", "soft_landing",
              "ground_reaction_force_moving", "off_direction"):
        if k in old:
            R[k] = old[k]
    R["base_height"].params = {**R["base_height"].params, "height_sensor_name": "base_clearance",
                               "max_error": 0.3, "over_height_gain": 1.0}
    R["body_rise"] = RewardTermCfg(func=hw.body_rise_excess, weight=-2.0,
                                   params={"sensor_name": wc, "site_cfg": axles, "wheel_radius": WHEEL_RADIUS,
                                           "margin": 0.0, "hop_max": 0.015, "band": 0.02})
    R["axle_under_hip"] = RewardTermCfg(func=hw.axle_under_hip, weight=-1.0,
                                        params={"site_cfg": axles, "nominal_x": NOMINAL_AXLE_X, "band": 0.04})
    R["axle_track_width"] = RewardTermCfg(func=hw.axle_track_width, weight=-1.0,
                                          params={"site_cfg": axles, "nominal_width": NOMINAL_TRACK, "band": 0.03})
    R["leg_clearance_lr"] = RewardTermCfg(func=hw.leg_pair_clearance, weight=-1.0,
                                          params={"site_cfg": axles, "pairs": ((0, 1), (2, 3)), "min_gap": 0.30})
    R["leg_clearance_fb"] = RewardTermCfg(func=hw.leg_pair_clearance, weight=-2.0,
                                          params={"site_cfg": axles, "pairs": ((0, 2), (1, 3)), "min_gap": 0.20,
                                                  "axis": "x"})

    # ---- gait by speed band
    R["roll_wheels_down"] = RewardTermCfg(func=hw.low_speed_airborne_wheels, weight=-1.0,
                                          params={"sensor_name": wc, "command_name": ref,
                                                  "v_full": V_ROLL_FULL, "v_zero": V_ROLL_END})
    R["flight_budget"] = RewardTermCfg(func=hw.flight_budget_excess, weight=-5.0,
                                       params={"sensor_name": wc, "command_name": ref, "v_fly0": V_FLY0,
                                               "v_fly1": V_FLY1, "ground_max_s": GROUND_MAX_S,
                                               "fly_max_s": FLY_MAX_S})
    R["pair_double_lift"] = RewardTermCfg(func=xr.pair_double_lift, weight=-1.0,
                                          params={"sensor_name": wc, "asset_cfg": axles})
    R["diag_touchdown_sync"] = RewardTermCfg(func=xr.diag_touchdown_sync_rate, weight=0.5,
                                             params={"sensor_name": wc, "command_name": ref, "tol": 0.015,
                                                     "v0": V_GAIT0, "v1": V_GAIT1})
    R["stride_regularity"] = RewardTermCfg(func=xr.stride_regularity, weight=-0.1,
                                           params={"sensor_name": wc, "command_name": ref, "v0": V_GAIT0,
                                                   "v1": V_GAIT1})
    R["swing_clearance"] = RewardTermCfg(func=xr.swing_clearance, weight=1.0,
                                         params={"sensor_name": wc, "height_sensor_name": "foot_terrain_patch",
                                                 "command_name": ref, "target_height": 0.03,
                                                 "v0": V_GAIT0, "v1": V_GAIT1})
    R["stance_stroke"] = RewardTermCfg(func=xr.stance_stroke_cleared, weight=1.5,
                                       params={"sensor_name": wc, "command_name": ref, "asset_cfg": axles,
                                               "height_sensor_name": "foot_terrain_patch", "s_max": 4.0,
                                               "h_gate": 0.05, "floor": 0.5, "v0": V_GAIT0, "v1": V_GAIT1})
    R["touchdown_rim_match"] = RewardTermCfg(func=xr.touchdown_rim_match, weight=-1.0, params={
        "sensor_name": wc, "command_name": ref, "v0": V_GAIT0, "v1": V_GAIT1, "asset_cfg": axles,
        "wheel_cfg": SceneEntityCfg("robot", joint_names=tuple(f"{l}_wheel_joint" for l in LEG_ORDER)),
        "absolute_spin": True, "one_sided": True})
    R["wheel_slip"] = RewardTermCfg(func=hw.wheel_contact_slip, weight=-0.5, params={
        "sensor_name": wc, "site_cfg": axles, "wheel_body_cfg": SceneEntityCfg("robot", body_names=WHEEL_BODIES),
        "load_ref": 100.0, "dead_zone": 0.05})
    R["wheel_stall"] = RewardTermCfg(func=hw.wheel_stall, weight=-0.5,
                                     params={"sensor_name": wc, "site_cfg": axles, "command_name": tw})

    # ---- hardware margins and contacts
    R["joint_pos_limits"] = RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-1.0, params={"asset_cfg": legs})
    R["leg_torque_soft_limit"] = RewardTermCfg(func=hw.leg_torque_soft_limit, weight=-2.0,
                                               params={"soft_limit": 0.85, "asset_cfg": legs})
    R["joint_speed_over_no_load"] = RewardTermCfg(func=hw.joint_speed_over_no_load, weight=-1.0,
                                                  params={"asset_cfg": SceneEntityCfg("robot")})
    R["self_collision"] = RewardTermCfg(func=xr.contact_count, weight=-3.0, params={"sensor_name": "self_contact"})
    R["leg_terrain_contact"] = RewardTermCfg(func=xr.contact_count, weight=-1.0,
                                             params={"sensor_name": "leg_terrain_contact"})
    R["energy"] = RewardTermCfg(func=xr.energy_consumption, weight=-1.0e-4, params={"asset_cfg": legs})
    R["fall_penalty"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0)
    cfg.rewards = R


def _terminations(cfg: ManagerBasedRlEnvCfg) -> None:
    T = cfg.terminations
    T["base_contact"].params = {**T["base_contact"].params, "force_threshold": 1.0}
    T["bad_root_state"] = TerminationTermCfg(func=xt.bad_root_state, params={"max_lin_vel": 12.0, "max_ang_vel": 20.0})
    T["fell_over"] = TerminationTermCfg(func=envs_mdp.bad_orientation, params={"limit_angle": 1.2217})  # 70 deg
    for name in ("self_contact", "leg_contact_rl", "leg_contact_rr", "leg_contact_fr"):
        T[name] = TerminationTermCfg(func=xt.self_contact, params={"sensor_name": name, "force_threshold": 0.5})


def _events(cfg: ManagerBasedRlEnvCfg, st: dict) -> None:
    E = cfg.events
    for k in ("push_robot", "base_inertia", "foot_friction"):
        E.pop(k, None)
    base = SceneEntityCfg("robot", body_names=("base",))
    lane = {"lane_fracs": (1.0,), "lanes": (0,)}   # one lane: the base ranges apply to every env
    E["ground"] = EventTermCfg(func=xdr.lane_ground_contact, mode="reset", params={
        **lane, "friction_range": st["friction"], "friction_range_hard": st["friction"],
        "timeconst_range": (0.02, 0.035), "timeconst_range_hard": (0.02, 0.035),
        "rolling_range": (0.005, 0.02), "rolling_range_hard": (0.005, 0.02),
        "asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)})
    E["motor"] = EventTermCfg(func=xdr.motor_characterisation_scale, mode="reset",
                              params={"torque_range": st["motor_torque"], "speed_range": st["motor_speed"]})
    E["latency"] = EventTermCfg(func=xdr.lane_actuator_latency, mode="startup",
                                params={**lane, "max_lag": st["max_lag"], "max_lag_hard": st["max_lag"]})
    E["payload"] = EventTermCfg(func=xdr.payload_whole_body_com, mode="reset", params={
        "mass_range": st["payload_kg"], "shift_x": (-0.07, 0.07), "shift_y": (-0.07, 0.07), "shift_z": (0.0, 0.14),
        "zero_frac": 0.15, "corner_frac": 0.3,
        "severity_start": 0.3 if st["payload_ramp_steps"] else 1.0, "ramp_steps": st["payload_ramp_steps"],
        "asset_cfg": base})
    E["push_force"] = EventTermCfg(func=xdr.horizontal_push_impulse, mode="step", params={
        "force_magnitude": st["push_n"], "duration_s": (0.1, 0.1), "cooldown_s": (4.0, 8.0), "asset_cfg": base})
    E["yaw_moment"] = EventTermCfg(func=xdr.constant_yaw_moment, mode="step",
                                   params={"torque_range": st["yaw_moment"], "zero_frac": 0.3, "asset_cfg": base})


def _curriculum(cfg: ManagerBasedRlEnvCfg, st: dict) -> None:
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(func=xc.terrain_levels_tracking, params={
            "command_name": "twist", "promote_ratio": 0.9, "demote_ratio": 0.4, "min_expected_m": 4.0}),
        # Manit's Phase 6 grid: a forward cap per (terrain column x difficulty bin),
        # each with its own exam; ceilings per stage.
        "speed_grid": CurriculumTermCfg(func=hcu.speed_grid_from_tracking, params={
            "command_name": "twist", "x_min": 0.5, "x_reverse": 1.0, "x_max_by_terrain": dict(st["ceil"]),
            "num_bins": 4, "step": 0.1, "min_count": 20000, "min_episodes": 60, "cooldown_steps": 720,
            "demote_strikes": 2,
            "exam_kwargs": {"roll_limit": 3.4, "hi_fall_up": 0.05, "lo_fall_up": 0.05}}),
    }


def dhav1w_hw_gait_env_cfg(stage: int, play: bool = False) -> ManagerBasedRlEnvCfg:
    st = STAGES[stage]
    cfg = dhav1w_velocity_estimator_env_cfg(play=play)
    cfg.episode_length_s = 14.0
    _terrain(cfg)
    _sensors(cfg)
    _robot(cfg, st["max_lag"])
    _commands(cfg)
    _observations(cfg, play)
    if play:
        return cfg
    _rewards(cfg)
    _terminations(cfg)
    _events(cfg, st)
    _curriculum(cfg, st)
    return cfg


def dhav1w_hw_gait_roll_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_hw_gait_env_cfg(1, play)


def dhav1w_hw_gait_trot_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_hw_gait_env_cfg(2, play)


def dhav1w_hw_gait_skim_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_hw_gait_env_cfg(3, play)
