"""dhav1w ``phase7`` env: stability-first, terrain-adaptive, single-stage.

Built on the Phase 6b student env (same 60 x 24 blind actor vector, same
actions, actuators, deploy contract), so Phase 6b student checkpoints
warm-start the Phase7 policy. See ``docs/phase7_stability_first_plan.md``.

1. Terrain: 9 columns (Phase6b: 6), harder top rows.
   * ``random_rough`` now actually scales with difficulty (Phase3-6 had
     ``scale_with_difficulty=False``: all 20 rows were full 10 cm noise), to 12 cm.
   * ``obstacles`` 2 -> 16 cm (was 10 cm), 200 blocks per tile.
   * new ``waves`` (2 -> 15 cm amplitude), ``perlin`` (0 -> 18 cm smooth
     bumps), ``steps`` (wide 3 -> 15 cm plateaus: single step-ups and step-downs).
   * ``stairs`` risers up to 15 cm.
2. Commands (``mdp/phase7_commands.py``): full-stick lane (30 % of forward
   segments OBSERVE a command up to fleet cap + 0.5 m/s while the reward target
   stays at the cell's cap), and a sinusoidal yaw-rate sweep lane (12 %).
   Rewards and pushes read ``twist_target``; the actor and critic observe ``twist``.
3. Stability:
   * CaT soft terminations (``mdp/phase7_rewards.cat_constraints``): tilt,
     roll/pitch rate, leg-link ground contact, motor operating region.
   * lateral load-transfer penalty at speed.
   * speed exam fall bars: raise < 5 % (Phase6b 10 %), lower > 12 %, hard drop > 25 %.
4. Robustness (RMA-style environment parameters): leg Kp/Kd and motor strength
   DR (``mdp/phase7_events.py``), velocity kicks every 8-14 s, on top of Phase6b's
   payload/COM, wheel friction, encoder bias, 5-20 ms actuator delay and pushes.
5. ``extrinsics`` obs group (training only, regressed by the policy's history
   encoder): payload/COM/inertia, wheel friction, push wrench, wheel contact,
   height scan. Replaces the teacher's ``privileged`` group.
6. Efficiency: ``energy_eff`` (CoT bonus) 0.75 -> 1.0.
"""

from __future__ import annotations

import copy
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import (
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
)

from xterra_loco.mjlab.tasks.velocity.mdp import phase7_rewards as p7r
from xterra_loco.mjlab.tasks.velocity.mdp.phase7_commands import TargetCommandCfg, upgrade_to_phase7_command
from xterra_loco.mjlab.tasks.velocity.mdp.phase7_events import leg_actuator_dr

from .phase6_env_cfg import ROLL_LIMIT
from .phase6b_env_cfg import dhav1w_phase6b_env_cfg

TARGET = "twist_target"
EXAM_7 = {"roll_limit": ROLL_LIMIT,
          "hi_fall_up": 0.05, "hi_fall_down": 0.12, "hard_fall_frac": 0.25,
          "lo_fall_up": 0.04, "lo_fall_down": 0.12}
SEED_FRAC_7 = {"flat": 1.0, "random_rough": 0.9, "hf_pyramid_slope": 0.8, "hf_pyramid_slope_inv": 0.8,
               "obstacles": 0.75, "stairs": 1.0, "waves": 0.8, "perlin": 0.8, "steps": 0.7}
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _phase7_terrain(gen) -> None:
    old = dict(gen.sub_terrains)
    rough = copy.deepcopy(old["random_rough"])
    assert isinstance(rough, HfRandomUniformTerrainCfg)
    rough.noise_range = (0.005, 0.12)
    rough.scale_with_difficulty = True
    obstacles = copy.deepcopy(old["obstacles"])
    assert isinstance(obstacles, HfDiscreteObstaclesTerrainCfg)
    obstacles.obstacle_height_range = (0.02, 0.16)
    obstacles.num_obstacles = 200
    stairs = copy.deepcopy(old["stairs"])
    if hasattr(stairs, "step_height_range"):
        stairs.step_height_range = (0.05, 0.15)
    subs = {
        "flat": old["flat"],
        "random_rough": rough,
        "hf_pyramid_slope": old["hf_pyramid_slope"],
        "hf_pyramid_slope_inv": old["hf_pyramid_slope_inv"],
        "obstacles": obstacles,
        "stairs": stairs,
        "waves": HfWaveTerrainCfg(proportion=0.10, amplitude_range=(0.02, 0.15), num_waves=6,
                                  horizontal_scale=0.2),
        "perlin": HfPerlinNoiseTerrainCfg(proportion=0.10, height_range=(0.0, 0.18), octaves=4,
                                          scale=6.0, horizontal_scale=0.2, resolution=0.2),
        "steps": HfDiscreteObstaclesTerrainCfg(proportion=0.12, obstacle_height_mode="choice",
                                               obstacle_width_range=(1.0, 3.0),
                                               obstacle_height_range=(0.03, 0.15), num_obstacles=45,
                                               platform_width=3.0, horizontal_scale=0.2,
                                               square_obstacles=True),
    }
    share = {"flat": 0.12, "random_rough": 0.14, "hf_pyramid_slope": 0.08, "hf_pyramid_slope_inv": 0.08,
             "obstacles": 0.14, "stairs": 0.12, "waves": 0.10, "perlin": 0.10, "steps": 0.12}
    for k, v in subs.items():
        v.proportion = share[k]
    gen.sub_terrains = subs


def dhav1w_phase7_env_cfg(play: bool = False, stage: int | None = None,
                          history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase6b_env_cfg(play=play, stage=stage, role="student", history=history)
    R = cfg.rewards

    # ---- 1. terrain ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "random_rough" in gen.sub_terrains:
        _phase7_terrain(gen)

    # ---- 2. commands: observed full stick, rewarded safe target, yaw sweeps ----
    upgrade_to_phase7_command(
        cfg,
        rel_fullstick_envs=0.0 if play else _env_float("XT7_FULLSTICK", 0.30),
        fullstick_margin=0.5,
        rel_sweep_envs=0.0 if play else _env_float("XT7_SWEEP", 0.12),
    )
    cfg.commands[TARGET] = TargetCommandCfg(source="twist")
    if "twist_ref" in cfg.commands:
        cfg.commands["twist_ref"].source = TARGET
    for name, term in R.items():
        if (term.params or {}).get("command_name") == "twist":
            term.params = {**term.params, "command_name": TARGET}

    # ---- 5. extrinsics group (replaces the teacher-only privileged group) ----
    priv = cfg.observations.pop("privileged", None)
    critic = cfg.observations["critic"]
    terms = {}
    if priv is not None:
        terms.update({k: copy.deepcopy(v) for k, v in priv.terms.items()})
    for k in ("foot_contact", "height_scan"):
        if k in critic.terms:
            terms[k] = copy.deepcopy(critic.terms[k])
            terms[k].noise = None
    cfg.observations["extrinsics"] = ObservationGroupCfg(terms=terms, concatenate_terms=True,
                                                         enable_corruption=False)

    # ---- 3. stability ----
    R["cat_constraints"] = RewardTermCfg(
        func=p7r.cat_constraints, weight=-1.0,
        params={"cat_max": _env_float("XT7_CAT_MAX", 0.5), "ramp_steps": 24 * 300,
                "torque_asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})
    R["lateral_load_transfer"] = RewardTermCfg(
        func=p7r.lateral_load_transfer, weight=-1.0,
        params={"command_name": TARGET, "sensor_name": "wheels_ground_contact", "ltr_free": 0.6})

    # ---- 6. efficiency ----
    if "energy_eff" in R:
        R["energy_eff"].weight = 1.0

    if play:
        return cfg

    for term in cfg.events.values():
        if (term.params or {}).get("command_name") == "twist":
            term.params = {**term.params, "command_name": TARGET}

    # ---- 4. robustness ----
    cfg.events["leg_actuator_dr"] = EventTermCfg(
        func=leg_actuator_dr, mode="reset",
        params={"kp_range": (0.85, 1.15), "kd_range": (0.8, 1.2), "strength_range": (0.85, 1.1)})
    cfg.events["velocity_kick"] = EventTermCfg(
        func=mjlab_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(8.0, 14.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.7, 0.7), "yaw": (-0.8, 0.8)},
                "asset_cfg": SceneEntityCfg("robot")})

    # ---- 3b. stricter speed exam, seed fractions for the new columns ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "exam_kwargs": dict(EXAM_7), "seed_frac_by_terrain": dict(SEED_FRAC_7),
                    "seed_discount": 0.65}
    terrain = cfg.curriculum.get("terrain_levels")
    if terrain is not None:
        terrain.params = {**terrain.params,
                          "promote_ratio_by_terrain": {"stairs": 0.5, "steps": 0.7}}
    return cfg
