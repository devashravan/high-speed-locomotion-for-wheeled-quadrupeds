"""Blind speed and robustness fine-tuning on flat, uneven and 10 cm obstacle terrain."""

from dataclasses import fields, replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import HfWaveTerrainCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import get_spec
from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensorCfg
from xterra_loco.mjlab.sim.rk4 import RungeKuttaCfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards
from xterra_loco.mjlab.tasks.velocity.mdp.contact_terminations import episode_contact
from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import mounted_box_payload

from .phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg


def dhav1w_phase5_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase4_track2_env_cfg(play=play, stage=5)
    opt = get_spec().option
    old_dt = cfg.sim.mujoco.timestep
    step_dt = old_dt * cfg.decimation
    cfg.sim.mujoco = RungeKuttaCfg(**{
        f.name: getattr(cfg.sim.mujoco, f.name) for f in fields(cfg.sim.mujoco)
        if f.name != "integrator"
    })
    for name in ("timestep", "impratio", "iterations", "ls_iterations", "tolerance",
                 "ls_tolerance", "ccd_iterations"):
        setattr(cfg.sim.mujoco, name, getattr(opt, name))
    cfg.decimation = round(step_dt / opt.timestep)
    robot = cfg.scene.entities["robot"]
    ratio = old_dt / opt.timestep
    actuators = tuple(replace(a, delay_min_lag=round(a.delay_min_lag * ratio),
                              delay_max_lag=round(a.delay_max_lag * ratio))
                      for a in robot.articulation.actuators)
    cfg.scene.entities["robot"] = replace(robot, articulation=replace(robot.articulation,
                                                                       actuators=actuators))

    sensors = []
    for sensor in cfg.scene.sensors:
        if sensor.name in ("self_contact", "trunk_ground_touch"):
            args = {f.name: getattr(sensor, f.name) for f in fields(sensor)}
            # A single latched bit per env covers every substep until reset, including
            # multiple simultaneous contacts whose resultant force could vanish.
            args.update(history_length=0)
            sensor = EpisodeContactSensorCfg(**args)
        elif getattr(sensor, "history_length", 0) > 0 and hasattr(sensor, "fields"):
            sensor = replace(sensor, history_length=cfg.decimation)
        sensors.append(sensor)
    cfg.scene.sensors = tuple(sensors)
    for term, sensor_name in (("self_collision", "self_contact"),
                              ("base_contact", "trunk_ground_touch")):
        cfg.terminations[term] = TerminationTermCfg(func=episode_contact,
                                                   params={"sensor_name": sensor_name})

    gen = cfg.scene.terrain.terrain_generator
    terrain = gen.sub_terrains
    blocks = replace(terrain["obstacles"], obstacle_height_mode="fixed",
                     obstacle_height_range=(0.04, 0.10), proportion=0.15)
    gen.sub_terrains = {
        "flat": replace(terrain["flat"], proportion=0.40),
        "random_rough": replace(terrain["random_rough"], proportion=0.20,
                                scale_with_difficulty=True, noise_range=(0.0, 0.10)),
        "waves": HfWaveTerrainCfg(proportion=0.15, amplitude_range=(0.015, 0.05),
                                  num_waves=8, horizontal_scale=0.2, border_width=0.4),
        "obstacles": blocks,
        "blocks_10cm": replace(blocks, proportion=0.10, obstacle_height_range=(0.10, 0.10)),
    }
    cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1

    twist = cfg.commands["twist"]
    # Sample terrain-appropriate requests. The same visible request is what PPO scores.
    twist.terrain_target_caps = {}
    twist.turn_accel_budget = 0.0
    twist.straight_above_vx = 6.0
    cfg.curriculum.pop("terrain_target_caps", None)
    if not play:
        twist.forward_exam_tile = "flat"
        twist.terrain_speed_caps = {"obstacles": 5.0, "blocks_10cm": 4.5,
                                    "random_rough": 7.5, "waves": 7.5}
        twist.rel_dash_envs = 0.35
        twist.dash_cap_band = 0.0
        twist.dash_range = (5.5, 8.5)
        twist.rel_sprint_envs = 0.30
        twist.sprint_terrains = ("flat", "random_rough", "waves")
        twist.sprint_range = (5.5, 8.5)
        twist.sprint_turn_frac = 0.30
        twist.sprint_turn_wz = (0.12, 0.40)
        push = cfg.events["push_force"]
        push.params.update(force_magnitude=(250.0, 250.0), duration_s=(0.1, 0.1),
                           lateral_frac=1.0)
        inertia = cfg.events["base_inertia"]
        inertia.func = mounted_box_payload
        inertia.params = dict(asset_cfg=inertia.params["asset_cfg"], max_mass=10.0,
                              half_size=(0.10, 0.08, 0.05), offset_limits=(0.07, 0.07, 0.14),
                              unloaded_fraction=0.40, corner_fraction=0.20)
        cfg.rewards["soup_reference"] = RewardTermCfg(
            func=rewards.soup_reference, weight=0.5,
            params={"decay_steps": 12000, "command_name": "twist"},
        )
    cfg.rewards["wheel_clearance_fore_aft"].params["d_safe"] = 0.29
    cfg.rewards["energy_eff"].params["_relax"] = 0.85
    return cfg
