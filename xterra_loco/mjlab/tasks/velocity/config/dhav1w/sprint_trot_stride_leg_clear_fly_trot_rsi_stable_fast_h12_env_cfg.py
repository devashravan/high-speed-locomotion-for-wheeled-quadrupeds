"""SprintTrotStrideLegClearFlyTrotRsiStableFast: Rsi (model_39300's task) with
the stability fixes and the cheap speed levers of ``analysis/deep_39300/REPORT.md``
and a latency curriculum.

Why (model_39300, scenario sweep at vx 6.3, 103/114; ``posture_sweep.py``):

* Group H (10 kg, whole-robot COM +7/+7/+14 cm, three 250 N pushes, friction
  patches, 20 ms latency, noise): 6 falls, 5 of them roll; the trunk holds -13 to
  -24 deg of roll for seconds first. ``flat_orientation`` (-2.5 sin^2 of the
  tilt) charges 0.15 /s for 14 deg against ~10 /s of speed reward.
* The rear hips sit ~0.2 rad turned in on every terrain (half-track 0.12-0.13 m
  vs 0.1975 nominal): a narrow roll base. ``stance_width`` (min 0.17, -0.4) is cheap.
* Pitch reaches +11-12 deg ~2 s into every run while it accelerates to the command.
* Latency 20 / 30 ms self-collides (group G). Training delayed only the legs,
  1-4 physics steps (5-20 ms) resampled every step; the sweep holds one latency
  on every actuator, wheels included, for the whole run.
* Speed: wheels saturated, calf at its no-load edge, thigh at < 50 % of its
  speed and < 1/3 of its peak power; the speed cap sits at ~6 with 0.6-0.7 m/s of
  tracking error.

Changes vs Rsi (``sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg``):

Stability
  ``roll_attitude`` (new, :func:`mdp.roll_sin2`, weight ``ROLL_WEIGHT``): roll
  alone, every speed and terrain: 1.8 /s at 14 deg, 0.08 /s at 3 deg (cruise
  roll is ~1 deg, so the sprint pays almost nothing).
  ``stance_width``: min half-width 0.17 -> ``STANCE_MIN_HALF_WIDTH``, weight
  -0.4 -> ``STANCE_WIDTH_WEIGHT`` (rear legs at 0.125 m: 0.72 -> 1.76 /s).
  ``accel_pitch`` (new, :func:`mdp.accel_pitch`, weight ``ACCEL_PITCH_WEIGHT``):
  pitch beyond 5 deg while the robot lags its forward command by 0.5 -> 1.5 m/s
  (1.1 /s at 11 deg); cruise pitch is left to ``sprint_pitch``.
  ``payload``: ``corner_frac`` ``PAYLOAD_CORNER_FRAC`` of the carrying resets put
  the COM shift on a corner of its box (the sweep's stack case).

Latency
  Every actuator group, wheels included, delays its command by one lag per
  episode (``delay_hold_prob`` 1, buffers sized for ``LAG_CAPACITY`` steps):
  ``events["actuator_latency"]`` draws ``U{LAG_MIN .. L}`` at reset, with ``L``
  from ``curriculum["latency_levels"]``: ``LAG_START`` (20 ms, the old top) on
  the first call, one 5 ms step per ``LAG_STEPS_PER_LEVEL`` env steps, up to
  ``LAG_FINAL`` (35 ms, a margin over the sweep's 30 ms). Delay is training
  randomisation only: not in ``deploy.yaml``, and the actuators' gains, limits
  and models are untouched.

Speed (HOUND, Shin et al. arXiv 2312.17507: penalties that grow with speed made
the robot give up tracking; they raised the tracking weights)
  ``tracking_weights`` gain 0.5 -> ``TRACKING_GAIN`` (x1.84 instead of x1.42 at a
  6.0 m/s cap).
  ``leg_torque_soft_limit``: the 97 % sprint relaxation on every terrain instead
  of flat only (the thighs have the headroom). The no-load-speed and joint-limit
  penalties (hardware safety) are unchanged.

Actor observations, actions, network and deploy contract unchanged: model_39300
resumes.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg,
)

# stability
ROLL_WEIGHT = -30.0  # x sin^2(roll): 1.8 /s at 14 deg, 0.08 /s at 3 deg
STANCE_MIN_HALF_WIDTH = 0.18  # [m] (was 0.17; nominal 0.1975)
STANCE_WIDTH_WEIGHT = -0.8  # (was -0.4)
ACCEL_PITCH_WEIGHT = -100.0  # x (|pitch| - 5 deg)^2 [rad^2]: 1.1 /s at 11 deg
ACCEL_PITCH_BAND = 0.0873  # [rad] = 5 deg
PAYLOAD_CORNER_FRAC = 0.3
# latency [physics steps of 5 ms]
LAG_MIN = 1
LAG_START = 4  # 20 ms: the old top
LAG_FINAL = 7  # 35 ms: margin over the sweep's 30 ms
LAG_CAPACITY = 8  # buffer size (the curriculum stays below it)
LAG_STEPS_PER_LEVEL = 6000  # env steps (250 iterations of 24 steps)
# speed
TRACKING_GAIN = 1.0  # (was 0.5)


def _episode_latency_actuators(cfg: ManagerBasedRlEnvCfg) -> None:
    """Every actuator group delayed by up to ``LAG_CAPACITY`` steps, the lag held
    for the episode (set by ``events["actuator_latency"]``)."""
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(
        dataclasses.replace(a, delay_min_lag=0, delay_max_lag=LAG_CAPACITY, delay_hold_prob=1.0,
                            delay_update_period=0)
        for a in art.actuators
    )
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg(play=play)
    R = cfg.rewards

    # --- stability ---
    assert "roll_attitude" not in R and "accel_pitch" not in R
    R["roll_attitude"] = RewardTermCfg(func=xr.roll_sin2, weight=ROLL_WEIGHT)
    R["accel_pitch"] = RewardTermCfg(
        func=xr.accel_pitch, weight=ACCEL_PITCH_WEIGHT,
        params={"command_name": "twist", "band_rad": ACCEL_PITCH_BAND},
    )
    R["stance_width"].weight = STANCE_WIDTH_WEIGHT
    R["stance_width"].params["min_half_width"] = STANCE_MIN_HALF_WIDTH
    if "payload" in cfg.events:  # not in the play cfg
        cfg.events["payload"].params["corner_frac"] = PAYLOAD_CORNER_FRAC

    # --- latency ---
    _episode_latency_actuators(cfg)
    cfg.events["actuator_latency"] = EventTermCfg(
        func=xdr.actuator_latency, mode="reset",
        params={"min_lag": LAG_MIN, "default_max_lag": LAG_START},
    )
    if cfg.curriculum is not None:
        cfg.curriculum["latency_levels"] = CurriculumTermCfg(
            func=curriculums.latency_levels,
            params={"start_max_lag": LAG_START, "final_max_lag": LAG_FINAL,
                    "steps_per_level": LAG_STEPS_PER_LEVEL},
        )
    assert LAG_FINAL < LAG_CAPACITY

    # --- speed ---
    if cfg.curriculum is not None and "tracking_weights" in cfg.curriculum:
        cfg.curriculum["tracking_weights"].params["gain"] = TRACKING_GAIN
    terrains = tuple(cfg.scene.terrain.terrain_generator.sub_terrains)
    R["leg_torque_soft_limit"].params["relax_terrains"] = terrains
    return cfg
