"""dhav1w ``phase3_robust`` env: Turn + long stairs, a bars column, the dash lane, a 3x brake penalty.

Registered as ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust``. Builds on
:func:`.phase3_turn_env_cfg.dhav1w_phase3_turn_env_cfg`.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.terrains import BoxBarsTerrainCfg

from .phase3_turn_env_cfg import dhav1w_phase3_turn_env_cfg

# Design and evidence: docs/run4_robust_design.md. The Turn run fixed the corridor and the push
# but lost stairs (15800: 4/18 probe falls), hurdles (17000 stalls on the 12 cm bars) and, in
# most checkpoints, the dash (29 of 31 slower than 14799's 19.46 s).
_ROBUST_STAIR_MAX_STEPS = 12
"""Risers per staircase at difficulty 1 (was 4). The suite's stairs scenes are 64 consecutive
10 cm risers with 0.2 m treads and every probe fall of Run 3 happens 35-40 risers in; the exam
rows (>= 13) now hold 9-12 risers of 9.8-12 cm. Hill width at the top: 11 x 0.2 x 2 + 1.2 =
5.6 m, one hill per 24 m tile."""
_ROBUST_BARS = dict(proportion=0.10, bar_height_range=(0.04, 0.15), bar_depth_range=(0.05, 0.10),
                    spacing_range=(1.5, 2.5))
"""The course's hurdles: 12 cm x 5 cm bars 2 m apart (18 cm in HARD). Row 10 of 20 = 0.098 m."""
_ROBUST_PROPORTIONS = {"flat": 0.30, "random_rough": 0.175, "hf_pyramid_slope": 0.025,
                       "hf_pyramid_slope_inv": 0.025, "obstacles": 0.175, "stairs": 0.20, "bars": 0.10}
"""Spawn shares (one column per sub-terrain in curriculum mode). No evaluator scene has a slope;
the suite and course are stairs, blocks, bars, uneven ground, drops, pushes and the corridor."""
_ROBUST_BARS_CAP = (1.5, 3.0)
_ROBUST_BARS_EXAM_ROW = 10
_DASH_FRAC = 0.25
"""Share of the flat-spawned envs (~7.5 % of the fleet) in the dash lane."""
_DASH_RANGE = (5.0, 6.0)
_DASH_WINDOW_S = 18.0
"""Dash metric window: 100 m at 14799's 5.14 m/s is 19.5 s; 18 s from the standing start."""
_ROBUST_SPRINT_TURN_FRAC = 0.20
"""Was 0.35 in Run 3: more straight sprint samples; the normal lane turns under the same budget."""
_ROBUST_WHEEL_BRAKE_W = -3e-3
"""Was -1e-3 (logged -0.008 fleet-wide, ~-0.04 per sprint step). Two front wheels dragged at
110 N and a 2 m/s skid now cost ~1.3 per step against the ~1.0 per step that 0.5 m/s more
cruise pays through sprint_speed: the nose-down dragging gait (16600: 4.92 m/s, front wheels
never airborne, pitch 15 deg) loses to the trot (13500: 5.63 m/s, pitch 2 deg)."""


def dhav1w_phase3_robust_env_cfg(play: bool = False, stage: int | None = None) -> ManagerBasedRlEnvCfg:
    """Phase3-Turn + (Run 4) staircases of up to 12 risers, a bars column (the course's hurdles),
    a dash lane that holds a 5-6 m/s command from the standing start of every episode and logs
    the mean speed of its first 18 s, fewer turning sprint envs, a 3x brake penalty on dragged
    wheels and no bound reward (the fast gait is the trot). Obs groups, actions, the actor and
    deploy.yaml are unchanged, so a Turn checkpoint resumes into it (the runner keeps every
    env's terrain level across the 6 -> 7 column change)."""
    cfg = dhav1w_phase3_turn_env_cfg(play=play, stage=stage)
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    subs["stairs"] = dataclasses.replace(subs["stairs"], max_steps=_ROBUST_STAIR_MAX_STEPS)
    subs["bars"] = BoxBarsTerrainCfg(**_ROBUST_BARS)
    for name, prop in _ROBUST_PROPORTIONS.items():
        subs[name] = dataclasses.replace(subs[name], proportion=prop)
    gen.sub_terrains = subs
    tw = cfg.commands["twist"]
    tw.terrain_target_caps = {**tw.terrain_target_caps, "bars": _ROBUST_BARS_CAP[0]}
    if not play:
        tw.rel_dash_envs = _DASH_FRAC
        tw.dash_range = _DASH_RANGE
        tw.dash_terrains = ("flat",)
        tw.dash_window_s = _DASH_WINDOW_S
        tw.sprint_turn_frac = _ROBUST_SPRINT_TURN_FRAC
        tw.sprint_terrains = tuple(tw.sprint_terrains) + ("bars",)
        caps_term = cfg.curriculum["terrain_target_caps"]
        caps_term.params = {
            **caps_term.params,
            "caps": {**caps_term.params["caps"], "bars": _ROBUST_BARS_CAP},
            "exam_min_row": {**caps_term.params["exam_min_row"], "bars": _ROBUST_BARS_EXAM_ROW},
        }
    R = cfg.rewards
    R["wheel_brake"].weight = _ROBUST_WHEEL_BRAKE_W
    R.pop("bound_gait", None)
    return cfg
