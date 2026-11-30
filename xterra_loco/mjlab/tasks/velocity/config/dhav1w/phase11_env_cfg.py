"""dhav1w ``phase11`` env: speed stage, continued from ``p8_4400_mirror``. See ``docs/phase11.md``.

Same deploy contract as Phase8/10 (blind 60 x 24 actor vector, 16 actions, one
TorchScript file with its own gait clock and the mirror). Built on the Phase10
env; what changes:

1. Terrain: every row at one medium difficulty (0.4-0.6: obstacles ~10 cm,
   rough ~6 cm, slopes ~13 deg, stairs ~10 cm), 10 rows, no terrain-level
   curriculum. Spawn shares: flat 0.25 + rough 0.20; stairs, rubble, ridges 0.03.
2. Speed: one limit per terrain type (``speed_cells11``), fall bars on the
   probability of a fall during a 15 s run at the limit (raise < 2 %, lower > 5 %,
   at once > 12 %), 0.25 m/s steps, ceilings 9.5 / 9.0 / 8.0 m/s; full-stick lane
   up to 9 m/s on every terrain, flat included.
3. Running starts (25 % of resets) and commands near the current speed (25 % of
   mid-episode segments). Episodes 20 s (was 30).
4. Gait: clock to 5.2 Hz; trot imitation faded out at 5.5 -> 7.0 m/s;
   ``stance_retraction`` up to 4.5 m/s of leg sweep; new ``swing_protraction``;
   ``easy_sprint`` on flat and rough (was flat only).
5. Two-stage penalties (``penalty_stages``): the speed-growing penalties start at
   half strength and return to their Phase10 values between iterations 2000 and 3500.
6. Pushes at full strength at every speed (Phase8/10 used 0.8 at speed).
"""

from __future__ import annotations

import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase11 as p11

from .env_cfgs import AXLE_SITES
from .phase7_env_cfg import TARGET
from .phase10_env_cfg import SENSOR, WHEELS, dhav1w_phase10_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def gait_freq11() -> tuple[float, float, float, float]:
    """Clock f = clip(1.6 + 0.4 |vx|, 2.0, f_max): unchanged up to 6 m/s, 5.2 Hz at 9 m/s."""
    return (1.6, 0.40, 2.0, _f("XT11_F_MAX", 5.2))


SHARE_11 = {"flat": 0.25, "random_rough": 0.20, "hf_pyramid_slope": 0.06, "hf_pyramid_slope_inv": 0.06,
            "obstacles": 0.10, "stairs": 0.03, "waves": 0.05, "perlin": 0.06, "steps": 0.05,
            "washboard": 0.04, "rubble": 0.03, "side_slope": 0.04, "ridges": 0.03}
X_MAX_11 = {"*": 8.0, "flat": 9.5, "random_rough": 9.0, "stairs": 1.0}
ROWS_11 = 10

# term -> {"weight" | param: (stage A, final)}; final = the Phase10 value
PENALTY_STAGES_11 = {
    "ang_vel_xy": {"gain": (1.0, 2.0)},
    "flat_orientation": {"gain": (0.5, 1.0)},
    "straight_yaw_rate": {"gain": (1.0, 2.0)},
    "cot_excess": {"weight": (-0.15, -0.4)},
    "energy_eff": {"weight": (0.75, 1.5)},
    "wheel_brake": {"weight": (-1.5e-3, -3.0e-3)},
    "joint_torques": {"weight": (-1.0e-5, -2.0e-5)},
    "action_rate": {"relax": (0.9, 0.8)},
    "smoothness": {"relax": (0.9, 0.8)},
}


def difficulty11() -> tuple[float, float]:
    return (_f("XT11_DIFF_LO", 0.4), _f("XT11_DIFF_HI", 0.6))


def exam11_kwargs() -> dict:
    return {"fall_up": _f("XT11_FALL_UP", 0.02), "fall_down": _f("XT11_FALL_DOWN", 0.05),
            "fall_hard": _f("XT11_FALL_HARD", 0.12), "promote_rel": 0.15, "abs_up_at_roll": 0.5,
            "abs_up_slope": 0.08, "demote_rel": 0.35, "abs_down_margin": 0.6, "roll_limit": 3.4}


def dhav1w_phase11_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase10_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards

    # ---- 1. terrain: one medium difficulty ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "random_rough" in gen.sub_terrains:
        gen.difficulty_range = difficulty11()
        gen.num_rows = int(_f("XT11_ROWS", ROWS_11))
        if not play:
            for k, v in gen.sub_terrains.items():
                v.proportion = SHARE_11.get(k, v.proportion)
            cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1

    # ---- 2-3. command: clock to 5.2 Hz, full stick to 9 m/s everywhere, near-speed lane ----
    p11.upgrade_to_phase11_command(
        cfg, gait_freq=gait_freq11(),
        **({} if play else {"stick_max": _f("XT11_STICK_MAX", 9.0), "fullstick_exclude": (),
                            "rel_near_envs": _f("XT11_NEAR", 0.25)}))
    ref = cfg.commands.get("twist_ref")
    if ref is not None:
        cfg.commands["twist_ref"] = p11.RunningStartReferenceCfg(
            **{f.name: getattr(ref, f.name) for f in dataclasses.fields(ref)})

    # ---- 4. gait at speed ----
    gate = {"command_name": TARGET, "v0": 3.0, "v1": 3.5}
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    sr = R.get("stance_retraction")
    if sr is not None:
        sr.params = {**sr.params, "max_rate": _f("XT11_RETRACT_MAX", 4.5)}
    R["swing_protraction"] = RewardTermCfg(
        func=p11.swing_protraction, weight=_f("XT11_PROTRACT_W", 0.5),
        params={"sensor_name": SENSOR, "site_cfg": axles, "max_rate": 4.0, **gate})
    im = R.get("gait_imitation")
    if im is not None:
        R["gait_imitation"] = RewardTermCfg(
            func=p11.fade_above, weight=im.weight,
            params={"inner": im.func, "inner_params": dict(im.params), "command_name": "twist_ref",
                    "v_off0": _f("XT11_IMIT_OFF0", 5.5), "v_off1": _f("XT11_IMIT_OFF1", 7.0)})
    R.pop("flat_sprint", None)
    R["easy_sprint"] = RewardTermCfg(
        func=p11.easy_sprint, weight=_f("XT11_SPRINT_W", 1.5),
        params={"command_name": "twist", "terrains": ("flat", "random_rough"), "v_floor": 3.0,
                "cmd_min": 3.5, "v_ceiling": 9.5})
    # tracking kernels a little wider for 6-9 m/s commands
    for name, smax in (("track_lin_vel_x", 1.25), ("track_avg_lin_vel_xy", 1.0)):
        t = R.get(name)
        if t is not None:
            t.params = {**t.params, "std_max": smax}

    # ---- 5. stage-A penalty values (penalty_stages moves them back to Phase10's) ----
    for name, spec in PENALTY_STAGES_11.items():
        t = R.get(name)
        if t is None:
            continue
        for key, (v0, _v1) in spec.items():
            if key == "weight":
                t.weight = v0
            else:
                t.params = {**t.params, key: v0}

    if play:
        return cfg

    cfg.episode_length_s = _f("XT11_EPISODE_S", 20.0)

    # ---- 6. pushes at full strength at speed; running starts ----
    push = cfg.events.get("push_force")
    if push is not None and "lo_scale" in (push.params or {}):
        push.params = {**push.params, "lo_scale": 1.0, "cooldown_scale": 1.25}
    cfg.events["running_start"] = EventTermCfg(
        func=p11.running_start, mode="reset",
        params={"prob": _f("XT11_RUN_START", 0.25), "frac_range": (0.3, 1.0), "command_name": "twist",
                "wheel_cfg": SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)})

    # ---- 2. curriculum: per-terrain limits, penalty stages; no terrain levels ----
    for name in ("terrain_levels", "imitation_relaxation", "actual_speed"):
        cfg.curriculum.pop(name, None)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=p11.speed_cells11,
        params={"command_name": "twist", "x_min": 0.8, "x_reverse": 1.0,
                "x_max_by_terrain": dict(X_MAX_11), "seed_by_terrain": dict(p11.SEED_11),
                "step_up": _f("XT11_STEP", 0.25), "step_down": _f("XT11_STEP", 0.25),
                "min_exposure_s": _f("XT11_EXAM_S", 4000.0), "min_scored_s": 1000.0, "run_s": 15.0,
                "cooldown_steps": 720, "demote_strikes": 2, "exam_kwargs": exam11_kwargs()})
    cfg.curriculum["penalty_stages"] = CurriculumTermCfg(
        func=p11.penalty_stages,
        params={"schedule": {k: dict(v) for k, v in PENALTY_STAGES_11.items()},
                "hold_iters": int(_f("XT11_STAGE_A", 2000)), "ramp_iters": int(_f("XT11_STAGE_RAMP", 1500)),
                "steps_per_iter": 24})
    return cfg
