"""dhav1w ``phase8`` env: imitation-relaxation gait + terrain-local speed + straight-line hold.

Built on Phase7b (same blind 60 x 24 actor vector, 16 actions, deploy contract,
adaptive PPO with extrinsics regression, CaT, symmetry). See ``docs/phase8.md``.

1. Gait (IRRL, ``mdp/phase8.py``): reference TROT from the gait clock and the
   command; ``gait_imitation`` (IRRL's r_m) and ``gait_clock_contact`` replace
   Phase7b's bound contact prior. ``imitation_relaxation`` holds the imitation
   weights for ``XT8_IMIT_ITERS`` iterations, then relaxes them over
   ``XT8_RELAX_ITERS`` while the efficiency weights rise.
2. Speed target follows the ground under the robot (local cap); the exam scores
   the shortfall against it; full-stick lane observes up to ``XT8_STICK_MAX``.
3. Heading: straight lane (30 % of forward segments, exactly (vx, 0, 0), 6-12 s,
   no heading controller) + ``straight_line_hold`` + ``straight_yaw_rate``.
   Heading-controller share 0.45 -> 0.25.
4. Terrain: 13 columns (Phase7b: 9): + washboard, rubble, side slopes, ridges;
   taller obstacles and bumps on the top rows.
5. Speed grid: fresh seed (no 0.5 m/s floors carried over), floor 0.8 m/s,
   0.15 m/s per passed exam, exams need 12k steps / 40 episodes.
6. Stability: CaT back to full strength at speed; pushes at speed 0.5x -> 0.8x;
   wider actuator randomization; kicks every 6-12 s.
7. Efficiency: ``cot_excess`` + ``energy_eff`` weight rising in the relaxation.
"""

from __future__ import annotations

import copy
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import HfPerlinNoiseTerrainCfg, HfRandomUniformTerrainCfg, HfWaveTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase8 as p8
from xterra_loco.mjlab.terrains import HfProfileTerrainCfg

from .phase7_env_cfg import TARGET
from .phase7b_env_cfg import EXAM_7B, dhav1w_phase7b_env_cfg

REF = "twist_ref"          # accel-limited view of the target (Phase6b)
EXAM_8 = {**EXAM_7B, "hi_fall_up": 0.05, "hi_fall_down": 0.12, "hard_fall_frac": 0.25,
          "lo_fall_up": 0.06, "lo_fall_down": 0.15}
SEED_FRAC_8 = {"flat": 1.0, "random_rough": 0.9, "hf_pyramid_slope": 0.8, "hf_pyramid_slope_inv": 0.8,
               "obstacles": 0.6, "stairs": 0.3, "waves": 0.7, "perlin": 0.75, "steps": 0.6,
               "washboard": 0.8, "rubble": 0.6, "side_slope": 0.7, "ridges": 0.6}
SHARE_8 = {"flat": 0.14, "random_rough": 0.10, "hf_pyramid_slope": 0.07, "hf_pyramid_slope_inv": 0.07,
           "obstacles": 0.09, "stairs": 0.08, "waves": 0.07, "perlin": 0.07, "steps": 0.08,
           "washboard": 0.06, "rubble": 0.06, "side_slope": 0.06, "ridges": 0.05}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def phase8_gait() -> str:
    g = os.environ.get("XT8_GAIT", "trot").lower()
    if g not in ("trot", "bound"):
        raise ValueError(f"XT8_GAIT must be trot or bound, got {g!r}")
    return g


def phase8_gait_freq() -> tuple[float, float, float, float]:
    return (p8.GAIT8_F0, p8.GAIT8_K, p8.GAIT8_F_MIN, p8.GAIT8_F_MAX)


def _phase8_terrain(gen) -> None:
    subs = dict(gen.sub_terrains)
    if "obstacles" in subs:
        subs["obstacles"] = copy.deepcopy(subs["obstacles"])
        subs["obstacles"].obstacle_height_range = (0.02, 0.18)
    if "perlin" in subs:
        subs["perlin"] = copy.deepcopy(subs["perlin"])
        assert isinstance(subs["perlin"], HfPerlinNoiseTerrainCfg)
        subs["perlin"].height_range = (0.0, 0.22)
    subs["washboard"] = HfWaveTerrainCfg(amplitude_range=(0.01, 0.07), num_waves=16, horizontal_scale=0.2)
    subs["rubble"] = HfRandomUniformTerrainCfg(noise_range=(0.02, 0.18), noise_step=0.01,
                                               downsampled_scale=0.6, horizontal_scale=0.2,
                                               scale_with_difficulty=True)
    subs["side_slope"] = HfProfileTerrainCfg(kind="side_slope", slope_range=(0.03, 0.27), wavelength=8.0,
                                             noise_range=(0.0, 0.03))
    subs["ridges"] = HfProfileTerrainCfg(kind="ridges", ridge_height_range=(0.02, 0.11),
                                         ridge_width_range=(0.4, 0.8), ridge_gap_range=(0.8, 2.5),
                                         noise_range=(0.0, 0.02))
    for k, v in subs.items():
        v.proportion = SHARE_8.get(k, 0.05)
    gen.sub_terrains = subs
    if hasattr(gen, "num_cols"):
        gen.num_cols = len(subs)


def dhav1w_phase8_env_cfg(play: bool = False, stage: int | None = None,
                          history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase7b_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    gait = phase8_gait()

    # ---- 4. terrain ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "random_rough" in gen.sub_terrains:
        _phase8_terrain(gen)

    # ---- 1-3. command: gait clock, local cap, straight lane ----
    old = cfg.commands["twist"]
    p8.upgrade_to_phase8_command(
        cfg,
        gait=gait,
        gait_freq=phase8_gait_freq(),
        local_cap=True,
        exam_shortfall_only=True,
        stick_max=0.0 if play else _f("XT8_STICK_MAX", 6.5),
        rel_straight_envs=0.0 if play else _f("XT8_STRAIGHT", 0.30),
        rel_heading_envs=old.rel_heading_envs if play else 0.25,
        heading_jump=0.0 if play else 0.4,
    )
    # trot: mirrored phase = phase + pi, so the obs term mirrors with a sign flip (rl/symmetry.py)
    term_name = "gait_phase_trot" if gait == "trot" else "gait_phase"
    cfg.observations["gait_phase"] = ObservationGroupCfg(
        terms={term_name: ObservationTermCfg(func=p8.gait_phase_obs8, params={"command_name": "twist"})},
        concatenate_terms=True, enable_corruption=False)

    # ---- 1. imitation-relaxation gait terms ----
    R.pop("bound_gait_clock", None)
    w_im0, w_im1 = _f("XT8_IMIT_W", 3.0), _f("XT8_RELAX_W", 0.75)
    gate = {"v_on": 3.0, "v_full": 3.6}
    R["gait_imitation"] = RewardTermCfg(
        func=p8.gait_imitation, weight=w_im0,
        params={"ref_command": REF, "clock_command": "twist", **gate})
    R["gait_clock_contact"] = RewardTermCfg(
        func=p8.gait_clock_contact, weight=1.0,
        params={"ref_command": REF, "clock_command": "twist", **gate})
    jp = R.get("joint_pos_penalty")
    if jp is not None and "relax" in (jp.params or {}):
        jp.params = {**jp.params, "relax": 0.85}      # the reference gait leaves the nominal pose

    # ---- 3. heading ----
    R["straight_line_hold"] = RewardTermCfg(
        func=p8.straight_line_hold, weight=_f("XT8_STRAIGHT_W", 2.0), params={"command_name": "twist"})
    R["straight_yaw_rate"] = RewardTermCfg(
        func=p8.straight_yaw_rate, weight=-2.0, params={"command_name": TARGET})

    # ---- 6. stability ----
    cat = R.get("cat_constraints")
    if cat is not None:
        cat.params = {**cat.params, "speed_scale": 1.0}

    # ---- 7. efficiency ----
    R["cot_excess"] = RewardTermCfg(func=p8.cot_excess, weight=-0.1, params={"command_name": TARGET})

    if play:
        return cfg

    # No terrain levels are carried from the donor (13 columns): start spread over the lower rows
    # instead of all on row 0 (20 promotions = ~1300 iterations before the top rows are seen).
    if cfg.scene.terrain is not None:
        cfg.scene.terrain.max_init_terrain_level = int(_f("XT8_INIT_LEVEL", 10))

    push = cfg.events.get("push_force")
    if push is not None and "lo_scale" in (push.params or {}):
        push.params = {**push.params, "lo_scale": 0.8, "cooldown_scale": 1.5}
    dr = cfg.events.get("leg_actuator_dr")
    if dr is not None:
        dr.params = {**dr.params, "kp_range": (0.8, 1.2), "kd_range": (0.75, 1.25), "strength_range": (0.8, 1.1)}
    kick = cfg.events.get("velocity_kick")
    if kick is not None:
        kick.interval_range_s = (6.0, 12.0)

    # ---- 5. speed grid: explicit seed, faster exams ----
    speed = cfg.curriculum["speed_levels"]
    inner = speed.func
    speed.func = p8.speed_grid_seeded
    speed.params = {**speed.params, "inner": inner, "seed_base": _f("XT8_SEED_BASE", 3.6),
                    "seed_frac_by_terrain": dict(SEED_FRAC_8), "seed_discount": 1.0, "bin_decay": 0.15,
                    "x_min": 0.8, "step": 0.15, "min_count": 12000, "min_episodes": 40,
                    "exam_kwargs": dict(EXAM_8)}
    terrain = cfg.curriculum.get("terrain_levels")
    if terrain is not None:
        by = dict((terrain.params or {}).get("promote_ratio_by_terrain") or {})
        by.update({"ridges": 0.7, "rubble": 0.7})
        terrain.params = {**terrain.params, "promote_ratio_by_terrain": by}

    # ---- 1. IRRL schedule: imitation, then relaxation ----
    cfg.curriculum["imitation_relaxation"] = CurriculumTermCfg(
        func=p8.imitation_relaxation,
        params={"schedule": {"gait_imitation": (w_im0, w_im1),
                             "gait_clock_contact": (1.0, 0.5),
                             "energy_eff": (1.0, 1.5),
                             "cot_excess": (-0.1, -0.4)},
                "hold_iters": int(_f("XT8_IMIT_ITERS", 1000)),
                "relax_iters": int(_f("XT8_RELAX_ITERS", 1500)),
                "steps_per_iter": 24})
    return cfg
