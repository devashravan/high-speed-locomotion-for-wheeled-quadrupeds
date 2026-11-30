"""dhav1w ``phase16e`` env: p16d_1600 continued, aimed at its sweep failures. See ``docs/phase16e.md``.

Built on the Phase16d env (walking cap, backward lane, posture, knees, yaw hold, 7 m/s ceiling).
Changes:

A. Blocks trained at speed: the blocks tile's speed limit is floored at 3 m/s (it sat at its 0.8 m/s
   floor for all of Phase16c / 16d); its spawn share 0.08 -> 0.14 (flat 0.45 -> 0.39); its payload
   chance 50 % -> 15 % (the exam saw falls with a payload); the full terrain mix from iteration 0.
B. Swing lift 11 cm on the tiles with 10 cm features (blocks, steps, curbs, obstacles, ridges,
   rubble) from 1-2 m/s, in the gait and knee references (6 cm elsewhere).
C. Leg joint speed: the reserve cost from 0.8 of rated speed (was 0.85), weight -3 (was -1);
   p16d_1600 hit 1.28-1.44x rated on rough ground and 1.43x in the 30 ms latency self-collision.
   (Actuator delay in training is already 5-35 ms.)
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16e as p16e

from .phase16d_env_cfg import dhav1w_phase16d_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16e_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16d_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    lift_rough = _f("XT16E_LIFT_ROUGH", 0.11)

    # ================= B. swing lift on rough tiles =================
    for name, func in (("gait_imitation", p16e.gait_imitation16e), ("knee_imitation", p16e.knee_imitation16e)):
        t = R[name]
        t.func = func
        t.params = {**t.params, "lift_rough": lift_rough, "lift_v0": 1.0, "lift_v1": 2.0}

    # ================= C. leg joint speed =================
    if "leg_speed_reserve" in R:
        R["leg_speed_reserve"].weight = _f("XT16E_LEG_SPEED_W", -3.0)
        R["leg_speed_reserve"].params = {**R["leg_speed_reserve"].params, "u0": _f("XT16E_LEG_SPEED_U0", 0.8)}

    # ================= A. blocks: payload chance =================
    pay = cfg.events.get("sweep_payload")
    if pay is not None:
        pbt = dict(pay.params.get("prob_by_terrain") or {})
        pbt["blocks"] = _f("XT16E_BLOCKS_PAYLOAD", 0.15)
        pay.params = {**pay.params, "prob_by_terrain": pbt}

    if play:
        return cfg

    # ================= A. blocks: speed floor and share =================
    sp = cfg.curriculum["speed_levels"]
    floor = _f("XT16E_BLOCKS_FLOOR", 3.0)
    sp.func = p16e.speed_cells16e
    sp.params = {**sp.params, "floor_by_terrain": {"blocks": floor}}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        shares = dict(ts.params["base_shares"])
        blocks = _f("XT16E_BLOCKS_SHARE", 0.14)
        shares["flat"] = max(0.2, shares.get("flat", 0.45) - (blocks - shares.get("blocks", 0.08)))
        shares["blocks"] = blocks
        ts.params = {**ts.params, "base_shares": shares, "sprint_shares": None}
    return cfg
