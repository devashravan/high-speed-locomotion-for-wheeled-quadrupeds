"""dhav1w ``phase16f`` env: p16e_700 continued. See ``docs/phase16f.md`` and ``mdp/phase16f.py``.

Built on the Phase16e env (rough-tile swing lift, blocks floor, leg speed reserve, and everything
from 16b-16d), so p16e_700's network, terrains and speed grid carry over. Changes:

1. Wheels: policy cap 38 -> 39.5 rad/s (``phase16f_rl_cfg.py``); speed cost from 38 (was 36);
   CaT from 39 reaching its maximum at 40 (was 38.5 -> 41.5); a steep penalty from 39.5 so the
   measured wheel speed stays at or under XTerra's 40.
2. Adaptive speed on rough tiles: blocks / steps limited to 3 m/s, curbs / obstacles / ridges /
   rubble to 3.5; on those tiles 60 % of forward segments show the actor a fast command (4-7.5 m/s,
   the evaluator's "max") while the rewards track the tile's limit, so it slows down by feel and
   steps over with the legs (gait imitation at <= 3 m/s strides).
3. Launch posture: 25 % of episodes stand 0.5-1.5 s and then step to 3-7.5 m/s (as every evaluator
   run starts); a hard ride-height floor (0.37 m, 3x for 1.5 s after the launch) against the launch
   squat (0.44 -> 0.31 m, trunk contact with 20 kg) and the step crouch; heavy payloads more often
   on flat (the pay20 ladder).
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16f as p16f

from .phase10_env_cfg import WHEELS
from .phase16e_env_cfg import dhav1w_phase16e_env_cfg

WHEEL_CAP_16F = 39.5          # rad/s, the policy's wheel cap (<= XTerra's 40)


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_phase16f_env_cfg(play: bool = False, stage: int | None = None,
                            history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase16e_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    wheels = SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)

    # ================= 1. wheels: up to the limit, never over =================
    R["wheel_overspeed"].params = {**R["wheel_overspeed"].params, "soft": _f("XT16F_WHEEL_SOFT", 38.0)}
    R["wheel_cat"].params = {**R["wheel_cat"].params, "hard": _f("XT16F_WHEEL_HARD", 39.0), "span": 1.0}
    R["wheel_limit"] = RewardTermCfg(
        func=p16f.wheel_limit16f, weight=_f("XT16F_WHEEL_LIMIT_W", -10.0),
        params={"wheel_cfg": wheels, "limit": 40.0, "margin": 0.5})

    # ================= 2 + 3. command lanes =================
    tw = p16f.upgrade_to_phase16f_command(
        cfg, rel_rough_envs=_f("XT16F_ROUGH", 0.6), rough_obs_min=_f("XT16F_ROUGH_OBS", 4.0),
        rel_launch_envs=_f("XT16F_LAUNCH", 0.25), launch_vx_min=3.0)
    del tw

    # ================= 3. ride-height floor =================
    R["height_floor"] = RewardTermCfg(
        func=p16f.height_floor16f, weight=_f("XT16F_FLOOR_W", -4.0),
        params={"height_sensor_name": "base_clearance", "floor": _f("XT16F_FLOOR", 0.37), "scale": 0.05,
                "command_name": "twist", "launch_s": 1.5, "launch_gain": 3.0})
    pay = cfg.events.get("sweep_payload")
    if pay is not None:
        pbt = dict(pay.params.get("prob_by_terrain") or {})
        pbt["flat"] = _f("XT16F_FLAT_PAYLOAD", 0.35)
        pay.params = {**pay.params, "prob_by_terrain": pbt, "heavy_prob": _f("XT16F_HEAVY", 0.45)}

    if play:
        return cfg

    # ================= 2. per-tile speed ceilings =================
    sp = cfg.curriculum["speed_levels"]
    slow = _f("XT16F_STEP_VX", 3.0)
    mid = _f("XT16F_ROUGH_VX", 3.5)
    sp.func = p16f.speed_cells16f
    sp.params = {**sp.params, "floor_by_terrain": {"blocks": min(3.0, slow)},
                 "ceiling_by_terrain": {"blocks": slow, "steps": slow, "curbs": mid, "obstacles": mid,
                                        "ridges": mid, "rubble": mid}}
    return cfg
