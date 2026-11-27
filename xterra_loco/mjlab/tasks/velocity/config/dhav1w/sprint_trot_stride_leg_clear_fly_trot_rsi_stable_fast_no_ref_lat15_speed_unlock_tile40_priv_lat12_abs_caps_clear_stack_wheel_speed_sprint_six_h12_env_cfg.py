"""...Tile40PrivLat12AbsCapsClearStackWheelSpeedSprintSix: csw_sprint (M.31) aimed at a flat-dash peak above 6 m/s,
uneven ground and obstacles at ~5.5-5.75 m/s, and no sustained motor saturation (stage M.35,
MOE_IMPLEMENTATION_REPORT.md). Resumes csw_sprint ``model_10000`` (queue name ``csw_sprint6``): 83/93, the fastest
dash of the line (18.94 s, 5.49 m/s held, 5.64 peak) on the measured motor curve (M.33).

What the sweep and the training say (M.32-M.34), and the change each one asks for:

* **Robustness comes from the stride; the lost obstacle runs come from the terrain.** only_stride_9299 (Clear's
  terrain) passed all 18 E runs; csw_sprint_10000 passes 12. csw itself passed 17 at 7800 and fell to 8 by 9299,
  right after its uneven column's speed cap collapsed to 1 m/s (iteration 7741). The uneven (pothole) and bars
  columns collapse in every judge-terrain run once their rows are kept: at the top rows they are 50 % higher than
  anything the judge runs ("obstacles to ~10 cm", README; the sweep's bars 10 cm, its uneven bumps 4-8 cm with pits
  50-100 % of that). csw_sprint already carries the stride, so the fix is the terrain, with a 20-25 % margin over the
  judge's heights:
  - ``bars`` height 3-15 -> 3-``BARS_MAX`` 12 cm.
  - ``uneven`` Perlin bumps 2-12 -> 2-``BUMP_MAX`` 10 cm, pothole deck (the deepest pit) 0-12 -> 0-``POTHOLE_MAX``
    10 cm.
  Obstacles and blocks (10-15 cm) are not changed: they never collapsed, and only_stride passed every E run trained on
  them. Rows are kept by column name, so each column keeps its row and only gets easier at the top.
* **Speed: more of the fleet inside the sprint pay.** ``sprint_top_speed`` (+2 per m/s above 5, capped at the
  command) reached ~2 % of robot-time in csw_sprint (fleet mean 0.014); the split-VPIES A10 run that held 6.09 m/s had
  3-4 % of its steps sprinting. The sprint lane drew forward commands uniformly on 3.5 m/s to min(cap + 1, 7.5),
  so ~40 % of them were below 5 m/s and earned nothing from it. ``sprint_range`` 3.5 -> ``SPRINT_MIN`` 5.0 puts every
  sprint-lane command in the paid band. Commands of 3.5-5 m/s are still drawn by the uniform, at-cap and terrain-capped
  lanes, and the sprint lane is still capped at the fleet cap + 1 m/s.
* **Derating, with a safe margin** (the organisers' rule is not known). ``motor_heat`` (``HEAT_WEIGHT``,
  :func:`.rewards.motor_heat`) on all 16 motors: an exponential mean (2 s) of the squared torque use against what
  the motor can give at its speed, charged above a sustained RMS use of 71 % (``HEAT_SAFE`` 0.5). Brief saturation
  (launch, landing) stays free; a motor held at its limit costs 1/s, what +0.5 m/s of top speed earns from
  ``sprint_top_speed``, so speed cannot be bought by pinning a motor. On the flat runs csw_speed_8800 keeps every
  motor at h <= 0.38 (cost 0) and clear_cont_9299 holds its wheels at 0.84-0.86 (~2.9/s), M.34. It adds to the
  wheel rules and to csw_sprint's sprint-speed relax of ``leg_torque_soft_limit``, which charge the instantaneous
  use only.
* **Stacked-disturbance curriculum** now survives a resume (runner, ``_xt_stack`` saved with the checkpoint). This
  run still starts at 0.3, since ``model_10000`` was saved before the fix; its own resumes keep the level.

Kept: everything else in csw_sprint, including every yaw, lateral and attitude term (M.34: they cost ~0.06/s at sprint
and do not limit speed) and the judge's knee rule. Checks against the parent (M.33): B-group turn wz rms <= 0.37,
lateral vy rms <= 0.08 (csw_speed_8800 0.040; csw_sprint 0.088-0.116), random_cmds vy rms <= 0.09.
"""

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg,
)

BARS_MAX = 0.12  # [m] tallest bar ring height on the last row (was 0.15; judge 0.10)
BUMP_MAX = 0.10  # [m] Perlin bump height on the last row of ``uneven`` (was 0.12; judge 0.04-0.08)
POTHOLE_MAX = 0.10  # [m] pothole deck (deepest pit) on the last row of ``uneven`` (was 0.12)
SPRINT_MIN = 5.0  # [m/s] lowest sprint-lane command (was 3.5)
HEAT_WEIGHT = -1.0
HEAT_TAU_S = 2.0
HEAT_SAFE = 0.5  # sustained RMS use sqrt(0.5) = 71 % of the available torque


def apply_judge_margin_terrain(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    """The bars and pothole columns' top rows at the judge's heights plus a 20-25 % margin."""
    gen = cfg.scene.terrain.terrain_generator = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    bars, uneven = gen.sub_terrains["bars"], gen.sub_terrains["uneven"]
    assert bars.height_range[1] > BARS_MAX and uneven.pothole_depth_range[1] > POTHOLE_MAX
    bars.height_range = (bars.height_range[0], BARS_MAX)
    uneven.height_range = (uneven.height_range[0], BUMP_MAX)
    uneven.pothole_depth_range = (uneven.pothole_depth_range[0], POTHOLE_MAX)
    return cfg


def apply_sprint_six(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
    cfg = apply_judge_margin_terrain(cfg)
    twist = cfg.commands["twist"]
    twist.sprint_range = (SPRINT_MIN, twist.sprint_range[1])
    R = cfg.rewards
    assert "motor_heat" not in R
    R["motor_heat"] = RewardTermCfg(func=xr.motor_heat, weight=HEAT_WEIGHT,
                                    params={"tau_s": HEAT_TAU_S, "safe": HEAT_SAFE})
    return cfg


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_six_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    return apply_sprint_six(
        dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_h12_env_cfg(play=play)
    )
