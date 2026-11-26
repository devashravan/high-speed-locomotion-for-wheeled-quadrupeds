"""dhav1w split-head VPIES ladder, stage 1 / Phase 3: wheels still soft-locked,
a short fine-tune of Phase 2 for top speed on the legs.

Builds on :func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg`
(everything as Phase 2 unless listed, payload and pushes at full from
iteration 0 included). Train with
:func:`.split_vpies_rl_cfg.dhav1w_split_vpies_softlock_warm_ppo_runner_cfg`,
warm-started from a 20-frame Phase 2 run (not trained yet). About 500-1000
iterations.

Why (measured on the 50-frame Phase 2b run 2026-11-25_14-37-27,
``model_1000.pt``: flat 1.93 / 2.39 / 2.80 / 3.09 m/s at 2.0 / 2.5 / 3.0 /
3.5 commands; check it still holds for the 20-frame donor): model_1000's
top speed is set by the rear knees. At a 3.5 m/s command
they fold at -11 rad/s in swing and unfold / push off at +11-12 rad/s, at
92-96 % of the knee's zero-torque speed (12.17 rad/s), on that limit 13 % of
the time. Stance is ~0.08 s of a ~0.28 s stride. The rear thighs peak at
7.5 rad/s and 30 N m (full 38.7 N m to 9.94 rad/s) and move the wheel
~0.35 m/s per rad/s against the knee's ~0.19. The training cap sat at 3.3 on
flat with ~16 % error, between the promote and demote bars, not at its 3.5
ceiling. Stage 2's wheels top out at 40 rad/s x 0.086 m = 3.44 m/s, so the
6.5 m/s target needs ~3.2 m/s or more from the legs.

Rewards changed
  - Forward tracking sharper: ``track_lin_vel_x`` and
    ``track_avg_lin_vel_xy`` k 0.3 -> 0.2 (std at a 3.5 m/s command
    1.05 -> 0.7 m/s). Closing the last 0.4 m/s there paid ~0.65/s over the
    three forward terms; now ~0.95/s.
  - ``swing_clearance`` cap 5 cm up to 2.5 m/s, 3 cm from 3.0 m/s (rewarded
    |vx|, linear in between): less lift paid at speed, a smaller knee fold
    per stride. Hurdles (2.5) and blocks (2.0) never reach the lower cap.
    This only stops paying for lift past 3 cm; nothing penalises a higher
    swing.
Curriculum
  - Flat (and uneven) ceiling 3.5 -> 4.0 m/s, so the cap can climb if the
    gait gets faster; the obstacle ceilings stay 2.5 / 2.0.
  - Speed caps start at the donor's. PLACEHOLDER: the values (flat 3.3,
    uneven 3.1, hurdles 2.0, blocks 1.4 m/s) are the 50-frame model_1000's;
    set them from the 20-frame Phase 2 run's ``Curriculum/`` caps before
    training.

Watch in the eval: the rear knee's time on its limit (13 % at 3.5), the rear
thigh's peak speed (7.5 rad/s), the stance fraction, falls and the landing
impulse.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .base_env_cfg_split_vpies import with_speed_target
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg

# ---- rewards ----
_TRACK_K = 0.2  # Phase 1-2 0.3: per-command std = k |cmd|, std_max = k x target
_SWING_CLEARANCE_FAST_MAX = 0.03  # m, cap from _SWING_FAST_V1 (Phase 1-2 0.05)
_SWING_FAST_V0 = 2.5  # m/s, the hurdles' ceiling: 0.05 m cap up to here
_SWING_FAST_V1 = 3.0  # m/s, 0.03 m cap from here

# ---- curriculum ----
_TARGET = 4.0  # m/s flat ceiling (uneven too); Phase 1-2 3.5
# PLACEHOLDER (50-frame model_1000's): set from the 20-frame Phase 2 run.
_START_CAPS = {"flat": 3.3, "uneven": 3.1, "hurdles": 2.0, "blocks": 1.4}  # m/s


def dhav1w_phase3_split_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)

    # ================= rewards: sharper speed tracking, lower lift at speed =================
    with_speed_target(cfg, _TARGET, k=_TRACK_K)
    swing = cfg.rewards["swing_clearance"]
    swing.params = {
        **swing.params,
        "fast_max_height": _SWING_CLEARANCE_FAST_MAX,
        "fast_v0": _SWING_FAST_V0,
        "fast_v1": _SWING_FAST_V1,
    }

    if play:
        # The trained envelope (the viser joystick sizes its sliders from it).
        twist = cfg.commands["twist"]
        twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], _TARGET)
        return cfg

    # ================= curriculum: speed caps from the donor =================
    speed = cfg.curriculum["speed_terrain_levels"]
    speed.params = {**speed.params, "start_cap_by_column": dict(_START_CAPS)}

    return cfg
