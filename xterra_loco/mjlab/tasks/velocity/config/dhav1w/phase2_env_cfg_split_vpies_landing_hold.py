"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "landing, cap holds at
the reachable speed" (Exp A8c): A8b (landing, steady-state cap) with a speed
cap that comes back down when the robot cannot hold it. Train with
:func:`.split_vpies_landing_hold_rl_cfg.dhav1w_split_vpies_landing_hold_ppo_runner_cfg`
(A7 actor), warm-started from A8b run 2026-11-25_17-25-33_a8b_settle
``model_500.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_landing_settle.dhav1w_phase2_split_vpies_landing_settle_env_cfg`.
Rewards, terminations, events, terrain, commands and every other curriculum
setting are A8b's.

Why
  The per-column cap rises when rel_err < 0.10 (or abs_err < 0.15) and falls
  only when rel_err > 0.20 and abs_err > 0.30 (or on falls). In A8b the flat
  cap was raised by noisy windows from 5.8 to 6.4 m/s by iteration 254 while
  the robot holds ~5.8-5.9 (MuJoCo, 6.0 command: 5.92 held). From then on the
  flat rel_err sat at 0.12-0.14: too high to raise, too low to lower, so the
  cap stayed at 6.4 for 350 iterations. A quarter of the envs (at-cap band,
  0.9 cap .. cap = 5.76-6.4) were asked for speeds the robot cannot reach, and
  the policy learned to run flat out on any high command (MuJoCo, A8b
  model_300/500/599: 5.64-5.71 m/s on a 5.5 command, 5.70-5.83 on 5.7-6.5).

Changes against A8b
  1. ``demote_err`` 0.20 -> 0.12: a window whose relative error is above
     0.12 (with abs_err > 0.30, unchanged) lowers the cap by one step. The
     cap now has a 0.10-0.12 band to sit in, near the speed the robot holds.
     No absolute bar is added (``max_abs_err_up`` / ``max_abs_err_down``
     stay None).
  2. Flat start cap 6.0 m/s (A8b ended at 6.4); uneven, blocks, hurdles at
     A8b's values (5.2, 2.0, 2.5), where A8b's caps stayed.

Not changed on purpose: the reward weights. A8b model_500 against A7
model_200 (MuJoCo, 6.0 command, 50 Hz joint log) has the front thigh
braking twice per stride, both in the air: at the end of the backward sweep
(phases 60-120 ms after the front-most axle point, ~-60..-165 W) and at the
end of the forward swing (~-70..-150 W). That is the leg reversing, ~8 rad/s
peak thigh speed at 4.17 Hz; raising ``swing_negative_work`` prices the
reversal itself, whose cheap answers are a smaller swing (shorter stroke) or
a slower cadence, and ``front_touchdown_thigh_forward`` prices only the
landing instant, not this braking.

Watch: ``Curriculum/speed_terrain_levels/cap/flat`` should settle where
``rel_err/flat`` crosses 0.10-0.12 (expected ~5.9-6.0) instead of pinning at
the ceiling; ``fall_frac/flat`` under 0.06; in MuJoCo, a 5.5 command should
track 5.5 (A8b model_500: 5.71) with the 6.0 held speed and stroke unchanged
(A7 / A8b: backward axle sweep ~21.5-22 cm in ~120 ms, 4.17 Hz).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_landing_settle import dhav1w_phase2_split_vpies_landing_settle_env_cfg

# ---- 1. lower the cap when the robot cannot hold it ----
_DEMOTE_ERR = 0.12  # relative at-cap error (A8b: 0.20); promote stays 0.10

# ---- 2. curriculum starting point ----
_START_CAPS = {"flat": 6.0, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s


def dhav1w_phase2_split_vpies_landing_hold_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_landing_settle_env_cfg(play=play)

    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        # ================= 1. cap comes back down =================
        speed["demote_err"] = _DEMOTE_ERR
        # ================= 2. start near the held speed =================
        speed["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
