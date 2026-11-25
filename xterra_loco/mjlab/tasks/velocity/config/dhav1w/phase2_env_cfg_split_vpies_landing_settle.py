"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "landing, steady-state
cap" (Exp A8b): A8 (landing) with the speed cap judged on steady running
only, and a lower flat starting cap. Train with
:func:`.split_vpies_landing_settle_rl_cfg.dhav1w_split_vpies_landing_settle_ppo_runner_cfg`
(A7 actor), warm-started from A7 run 2026-11-24_18-49-18_a7_wheelroom
``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_landing.dhav1w_phase2_split_vpies_landing_env_cfg`.
Rewards, terminations, events, terrain and every other curriculum setting are
A8's.

Why
  The per-column speed cap rises when the column's forward error near the cap
  is small (rel_err < 0.10 or abs_err < 0.15). That error skips only the first
  ``band_settle_s`` = 1.0 s after each command change, but A7 model_200 needs
  2.12 s from standing to reach 90 % of a 5.8 m/s command (MuJoCo, clean).
  On that standing start the scored window (1-4.5 s after the command) reads
  rel_err 0.088, steady running alone (2.5-4.5 s) 0.021: most of the error
  the cap sees is the last second of the launch. Under training randomisation
  the launch is slower, and the flat column sat at rel_err 0.13-0.15 (abs
  0.76-0.86 m/s) for all of A7's 1000 iterations, cap frozen at 6.1 while the
  policy holds ~5.85. A8 started at 6.1, had a fall spike in its first ~13
  iterations (self-collision and tilt, already at iteration 0), was demoted to
  5.7 and then stayed there at rel_err 0.12.

Changes against A8
  1. ``twist.band_settle_s`` 1.0 -> 2.5 s (training only): the cap's error
     accumulators (``band_x_err`` / ``mag`` / ``cnt``) start 2.5 s after each
     command change, past the clean launch with margin.
  2. Unchanged on purpose: falls during the launch still count. The fall
     fraction uses ``band_x_seen``, which ignores the settle, so a robot that
     falls while accelerating to a near-cap command still blocks promotion
     and can demote the cap.
  3. Unchanged on purpose: the velocity-tracking rewards and
     ``launch_speed_deficit`` still see the launch (they do not read
     ``band_settle_s``), so pickup is still trained.
  4. Curriculum start caps: flat 5.8 (A8: 6.1), uneven 5.2, blocks 2.0,
     hurdles 2.5 m/s, so the warm start settles under the new terms before
     the cap climbs. Ceiling 6.5 as before.

Watch: ``Curriculum/speed_terrain_levels/rel_err/flat`` should drop below
0.10 and the flat cap rise from 5.8; ``fall_frac/flat`` must stay under 0.06
(the promote bar); plus A8's stop rule (``phase2_env_cfg_split_vpies_landing``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_landing import dhav1w_phase2_split_vpies_landing_env_cfg

# ---- 1. cap judged on steady running ----
_SETTLE_S = 2.5  # s after each command change (A8: 1.0)

# ---- 4. curriculum starting point ----
_START_CAPS = {"flat": 5.8, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s


def dhav1w_phase2_split_vpies_landing_settle_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_landing_env_cfg(play=play)

    if not play:
        # ================= 1. steady-state cap error =================
        cfg.commands["twist"].band_settle_s = _SETTLE_S

        # ================= 4. start below where A8 was demoted from =================
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
