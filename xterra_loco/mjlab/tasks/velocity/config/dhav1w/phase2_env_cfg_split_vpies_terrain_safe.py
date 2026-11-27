"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, safe rows"
(Exp B1c): B1b (terrain, relaxed) with a fall limit on every terrain row.
Train with
:func:`.split_vpies_terrain_safe_rl_cfg.dhav1w_split_vpies_terrain_safe_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B1 run
2026-11-26_20-50-30_b1_terrain ``model_300.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_relaxed.dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg`.

Why (B1b run 2026-11-27_10-16-03_b1b_relaxed, iterations 0-105)
  Rows promote on survival (no fall, >= 60 % of the commanded run) and
  demote on a fall, so each obstacle column climbs until falls and
  promotions balance: hurdles falls 0.10 -> 0.32, potholes 0.12 -> 0.16-0.20,
  blocks 0.03 -> 0.08-0.11, rows +3-4 in 100 iterations; self-collision ends
  0.55 -> 1.07. Uneven (rough over the whole tile) stayed at 1-3 % falls.
  B1 slid the same way from ~iteration 330 (25-48 % falls on hard rows), and
  its flat dash fell 5.88 -> 5.57 m/s over 300-999.

Changes against B1b
  1. ``row_max_fall_up`` 0.05: an env moves up only if both its row and the
     next row have <= 5 % falls (over the last 20 episodes ended there; an
     unmeasured row counts as safe).
  2. ``row_fall_down`` 0.15: an env ending an episode on a row with > 15 %
     falls moves down, fall or not.

Kept: everything else from B1b (forward pay halved on terrain and in turns,
turns to 4.5 m/s^2, survival promotion, per-tile caps, start rows, obstacles
<= 10 cm, flat 5.8 / 5.5 / 6.4, std cap 0.4), the actor observations, the
deploy contract.

Stop rule: B1b's (once the flat cap has reached 6.0, 50 m flat dash peak >=
5.9 and held >= 5.6 m/s; 10 cm terrain run with no trunk contact; no falls).
Watch: ``fall_frac/<column>`` should settle at or below ~0.05-0.15 instead of
climbing, and ``Episode_Termination/self_collision`` should come down from
B1b's 0.9-1.1.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_terrain_relaxed import dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg

_ROW_MAX_FALL_UP = 0.05
_ROW_FALL_DOWN = 0.15
_ROW_FALL_MIN_EPISODES = 20


def dhav1w_phase2_split_vpies_terrain_safe_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(play=play)
    if play:
        return cfg

    # ================= 1. / 2. fall limit per terrain row =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["row_max_fall_up"] = _ROW_MAX_FALL_UP
    params["row_fall_down"] = _ROW_FALL_DOWN
    params["row_fall_min_episodes"] = _ROW_FALL_MIN_EPISODES
    return cfg
