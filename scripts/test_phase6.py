"""Unit checks for Phase6 (no simulator needed except the cfg build).

    python scripts/test_phase6.py

1. exam thresholds below / above the rolling limit
2. grid seeding from a Phase5 fleet cap, monotone in difficulty
3. the grid curriculum on a fake env: raise, two-strike lower, hard lower,
   cooldown, ceiling, per-cell isolation, carry-over clamp of cooldowns
4. fall-adaptive BC weight
5. Phase6 keeps Phase5's observation and action contract (checkpoints load)
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xterra_loco.mjlab.tasks.velocity.mdp import phase6_curriculums as pc  # noqa: E402

FAIL = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------- 1. exam
print("1. exam_decision")
d = pc.exam_decision
check(d(3.0, 0.10, 0.20, 0.02) == (1, False), "low cap, good tracking -> raise")
check(d(3.0, 0.10, 0.40, 0.02) == (0, False), "low cap, abs 0.40 >= 0.35 -> hold")
check(d(3.0, 0.10, 0.55, 0.02) == (-1, False), "low cap, abs > 0.50 -> lower")
check(d(5.0, 0.08, 0.40, 0.03) == (1, False), "5 m/s, rel 8 %, abs 0.40 < 0.48 -> raise")
check(d(5.0, 0.08, 0.50, 0.03) == (0, False), "5 m/s, abs 0.50 >= 0.48 -> hold")
check(d(5.0, 0.20, 0.90, 0.03) == (-1, False), "5 m/s, abs 0.90 > 0.83 -> lower")
check(d(6.0, 0.18, 0.6, 0.03) == (0, False), "6 m/s, rel 18 % -> hold (Phase5 would raise)")
check(d(6.0, 0.05, 0.3, 0.07) == (0, False), "6 m/s, falls 7 % >= 6 % -> hold")
check(d(6.0, 0.05, 0.3, 0.30) == (-1, True), "falls 30 % -> hard lower")
check(abs(pc._abs_up(9.0, 3.4, 0.35, 0.08) - 0.798) < 1e-6, "abs_up(9) = 0.80")

# ---------------------------------------------------------------- 2. seed
print("2. seed_grid")
names = ["flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "stairs"]
frac = {"flat": 1.0, "random_rough": 0.9, "hf_pyramid_slope": 0.8, "hf_pyramid_slope_inv": 0.8,
        "obstacles": 0.75, "stairs": 1.0}
g = pc.seed_grid(names, 4, 5.8 * 0.75, 0.5, {"*": 9.0, "stairs": 1.0}, frac, 0.08)
check(abs(float(g[0, 0]) - 4.35) < 1e-4, f"flat easy seeded at 4.35 (got {float(g[0,0]):.3f})")
check(float(g[5].max()) == 1.0, "stairs capped at 1.0")
check(bool((g[:, 1:] <= g[:, :-1]).all()), "monotone non-increasing with difficulty")
check(float(g[4, 0]) < float(g[0, 0]), "obstacles seeded slower than flat")


# ------------------------------------------------------- 3. curriculum on a fake env
print("3. speed_grid_from_tracking (fake env)")


class FakeTerm:
    def __init__(self, n):
        self.metrics = {k: torch.zeros(n) for k in ("band_x_err", "band_x_mag", "band_x_cnt")}
        self.episode_cell = torch.zeros(n, dtype=torch.long)
        self.episode_fast = torch.zeros(n, dtype=torch.bool)
        self.cfg = types.SimpleNamespace(ranges=types.SimpleNamespace(lin_vel_x=(-0.5, 0.5)))
        self.grid = None

    def set_cap_grid(self, grid):
        self.grid = grid.clone()


def fake_env(n=200):
    term = FakeTerm(n)
    gen = types.SimpleNamespace(sub_terrains={k: None for k in names})
    env = types.SimpleNamespace()
    env.command_manager = types.SimpleNamespace(get_term=lambda name: term)
    env.scene = types.SimpleNamespace(terrain=types.SimpleNamespace(cfg=types.SimpleNamespace(terrain_generator=gen)))
    env.termination_manager = types.SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
    env.common_step_counter = 0
    env._xt_speed_cap_x = 5.8
    return env, term


P = dict(command_name="twist", x_max_by_terrain={"*": 9.0, "stairs": 1.0}, seed_frac_by_terrain=frac,
         num_bins=4, min_count=1000, min_episodes=50, cooldown_steps=100, demote_strikes=2)
n = 200
ids = torch.arange(n)


def episode_batch(env, term, cell, v_cmd, err, fall_frac, steps=100):
    env.common_step_counter += steps
    term.episode_cell[:] = cell
    term.metrics["band_x_cnt"][:] = 10.0
    term.metrics["band_x_mag"][:] = 10.0 * v_cmd
    term.metrics["band_x_err"][:] = 10.0 * err
    nf = int(round(fall_frac * n))
    env.termination_manager.terminated[:] = False
    env.termination_manager.terminated[:nf] = True
    return pc.speed_grid_from_tracking(env, ids, **P)


env, term = fake_env(n)
out = pc.speed_grid_from_tracking(env, ids[:0], **P)  # seed
cap0 = env._xt_speed_grid[0]
check(abs(cap0 - 4.35) < 1e-4, "seeded flat-easy cell 4.35 from Phase5 cap 5.8")
episode_batch(env, term, 0, cap0, 0.2, 0.0)          # rel 4.6 %, abs 0.2 < 0.43 -> raise
check(abs(env._xt_speed_grid[0] - (cap0 + 0.1)) < 1e-6, "good exam raises flat-easy by 0.1")
check(env._xt_speed_grid[1] <= env._xt_speed_grid[0], "harder bin stays <= easier bin")
before = env._xt_speed_grid[0]
env.common_step_counter -= 50                          # inside cooldown
episode_batch(env, term, 0, before, 0.2, 0.0, steps=10)
check(env._xt_speed_grid[0] == before, "cooldown blocks a second change")
other = env._xt_speed_grid[4 * 4]                      # obstacles easy cell untouched
check(other == pc.seed_grid(names, 4, 4.35, 0.5, {"*": 9.0, "stairs": 1.0}, frac, 0.08)[4, 0].item(),
      "other cells unaffected by flat exams")
before = env._xt_speed_grid[0]
episode_batch(env, term, 0, before, 1.5, 0.0)         # abs 1.5 -> bad, strike 1
check(env._xt_speed_grid[0] == before, "first bad exam: strike only, no lower")
episode_batch(env, term, 0, before, 1.5, 0.0)         # strike 2
check(abs(env._xt_speed_grid[0] - (before - 0.1)) < 1e-6, "second bad exam lowers by 0.1")
before = env._xt_speed_grid[0]
episode_batch(env, term, 0, before, 0.1, 0.40)        # 40 % falls -> hard lower at once
check(abs(env._xt_speed_grid[0] - (before - 0.1)) < 1e-6, "hard fall fraction lowers at once")
before = env._xt_speed_grid[0]
env.common_step_counter += 1000                       # past the cooldown
term.episode_cell[:] = 0
term.metrics["band_x_cnt"][:] = 0.0
term.metrics["band_x_cnt"][:100] = 20.0               # half the episodes were scored, cleanly
term.metrics["band_x_mag"][:] = term.metrics["band_x_cnt"] * before
term.metrics["band_x_err"][:] = term.metrics["band_x_cnt"] * 0.1
term.episode_fast[:] = True                           # all were commanded fast
env.termination_manager.terminated[:] = False
env.termination_manager.terminated[100:180] = True    # 80 fell while accelerating, never scored
pc.speed_grid_from_tracking(env, ids, **P)
check(abs(env._xt_speed_grid[0] - (before - 0.1)) < 1e-6,
      "falls before settling (commanded fast, never scored) count: 40 % -> hard lower")
term.episode_fast[:] = False
env3, term3 = fake_env(n)
del env3._xt_speed_cap_x
pc.speed_grid_from_tracking(env3, ids[:0], **P)            # env build: seeded at the floor
check(max(env3._xt_speed_grid) == 0.5, "no fleet cap yet -> floor seed")
env3._xt_speed_cap_x = 5.8                                  # Phase5 --resume_from restores it
pc.speed_grid_from_tracking(env3, ids[:0], **P)
check(abs(env3._xt_speed_grid[0] - 4.35) < 1e-4, "restored Phase5 cap reseeds the grid (4.35)")
pc.speed_grid_from_tracking(env3, ids[:0], **P)
check(abs(env3._xt_speed_grid[0] - 4.35) < 1e-4, "consistent grid is not reseeded again")
env2, term2 = fake_env(n)
env2._xt_speed_cap_x = 20.0
pc.speed_grid_from_tracking(env2, ids[:0], **P)
check(max(env2._xt_speed_grid) <= 9.0 + 1e-6, "ceiling 9.0 respected at seeding")
check(term.grid is not None and term.grid.shape == (6, 4), "grid pushed to the command term")
check(term.cfg.ranges.lin_vel_x[1] == max(env._xt_speed_grid), "fleet range = largest cell cap")
env._xt_speed_grid_last = [10 ** 9] * 24               # carried from a longer run
env.common_step_counter = 500
pc.speed_grid_from_tracking(env, ids[:0], **P)
check(max(env._xt_speed_grid_last) <= 500, "carried-over cooldowns clamped to this run")

# ---------------------------------------------------------------- 4. guidance
print("4. AdaptiveDistillPPO coefficient")
from xterra_loco.mjlab.rl.phase6_guidance import AdaptiveDistillPPO  # noqa: E402

a = object.__new__(AdaptiveDistillPPO)
a.bc_coef, a.bc_coef_end, a.bc_decay_updates, a.distill_updates = 0.5, 0.05, 2000, 0
a.guidance_gain, a.guidance_max, a.ref_updates, a.fall_ema_decay = 0.5, 1.0, 3, 0.5
a._roll_falls = a._roll_steps = a._ref_sum = 0.0
a._ref_n, a.fall_ref, a.fall_rate_ema = 0, None, None
for _ in range(3):
    a._roll_falls, a._roll_steps = 1.0, 1000.0
    a._close_rollout()
check(a.fall_ref is not None and abs(a.fall_ref - 1e-3) < 1e-9, "reference fall rate from first updates")
a.distill_updates = 2000
check(abs(a.current_bc_coef() - 0.05) < 1e-9, "no extra pull when falls are at reference (floor 0.05)")
for _ in range(10):
    a._roll_falls, a._roll_steps = 3.0, 1000.0
    a._close_rollout()
check(a.guidance_gap() > 1.5, f"falls tripled -> gap {a.guidance_gap():.2f}")
check(a.current_bc_coef() > 0.8, f"teacher pull rises to {a.current_bc_coef():.2f}")
check(a.current_bc_coef() <= 1.0, "pull capped at guidance_max")

# ---------------------------------------------------------- 5. contract
print("5. observation/action contract vs Phase5")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase5_env_cfg import dhav1w_phase5_env_cfg  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase6_env_cfg import dhav1w_phase6_env_cfg  # noqa: E402

for role in ("teacher", "student"):
    c5, c6 = dhav1w_phase5_env_cfg(stage=7, role=role), dhav1w_phase6_env_cfg(stage=7, role=role)
    for grp in c5.observations:
        t5, t6 = c5.observations[grp], c6.observations[grp]
        same = (list(t5.terms) == list(t6.terms)
                and getattr(t5, "history_length", None) == getattr(t6, "history_length", None))
        check(same, f"{role}: obs group '{grp}' unchanged")
    check(list(c5.actions) == list(c6.actions)
          and all(repr(c5.actions[k]) == repr(c6.actions[k]) for k in c5.actions), f"{role}: actions unchanged")
c6 = dhav1w_phase6_env_cfg(stage=7)
check(type(c6.commands["twist"]).__name__ == "Phase6VelocityCommandCfg", "twist command upgraded")
check(c6.commands["twist"].terrain_speed_caps == {"stairs": 1.0}, "stairs command cap kept")
check("adaptive_gait" in c6.rewards and "beyond_roll_speed_linear" in c6.rewards
      and "beyond_roll_speed" not in c6.rewards, "Phase6 reward terms in place")

print("\nPASS" if not FAIL else f"\n{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
