"""Unit checks for Phase6b (no simulator needed except the cfg build).

    python scripts/test_phase6b.py

1. ramped tracking reference: accel / decel limits, reverse, lateral copy, reset
2. teacher-ceiling wrapper on a fake env: raises clipped at the ceiling,
   lowering still works, no ceiling -> Phase6 behaviour
3. Phase6b keeps Phase6's observation and action contract; rewards rewired
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xterra_loco.mjlab.tasks.velocity.mdp import phase6b_curriculums as p6bc  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp.phase6b_commands import (  # noqa: E402
    RampedReferenceCommand,
    RampedReferenceCommandCfg,
)

FAIL = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


# ----------------------------------------------------------- 1. ramp
print("1. RampedReferenceCommand")
N, DT = 4, 0.02
src = torch.zeros(N, 3)
env = types.SimpleNamespace(step_dt=DT, max_episode_length=1500, num_envs=N, device="cpu")
env.command_manager = types.SimpleNamespace(get_command=lambda name: src)
ref = object.__new__(RampedReferenceCommand)
ref.cfg = RampedReferenceCommandCfg(accel=3.0, decel=4.0)
ref._env = env
ref._ref = torch.zeros(N, 3)
ref.metrics = {"ref_gap_x": torch.zeros(N)}
src[:] = torch.tensor([[4.6, 0.0, 0.0], [-1.0, 0.0, 0.0], [2.0, 0.3, 0.5], [0.0, 0.0, 0.0]])
for _ in range(50):  # 1 s
    ref._update_command()
r = ref.command
check(abs(float(r[0, 0]) - 3.0) < 1e-4, f"0 -> 4.6 at 3 m/s^2: 3.0 after 1 s (got {float(r[0,0]):.3f})")
check(abs(float(r[1, 0]) + 1.0) < 1e-4, "reverse -1.0 reached (0.33 s at 3 m/s^2)")
check(abs(float(r[2, 0]) - 2.0) < 1e-4 and abs(float(r[2, 1]) - 0.3) < 1e-6 and abs(float(r[2, 2]) - 0.5) < 1e-6,
      "2.0 reached, lateral and yaw copied as is")
for _ in range(30):
    ref._update_command()
check(abs(float(r[0, 0]) - 4.6) < 1e-4, "reaches the command and holds it (no overshoot)")
src[0, 0] = 0.0
for _ in range(25):  # 0.5 s
    ref._update_command()
check(abs(float(r[0, 0]) - 2.6) < 1e-4, f"slowing down at 4 m/s^2: 4.6 -> 2.6 in 0.5 s (got {float(r[0,0]):.3f})")
src[0, 0] = 3.0
ref._update_command()
check(abs(float(r[0, 0]) - (2.6 + 3.0 * DT)) < 1e-5, "speeding up again uses the accel limit")
ref._resample_command(torch.tensor([0, 2]))
check(float(r[0, 0]) == 0.0 and float(r[2, 0]) == 0.0 and abs(float(r[2, 1]) - 0.3) < 1e-6, "reset: forward ref back to 0")

# --------------------------------------------------- 2. ceiling wrapper
print("2. speed_grid_with_ceiling (fake env)")
names = ["flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles", "stairs"]
n = 200


class FakeTerm:
    def __init__(self):
        self.metrics = {k: torch.zeros(n) for k in ("band_x_err", "band_x_mag", "band_x_cnt")}
        self.episode_cell = torch.zeros(n, dtype=torch.long)
        self.episode_fast = torch.zeros(n, dtype=torch.bool)
        self.cfg = types.SimpleNamespace(ranges=types.SimpleNamespace(lin_vel_x=(-0.5, 0.5)))
        self.grid = None

    def set_cap_grid(self, grid):
        self.grid = grid.clone()


def fake_env():
    term = FakeTerm()
    gen = types.SimpleNamespace(sub_terrains={k: None for k in names})
    e = types.SimpleNamespace()
    e.command_manager = types.SimpleNamespace(get_term=lambda name: term)
    e.scene = types.SimpleNamespace(terrain=types.SimpleNamespace(cfg=types.SimpleNamespace(terrain_generator=gen)))
    e.termination_manager = types.SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
    e.common_step_counter = 0
    e._xt_speed_cap_x = 6.2   # seeds flat-easy at 4.65 with the 0.75 discount
    return e, term


P = dict(x_max_by_terrain={"*": 9.0, "stairs": 1.0},
         seed_frac_by_terrain={"flat": 1.0, "stairs": 1.0}, num_bins=4, min_count=1000,
         min_episodes=50, cooldown_steps=100, demote_strikes=2,
         exam_kwargs={"roll_limit": 3.4, "hi_fall_up": 0.10, "hi_fall_down": 0.20, "hard_fall_frac": 0.30})
ids = torch.arange(n)


def batch(e, term, v, err, falls):
    e.common_step_counter += 200
    term.metrics["band_x_cnt"][:] = 10.0
    term.metrics["band_x_mag"][:] = 10.0 * v
    term.metrics["band_x_err"][:] = 10.0 * err
    e.termination_manager.terminated[:] = False
    e.termination_manager.terminated[: int(falls * n)] = True
    return p6bc.speed_grid_with_ceiling(e, ids, "twist", **P)


e, term = fake_env()
p6bc.speed_grid_with_ceiling(e, ids[:0], "twist", **P)
start = e._xt_speed_grid[0]
check(abs(start - 4.65) < 1e-4, f"seeded flat-easy 4.65 (got {start:.3f})")
e._xt_speed_ceiling = list(e._xt_speed_grid)
batch(e, term, start, 0.1, 0.0)  # would raise
check(abs(e._xt_speed_grid[0] - start) < 1e-6, "a passed exam cannot raise past the ceiling")
check(term.grid is not None and abs(float(term.grid[0, 0]) - start) < 1e-6, "clipped grid pushed to the command")
batch(e, term, start, 0.1, 0.35)  # hard lower (falls > 30 %)
check(abs(e._xt_speed_grid[0] - (start - 0.1)) < 1e-6, "lowering still works under the ceiling")
out = batch(e, term, start - 0.1, 0.1, 0.0)  # raise back
check(abs(e._xt_speed_grid[0] - start) < 1e-6, "and the cell can climb back up to the ceiling")
check(abs(float(out["speed_cap_x"]) - max(e._xt_speed_grid)) < 1e-6, "logged fleet cap = grid max")
check(e._xt_speed_cap_x == max(e._xt_speed_grid), "fleet cap consistent with the grid (no stale reseed)")
batch(e, term, start, 0.1, 0.12)
check(abs(e._xt_speed_grid[0] - start) < 1e-6, "falls 12 %: hold, not lower (6b bar: lower > 20 %)")

e2, term2 = fake_env()
p6bc.speed_grid_with_ceiling(e2, ids[:0], "twist", **P)
s2 = e2._xt_speed_grid[0]
batch(e2, term2, s2, 0.1, 0.08)
check(abs(e2._xt_speed_grid[0] - (s2 + 0.1)) < 1e-6, "no ceiling (fine-tune): falls 8 % < 10 % -> raise")

# ------------------------------------------------------------ 3. contract
print("3. observation/action contract vs Phase6")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase6_env_cfg import dhav1w_phase6_env_cfg  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase6b_env_cfg import dhav1w_phase6b_env_cfg  # noqa: E402

for role in ("teacher", "student"):
    c6, c6b = dhav1w_phase6_env_cfg(stage=7, role=role), dhav1w_phase6b_env_cfg(stage=7, role=role)
    for grp in c6.observations:
        t6, t6b = c6.observations[grp], c6b.observations[grp]
        same = (list(t6.terms) == list(t6b.terms)
                and all(repr(t6.terms[k].params) == repr(t6b.terms[k].params) for k in t6.terms)
                and getattr(t6, "history_length", None) == getattr(t6b, "history_length", None))
        check(same, f"{role}: obs group '{grp}' unchanged (terms and params)")
    check(list(c6.actions) == list(c6b.actions)
          and all(repr(c6.actions[k]) == repr(c6b.actions[k]) for k in c6.actions), f"{role}: actions unchanged")
c = dhav1w_phase6b_env_cfg(stage=7)
check("twist_ref" in c.commands, "twist_ref command added")
check(all(c.rewards[k].params["command_name"] == "twist_ref" for k in
          ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy", "beyond_roll_speed_linear")),
      "forward tracking rewards read twist_ref")
check(c.rewards["track_lin_vel_y"].params["command_name"] == "twist", "lateral tracking still reads twist")
check(c.events["push_force"].func.__name__ == "speed_aware_push_impulse"
      and c.events["push_force"].params["force_magnitude"] == (150.0, 250.0), "PS push kept, speed-aware")
check(c.curriculum["speed_levels"].params["exam_kwargs"]["hi_fall_up"] == 0.10, "6b exam fall bar")
cp = dhav1w_phase6b_env_cfg(play=True, stage=7)
check(cp.events["push_force"].func.__name__ != "speed_aware_push_impulse" if "push_force" in cp.events else True,
      "play cfg: no training-only changes")

print("\nPASS" if not FAIL else f"\n{len(FAIL)} FAILED")
sys.exit(1 if FAIL else 0)
