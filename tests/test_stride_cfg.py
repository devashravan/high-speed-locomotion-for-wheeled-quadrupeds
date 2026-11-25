"""Exp A9 "stride": against A8c only the stroke window, the front landing cap
and the speed cap's ceiling and floor move (no simulator)."""

import dataclasses

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing_hold import (
    dhav1w_phase2_split_vpies_landing_hold_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_stride import (
    _SWEEP_WEIGHT,
    dhav1w_phase2_split_vpies_stride_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_hold_rl_cfg import (
    dhav1w_split_vpies_landing_hold_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_stride_rl_cfg import (
    dhav1w_split_vpies_stride_ppo_runner_cfg,
)

HIP_SPACING = 0.447  # m, front - rear thigh link along the heading (A5's measure)
WHEEL_R = 0.086


def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=play), dhav1w_phase2_split_vpies_stride_env_cfg(play=play)


def test_rewards_only_reparametrised():
    h, s = _cfgs()
    assert set(h.rewards) == set(s.rewards)  # nothing added or removed
    moved = {n for n in h.rewards if repr(h.rewards[n].params) != repr(s.rewards[n].params) or h.rewards[n].weight != s.rewards[n].weight}
    assert moved <= {"stance_sweep", "front_touchdown_ahead"}
    for n in h.rewards:
        assert h.rewards[n].func is s.rewards[n].func, n
        assert (h.rewards[n].weight > 0) == (s.rewards[n].weight > 0), n  # no sign flips
    assert s.rewards["stance_sweep"].weight == _SWEEP_WEIGHT > 0


def test_stroke_window_and_same_side_gap():
    _, s = _cfgs()
    p = s.rewards["stance_sweep"].params
    c, half = p["window_center"], p["window_half"]
    front = (c[0] - half, c[0] + half)
    rear = (c[2] - half, c[2] + half)
    assert c[0] == c[1] and c[2] == c[3]
    assert abs(front[0] + 0.12) < 1e-9 and abs(front[1] - 0.16) < 1e-9
    assert abs(rear[0] + 0.26) < 1e-9 and abs(rear[1] - 0.02) < 1e-9
    gap = HIP_SPACING + front[0] - rear[1] - 2 * WHEEL_R  # both wheels at their window ends
    assert gap >= 0.13
    # the window's front end stays above the landing cap's start, so a paid stroke can start at the cap
    assert front[1] >= s.rewards["front_touchdown_ahead"].params["x_max"]
    # every other stroke setting is A8c's (braking check, rolling add-back, gate)
    h, _ = _cfgs()
    ph = h.rewards["stance_sweep"].params
    for k in ph:
        if k not in ("window_center", "window_half"):
            assert repr(ph[k]) == repr(p[k]), k


def test_landing_cap_raised_only():
    h, s = _cfgs()
    ph, ps = h.rewards["front_touchdown_ahead"].params, s.rewards["front_touchdown_ahead"].params
    assert ph["x_max"] == 0.10 and ps["x_max"] == 0.15
    assert {k for k in ph if repr(ph[k]) != repr(ps[k])} == {"x_max"}
    assert h.rewards["front_touchdown_ahead"].weight == s.rewards["front_touchdown_ahead"].weight


def test_cap_ceiling_floor_and_a8c_bars():
    h, s = _cfgs()
    ph = h.curriculum["speed_terrain_levels"].params
    ps = s.curriculum["speed_terrain_levels"].params
    ceil_h = {n: ph["target"] * f for n, f in ph["column_fracs"].items()}
    ceil_s = {n: ps["target"] * f for n, f in ps["column_fracs"].items()}
    assert abs(ceil_s["flat"] - 7.0) < 1e-9
    for n in ("uneven", "blocks", "hurdles"):
        assert abs(ceil_s[n] - ceil_h[n]) < 1e-9, n
    assert ps["min_cap_by_column"] == {"flat": 5.5, "uneven": 4.8}
    for n, m in ps["min_cap_by_column"].items():
        assert m <= ps["start_cap_by_column"][n] <= ceil_s[n]
    assert ps["demote_err"] == 0.12 and ps["promote_err"] == 0.10
    assert ps["max_abs_err_up"] is None and ps["max_abs_err_down"] is None
    moved = {k for k in ph if repr(ph[k]) != repr(ps.get(k))} | (set(ps) - set(ph))
    assert moved == {"target", "column_fracs", "min_cap_by_column"}


def test_everything_else_is_a8c():
    h, s = _cfgs()
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(h, part)) == repr(getattr(s, part)), part
    assert set(h.curriculum) == set(s.curriculum)
    assert h.decimation == s.decimation and h.episode_length_s == s.episode_length_s


def test_play_cfg_keeps_a8c_curriculum():
    h, s = _cfgs(play=True)
    assert repr(h.curriculum) == repr(s.curriculum)


def test_rl_cfg_is_a8c_with_its_own_experiment():
    dh = dataclasses.asdict(dhav1w_split_vpies_landing_hold_ppo_runner_cfg())
    ds = dataclasses.asdict(dhav1w_split_vpies_stride_ppo_runner_cfg())
    assert ds.pop("experiment_name") == "mjlab/dhav1w_split_vpies_stride"
    dh.pop("experiment_name")
    assert dh == ds
