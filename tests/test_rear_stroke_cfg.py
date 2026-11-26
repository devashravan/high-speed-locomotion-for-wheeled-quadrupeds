"""Exp A11 "rear stroke": wheel_retouch, diagonal_stance_match, the per-wheel
stance_sweep window, and the config's changes against A10 (no simulator)."""

import dataclasses
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_rear_stroke import (
    _UNRELAXED,
    dhav1w_phase2_split_vpies_rear_stroke_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_sprint import (
    _RELAXED,
    dhav1w_phase2_split_vpies_sprint_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_rear_stroke_rl_cfg import (
    dhav1w_split_vpies_rear_stroke_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_sprint_rl_cfg import (
    dhav1w_split_vpies_sprint_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

DT = 0.02


class _Sensor:
    def __init__(self, cur_air, cur_con, last_air, last_con):
        t = lambda x: torch.tensor([x], dtype=torch.float32)
        self.data = SimpleNamespace(current_air_time=t(cur_air), current_contact_time=t(cur_con),
                                    last_air_time=t(last_air), last_contact_time=t(last_con))

    def compute_first_contact(self, dt):
        c = self.data.current_contact_time
        return (c > 0) & (c < dt + 1e-6)

    def compute_first_air(self, dt):
        a = self.data.current_air_time
        return (a > 0) & (a < dt + 1e-6)


def _env(sensor, cmd_x=6.0):
    cmd = torch.tensor([[cmd_x, 0.0, 0.0]])
    return SimpleNamespace(scene={"s": sensor}, step_dt=DT, num_envs=1, device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


def _gate_one(monkeypatch):
    monkeypatch.setattr(xr, "speed_gate", lambda env, *a, **k: torch.ones(env.num_envs))


def test_retouch_counts_short_air_only(monkeypatch):
    _gate_one(monkeypatch)
    # FL lands after a 0.2 s swing, FR after a 10 ms bounce, RL after 30 ms, RR is in the air
    s = _Sensor([0, 0, 0, 0.05], [0.01, 0.01, 0.005, 0], [0.2, 0.01, 0.03, 0.2], [0.04, 0.04, 0.04, 0.04])
    out = xr.wheel_retouch(_env(s), "s", "twist", max_air=0.04)
    assert torch.allclose(out, torch.tensor([2.0]))
    s2 = _Sensor([0, 0, 0, 0], [0.01, 0.01, 0.01, 0.01], [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0])  # episode start
    assert torch.allclose(xr.wheel_retouch(_env(s2), "s", "twist"), torch.tensor([0.0]))


def test_retouch_off_backward_and_rear_only_ids(monkeypatch):
    _gate_one(monkeypatch)
    s = _Sensor([0, 0, 0, 0], [0.01] * 4, [0.01] * 4, [0.04] * 4)
    assert torch.allclose(xr.wheel_retouch(_env(s, cmd_x=-6.0), "s", "twist"), torch.tensor([0.0]))
    assert torch.allclose(xr.wheel_retouch(_env(s), "s", "twist", wheel_ids=(2, 3)), torch.tensor([2.0]))


def test_diagonal_match(monkeypatch):
    _gate_one(monkeypatch)
    # RL (2) just lifted after 50 ms, its diagonal FR (1) lifted earlier after 40 ms: 10 ms - 5 tol
    # RR (3) just lifted after 40 ms, FL (0) still down for 38 ms: 2 ms, inside tol
    s = _Sensor([0, 0.01, 0.01, 0.01], [0.038, 0, 0, 0], [0.2] * 4, [0.04, 0.04, 0.05, 0.04])
    out = xr.diagonal_stance_match(_env(s), "s", "twist")
    assert torch.allclose(out, torch.tensor([0.005]), atol=1e-6)


def test_diagonal_match_skips_bounce_and_caps(monkeypatch):
    _gate_one(monkeypatch)
    s = _Sensor([0, 0, 0.01, 0.01], [0, 0, 0, 0], [0.2] * 4, [0.04, 0.04, 0.008, 0.2])
    # RL: a 8 ms bounce, skipped; RR: 200 ms vs 40 ms, capped at max_err
    out = xr.diagonal_stance_match(_env(s), "s", "twist", max_err=0.05)
    assert torch.allclose(out, torch.tensor([0.05]), atol=1e-6)


def test_sweep_per_wheel_half_matches_scalar():
    half = torch.as_tensor(0.08).expand(4)
    assert torch.allclose(half, torch.full((4,), 0.08))
    half2 = torch.as_tensor((0.08, 0.08, 0.095, 0.095))
    assert torch.allclose(2 * half2 - 0.03, torch.tensor([0.13, 0.13, 0.16, 0.16]))


def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_sprint_env_cfg(play=play), dhav1w_phase2_split_vpies_rear_stroke_env_cfg(play=play)


def test_rewards_against_a10():
    a, b = _cfgs()
    assert set(b.rewards) - set(a.rewards) == {"wheel_retouch", "diagonal_stance_match"}
    assert set(a.rewards) <= set(b.rewards)
    moved = {n for n in a.rewards if a.rewards[n].func is not b.rewards[n].func
             or repr(a.rewards[n].params) != repr(b.rewards[n].params) or a.rewards[n].weight != b.rewards[n].weight}
    assert moved == {"stance_sweep", "front_thigh_back_stop", *_UNRELAXED}
    sw = b.rewards["stance_sweep"].params
    assert sw["window_center"] == (0.04, 0.04, -0.075, -0.075) and sw["window_half"] == (0.08, 0.08, 0.095, 0.095)
    lo = [c - h for c, h in zip(sw["window_center"], sw["window_half"])]
    hi = [c + h for c, h in zip(sw["window_center"], sw["window_half"])]
    assert abs(hi[2] - 0.02) < 1e-9 and abs(lo[2] + 0.17) < 1e-9  # rear: same forward edge, 3 cm further back
    assert abs(hi[0] - 0.12) < 1e-9 and abs(lo[0] + 0.04) < 1e-9  # front unchanged
    assert b.rewards["front_thigh_back_stop"].params["upper"] == 0.35
    for n in _UNRELAXED:
        assert b.rewards[n].func is a.rewards[n].params["relax_func"], n
        assert not any(k.startswith("relax_") for k in b.rewards[n].params), n
        assert b.rewards[n].weight == a.rewards[n].weight, n
    for n in set(_RELAXED) - set(_UNRELAXED):
        assert b.rewards[n].func is xr.sprint_relaxed, n
    assert b.rewards["wheel_retouch"].weight < 0 and b.rewards["diagonal_stance_match"].weight < 0


def test_everything_else_is_a10():
    a, b = _cfgs()
    for part in ("observations", "actions", "terminations", "events", "commands", "curriculum"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert a.decimation == b.decimation and a.episode_length_s == b.episode_length_s


def test_play_cfg_builds():
    a, b = _cfgs(play=True)
    assert repr(a.curriculum) == repr(b.curriculum)
    assert "wheel_retouch" in b.rewards


def test_rl_cfg_is_a10_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_sprint_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_rear_stroke_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_rear_stroke"
    da.pop("experiment_name")
    assert da == db
