"""Unit tests for ``rewards.stance_sweep``'s per-stance logic on a fake env
(one env, one wheel moving; no simulator)."""

from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

DT = 0.02
PHYS = 0.005
W = 4
CENTER = (0.0, 0.0, 0.0, 0.0)


class _Asset:
    def __init__(self):
        self.data = SimpleNamespace(
            heading_w=torch.zeros(1),
            site_pos_w=torch.zeros(1, W, 3),
            body_link_pos_w=torch.zeros(1, W, 3),
            site_lin_vel_w=torch.zeros(1, W, 3),
            body_link_ang_vel_w=torch.zeros(1, W, 3),
        )


class _Env:
    def __init__(self, vx_cmd=4.0):
        self.asset = _Asset()
        self.contact = SimpleNamespace(data=SimpleNamespace(force_history=torch.zeros(1, W, 4, 3)))
        self.scene = {"robot": self.asset, "contact": self.contact}
        cmd = torch.tensor([[vx_cmd, 0.0, 0.0]])
        self.command_manager = SimpleNamespace(get_command=lambda name: cmd)
        self.episode_length_buf = torch.tensor([1])
        self.physics_dt = PHYS
        self.step_dt = DT


def _cfg(env):
    ids = list(range(W))
    return {
        "sensor_name": "contact",
        "command_name": "twist",
        "site_cfg": SimpleNamespace(name="robot", site_ids=ids),
        "hip_cfg": SimpleNamespace(name="robot", body_ids=ids),
        "wheel_body_cfg": SimpleNamespace(name="robot", body_ids=ids),
        "window_center": CENTER,
        "window_half": 0.08,
        "min_stroke": 0.03,
        "max_slip": 0.2,
        "v0": 0.0,
        "v1": 1e-3,
        "gate_on": "vx",
    }


def _run(env, xs, contact_subs, push=60.0, slip=0.0):
    """Wheel 0 at axle-hip offsets ``xs`` (one per step), in contact for
    ``contact_subs[k]`` of 4 substeps, pushing the ground backward by ``push``
    N (ground pushes the wheel forward: propulsive when > 0). Returns the
    per-step rewards."""
    out = []
    params = _cfg(env)
    for k, (x, n) in enumerate(zip(xs, contact_subs)):
        env.episode_length_buf = torch.tensor([k + 1])
        env.asset.data.site_pos_w[0, 0, 0] = x
        env.asset.data.site_lin_vel_w[0, 0, 0] = slip
        fh = torch.zeros(1, W, 4, 3)
        fh[0, 0, :n, 2] = -100.0  # wheel pushes down on the ground
        fh[0, 0, :n, 0] = -push  # wheel pushes the ground backward
        env.contact.data.force_history = fh
        out.append(float(xr.stance_sweep(env, **params)))
    return out


def _paid(stroke):
    return max(min(stroke - 0.03, 0.16 - 0.03), 0.0) / (4 * DT)


def test_clean_stance_pays_once_at_liftoff():
    r = _run(_Env(), [0.10, 0.05, 0.0, -0.05, -0.05, -0.05], [0, 4, 4, 4, 0, 0])
    # x is clipped to +-0.08: 0.08 -> -0.05 is 0.13 m, all of it in contact.
    assert r[:4] == [0.0] * 4 and r[5] == 0.0
    assert r[4] == pytest.approx(_paid(0.13), rel=1e-5)


def test_braking_stance_pays_nothing():
    r = _run(_Env(), [0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0], push=-60.0)
    assert sum(r) == 0.0


def test_tap_below_min_stroke_pays_nothing():
    r = _run(_Env(), [0.0, -0.01, -0.01], [0, 2, 0])
    assert sum(r) == 0.0


def test_overreach_is_not_paid():
    near = sum(_run(_Env(), [0.08, 0.0, -0.05, -0.05], [4, 4, 4, 0]))
    far = sum(_run(_Env(), [0.25, 0.0, -0.05, -0.05], [4, 4, 4, 0]))
    assert far == pytest.approx(near)


def test_knee_folding_cancels():
    # back 8 cm then forward 6 cm in the same stance: net 2 cm < min_stroke
    r = _run(_Env(), [0.04, -0.04, 0.02, 0.02], [4, 4, 4, 0])
    assert sum(r) == 0.0


def test_slipping_stance_pays_nothing():
    r = _run(_Env(), [0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0], slip=0.5)
    assert sum(r) == 0.0


def test_partial_contact_counts_its_fraction():
    full = sum(_run(_Env(), [0.06, 0.0, -0.06, -0.06], [4, 4, 4, 0]))
    half = sum(_run(_Env(), [0.06, 0.0, -0.06, -0.06], [4, 2, 2, 0]))
    assert full == pytest.approx(_paid(0.12), rel=1e-5)
    assert half == pytest.approx(_paid(0.06), rel=1e-5)


def test_below_gate_pays_nothing():
    env = _Env(vx_cmd=0.0)
    params = _cfg(env)
    params.update(v0=1.0, v1=2.0)
    assert xr.stance_sweep is not None
    r = []
    for k, (x, n) in enumerate(zip([0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0])):
        env.episode_length_buf = torch.tensor([k + 1])
        env.asset.data.site_pos_w[0, 0, 0] = x
        fh = torch.zeros(1, W, 4, 3)
        fh[0, 0, :n, 2] = -100.0
        fh[0, 0, :n, 0] = -60.0
        env.contact.data.force_history = fh
        r.append(float(xr.stance_sweep(env, **params)))
    assert sum(r) == 0.0


def test_slip_ignored_without_max_slip(monkeypatch):
    env = _Env()
    orig = _cfg

    def no_gate(e):
        p = orig(e)
        p["max_slip"] = None
        return p

    monkeypatch.setattr(__import__(__name__), "_cfg", no_gate)
    r = _run(env, [0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0], slip=0.5)
    assert sum(r) == pytest.approx(_paid(0.10), rel=1e-5)


def _run_load(env, xs, contact_subs, push, load, rolling):
    params = _cfg(env)
    params["rolling_resistance"] = rolling
    out = []
    for k, (x, n) in enumerate(zip(xs, contact_subs)):
        env.episode_length_buf = torch.tensor([k + 1])
        env.asset.data.site_pos_w[0, 0, 0] = x
        fh = torch.zeros(1, W, 4, 3)
        fh[0, 0, :n, 2] = -load
        fh[0, 0, :n, 0] = -push
        env.contact.data.force_history = fh
        out.append(float(xr.stance_sweep(env, **params)))
    return out


def test_rolling_drag_alone_does_not_withhold_pay():
    # Ground pushes the wheel back by 30 N under a 400 N load: rolling drag up
    # to 0.01 / 0.086 x 400 = 46.5 N, so the net braking is all rolling.
    xs, subs = [0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0]
    assert sum(_run_load(_Env(), xs, subs, push=-30.0, load=400.0, rolling=0.0)) == 0.0
    assert sum(_run_load(_Env(), xs, subs, push=-30.0, load=400.0, rolling=0.01)) == pytest.approx(_paid(0.10), rel=1e-5)


def test_braking_beyond_rolling_still_pays_nothing():
    # 80 N back under 400 N: 33.5 N more than rolling friction can take.
    xs, subs = [0.05, 0.0, -0.05, -0.05], [0, 4, 4, 0]
    assert sum(_run_load(_Env(), xs, subs, push=-80.0, load=400.0, rolling=0.01)) == 0.0
