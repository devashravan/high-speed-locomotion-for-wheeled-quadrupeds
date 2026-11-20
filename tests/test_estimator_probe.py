"""Estimator probe (20 Nov): probe env configs, label terms and the fit
script's data handling (``scripts/mjlab/estimator_probe_fit.py``)."""

import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.estimator_probe_env_cfg import (
    PROBE_LABELS,
    dhav1w_estimator_probe_robust3_env_cfg,
    dhav1w_estimator_probe_sprint8_hist12_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint8_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs

_FIT = Path(__file__).resolve().parents[1] / "scripts" / "mjlab" / "estimator_probe_fit.py"


def _fit_module():
    spec = importlib.util.spec_from_file_location("estimator_probe_fit", _FIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ configs


def test_probe_cfgs_keep_the_donor_actor():
    for probe_fn, donor_fn, vmax in (
        (dhav1w_estimator_probe_robust3_env_cfg, dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg, 7.5),
        (dhav1w_estimator_probe_sprint8_hist12_env_cfg, dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg, 6.5),
    ):
        cfg, donor = probe_fn(), donor_fn(play=True)
        actor = copy.deepcopy(donor.observations["actor"])
        actor.enable_corruption = True  # the only change: noise on, as in training
        assert repr(cfg.observations["actor"]) == repr(actor)
        assert repr(cfg.observations["actor"].terms) == repr(donor_fn().observations["actor"].terms)
        hist = copy.deepcopy(actor)
        hist.history_length = 50
        assert repr(cfg.observations["probe_history"]) == repr(hist)
        assert list(cfg.observations["probe_labels"].terms) == [g for g, _ in PROBE_LABELS]
        assert cfg.observations["probe_labels"].enable_corruption is False
        # actuators, actions, decimation unchanged
        assert repr(cfg.scene.entities) == repr(donor.scene.entities)
        assert repr(cfg.actions) == repr(donor.actions)
        assert (cfg.decimation, cfg.sim.mujoco.timestep) == (donor.decimation, donor.sim.mujoco.timestep)
        # payload: judge's 10 kg cap, whole-robot COM box, on every reset, the only trunk-mass event
        p = cfg.events["payload"]
        assert p.func is xdr.payload_whole_body_com and p.mode == "reset"
        assert p.params["mass_range"] == (0.0, 10.0)
        assert (p.params["shift_x"], p.params["shift_y"], p.params["shift_z"]) == ((-0.07, 0.07), (-0.07, 0.07), (0.0, 0.14))
        assert not [k for k, e in cfg.events.items()
                    if e.func in (xdr.lane_payload, xdr.pseudo_inertia_with_zero_frac)]
        # terrain: Robust3's, random rows; commands up to the donor's limit
        gen = cfg.scene.terrain.terrain_generator
        assert list(gen.sub_terrains) == ["flat", "random_rough", "obstacles", "curbs", "curbs_inv"]
        assert cfg.scene.terrain.max_init_terrain_level == gen.num_rows - 1
        tw = cfg.commands["twist"]
        assert tw.ranges.lin_vel_x == (0.0, vmax) and tw.rel_heading_envs == 0.0
        assert cfg.episode_length_s == 20.0


# ------------------------------------------------------------------ labels


def _yaw_quat(yaw):
    return torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])


def test_terrain_plane_label_recovers_slope_in_yaw_frame():
    # Ground z = 0.10 * x_fwd - 0.05 * y_left in the robot's yaw frame, robot yawed 60 deg.
    yaw = math.radians(60.0)
    gx, gy = torch.meshgrid(torch.linspace(-0.8, 0.8, 17), torch.linspace(-0.5, 0.5, 11), indexing="ij")
    xf, yl = gx.reshape(-1), gy.reshape(-1)
    c, s = math.cos(yaw), math.sin(yaw)
    base = torch.tensor([3.0, -2.0, 0.5])
    wx, wy = base[0] + c * xf - s * yl, base[1] + s * xf + c * yl
    wz = 0.10 * xf - 0.05 * yl
    hit = torch.stack((wx, wy, wz), -1).unsqueeze(0)
    dist = torch.ones(1, hit.shape[1])
    dist[0, :5] = -1.0  # a few misses, left out of the fit
    hit[0, :5, 2] = 99.0
    sensor = SimpleNamespace(data=SimpleNamespace(hit_pos_w=hit, distances=dist))
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=base.unsqueeze(0), root_link_quat_w=_yaw_quat(yaw)))
    env = SimpleNamespace(scene={"terrain_scan": sensor, "robot": robot})
    out = xobs.terrain_plane_label(env)
    assert torch.allclose(out[0, :2], torch.tensor([0.10, -0.05]), atol=1e-4), out
    assert float(out[0, 2]) < 1e-4  # a plane: no roughness


def test_wheel_clearance_and_payload_labels():
    heights = torch.full((2, 4, 9), 0.30)
    heights[:, :, 4] = torch.tensor([[0.086, 0.136, 0.086, 0.5], [0.086, 0.086, 0.086, 0.086]])
    dist = torch.ones(2, 36)
    dist[1, 4 * 9 + 4 - 9] = -1.0  # RR centre ray of env 1 missed
    sensor = SimpleNamespace(data=SimpleNamespace(heights=heights, distances=dist))
    env = SimpleNamespace(scene={"foot_terrain_patch": sensor}, num_envs=2, device="cpu")
    out = xobs.wheel_clearance_label(env, max_clearance=0.4)
    assert torch.allclose(out[0], torch.tensor([0.0, 0.05, 0.0, 0.4]), atol=1e-6)
    assert torch.allclose(out[1], torch.tensor([0.0, 0.0, 0.0, 0.4]), atol=1e-6)

    assert torch.equal(xobs.payload_label(env), torch.zeros(2, 4))
    env._xt_payload_kg = torch.tensor([0.0, 10.0])
    env._xt_payload_shift = torch.tensor([[0.0, 0.0, 0.0], [0.07, -0.07, 0.14]])
    assert torch.allclose(xobs.payload_label(env)[1], torch.tensor([10.0, 0.07, -0.07, 0.14]))


# ------------------------------------------------------------------ fit script


def test_frame_major_and_ridge_recover_a_linear_label():
    fit = _fit_module()
    torch.manual_seed(0)
    n, h, dims = 4000, 50, [3, 16, 2]
    fm = torch.randn(n, h, sum(dims))                       # frame-major ground truth
    parts, c = [], 0
    for d in dims:                                          # build the term-major layout
        parts.append(fm[:, :, c : c + d].reshape(n, h * d))
        c += d
    tm = torch.cat(parts, 1)
    assert torch.equal(fit.frame_major(tm, h, dims), fm)
    # label = a linear function of the LAST frame only: ridge on 12 frames finds it.
    w = torch.randn(sum(dims))
    y = (fm[:, -1] @ w).unsqueeze(-1)
    idx = torch.arange(n)
    mu, sd = fit.input_stats(fm, idx[:3000], 12)
    pred = fit.fit_ridge(fm, y, idx[:3000], 12, mu, sd, lam=1e-6)(idx[3000:])
    assert fit.r2(pred[:, 0], y[3000:, 0]) > 0.999


def test_contact_scores():
    fit = _fit_module()
    t = torch.tensor([1.0, 1.0, 1.0, 0.0])
    p = torch.tensor([0.9, 0.8, 0.7, 0.9])                  # always "contact"
    acc, bal = fit.contact_scores(p, t)
    assert acc == 0.75 and bal == 0.5
