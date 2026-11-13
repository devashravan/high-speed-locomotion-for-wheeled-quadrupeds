"""Phase4-Track: one velocity tracker on the problem statement's terrain. No speed bonus, no
gait-prescribing terms, no stairs / bars / drop; the forward cap rises 6 -> 9 m/s only while the
at-cap tracking error and fall fraction stay low; wheels must keep clear of each other."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.deploy.mjlab_writer import twist_envelope
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_robust_env_cfg import dhav1w_phase3_robust_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track_env_cfg import dhav1w_phase4_track_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

REPO = Path(__file__).resolve().parents[1]
PS_COLUMNS = ["flat", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "obstacles"]


def test_terrain_is_the_problem_statement_envelope():
    gen = dhav1w_phase4_track_env_cfg(stage=5).scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == PS_COLUMNS                      # no stairs, bars or drop
    assert abs(sum(s.proportion for s in gen.sub_terrains.values()) - 1.0) < 1e-9
    assert gen.sub_terrains["obstacles"].obstacle_height_range == (0.02, 0.10)
    assert gen.sub_terrains["random_rough"].noise_range[1] <= 0.10
    for n in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
        assert gen.sub_terrains[n].slope_range[1] <= 0.27            # 15 deg


def test_rewards_track_the_command_and_prescribe_no_gait():
    cfg = dhav1w_phase4_track_env_cfg(stage=5)
    R = cfg.rewards
    for gone in ("sprint_speed", "wheel_air_time", "bound_gait", "riser_lift", "riser_push",
                 "pair_double_lift", "terrain_rise"):
        assert gone not in R, gone
    tx = R["track_lin_vel_x"].params
    assert (tx["k"], tx["std_min"], tx["std_max"]) == (0.2, 0.25, pytest.approx(1.8))
    ta = R["track_avg_lin_vel_xy"].params
    assert (ta["k"], ta["std_min"], ta["std_max"]) == (0.2, 0.25, pytest.approx(1.2))
    assert R["track_lin_vel_x_lin"].weight == 1.0 and R["track_lin_vel_x_lin"].params["scale"] == 9.0
    assert R["directional_progress"].params["max_progress_rate"] == 9.0
    sr = R["stance_retraction"].params
    assert sr["need_floor"] == 3.3 and sr["max_rate"] == 5.5
    wc = R["wheel_clearance"]
    assert wc.func is xr.wheel_clearance and wc.weight == -1.0
    assert R["self_collision"].weight == -10.0 and "self_collision" in cfg.terminations
    for name, t in R.items():                                         # rewards read the target
        for k in ("command_name", "_cmd"):
            assert t.params.get(k, "twist_target") in ("twist_target", "base_pose"), name


def test_commands_are_one_lane_up_to_a_cap_that_must_be_earned():
    cfg = dhav1w_phase4_track_env_cfg(stage=5)
    tw = cfg.commands["twist"]
    assert tw.rel_sprint_envs == 0.0 and tw.sprint_turn_frac == 0.0
    assert tw.straight_above_vx == 3.0 and tw.turn_accel_budget == 2.0
    assert tw.rel_dash_envs == 0.25 and tw.dash_cap_band == 0.15
    assert set(tw.terrain_target_caps) == {"obstacles", "random_rough"}
    assert tw.terrain_yaw_caps == {} and tw.terrain_speed_caps == {}
    sp = cfg.curriculum["speed_levels"].params
    assert (sp["x_min"], sp["x_max"], sp["step"]) == (6.0, 9.0, 0.1)
    assert sp["max_fall_frac_up"] == 0.05 and sp["min_fall_frac_down"] == 0.15
    assert sp["promote_err"] == 0.05 and sp["max_abs_err_up"] == 0.30
    assert sp["exam_terrains"] == ("flat",)
    caps = cfg.curriculum["terrain_target_caps"].params
    assert caps["caps"] == {"obstacles": (1.5, 4.0), "random_rough": (4.5, 9.0)}
    assert set(caps["exam_min_row"]) == {"obstacles", "random_rough"}
    assert cfg.curriculum["terrain_levels"].params["promote_ratio_by_terrain"] == {}
    assert twist_envelope(cfg.commands, cfg.curriculum)["lin_vel_x"] == [-1.0, 9.0]


def test_payload_corners_pushes_and_the_actor_contract_are_kept():
    cfg = dhav1w_phase4_track_env_cfg(stage=5)
    rob = dhav1w_phase3_robust_env_cfg(stage=5)
    assert cfg.events["base_inertia"].params["corner_frac"] == 0.3
    assert cfg.events["push_force"].params["force_magnitude"] == (150.0, 250.0)
    for g in ("actor", "critic", "estimator_target"):
        assert list(cfg.observations[g].terms) == list(rob.observations[g].terms), g
    assert list(cfg.actions) == list(rob.actions)


def test_play_cfg():
    cfg = dhav1w_phase4_track_env_cfg(play=True, stage=5)
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == PS_COLUMNS
    assert cfg.commands["twist"].ranges.lin_vel_x == (-1.0, 9.0)
    assert "sprint_speed" not in cfg.rewards and not cfg.curriculum


# ---------------------------------------------------------------- new / changed mdp terms
def _retraction_env(cmd_vx, v_body, v_axle_x, force_n):
    B, W = 1, 4
    twist = torch.tensor([[cmd_vx, 0.0, 0.0]])
    force = torch.zeros(B, W, 3)
    force[0, :, 2] = torch.tensor(force_n)
    sensor = SimpleNamespace(data=SimpleNamespace(force=force, force_history=force.unsqueeze(2)))
    site_v = torch.zeros(B, W, 3)
    site_v[0, :, 0] = torch.tensor(v_axle_x)
    robot = SimpleNamespace(data=SimpleNamespace(
        site_lin_vel_w=site_v, root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        root_link_lin_vel_b=torch.tensor([[v_body, 0.0, 0.0]])))
    return SimpleNamespace(num_envs=B, device="cpu", step_dt=0.02,
                           scene={"wheels_ground_contact": sensor, "robot": robot},
                           command_manager=SimpleNamespace(get_command=lambda n: twist))


SITE = SceneEntityCfg("robot", site_names=("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True)
SITE.site_ids = [0, 1, 2, 3]
RETRACT = dict(sensor_name="wheels_ground_contact", site_cfg=SITE, command_name="twist",
               v0=3.0, v1=3.5, max_rate=5.5)


def test_stance_retraction_pays_only_the_sweep_the_command_needs():
    # Body 5.9 m/s, two wheels down with their axles at 3.3 m/s: a 2.6 m/s sweep.
    down = [100.0, 100.0, 0.0, 0.0]
    at = lambda cmd: xr.stance_retraction(  # noqa: E731
        _retraction_env(cmd, 5.9, [3.3] * 4, down), need_floor=3.3, **RETRACT).item()
    assert at(5.0) == pytest.approx(1.7, abs=1e-5)      # a 5 m/s command needs 1.7 m/s of sweep
    assert at(3.5) == pytest.approx(0.2, abs=1e-5)      # 3.5 needs 0.2: running 5.9 pays no more
    assert at(8.0) == pytest.approx(2.6, abs=1e-5)      # 8 needs 4.7: all of the 2.6 is paid
    old = xr.stance_retraction(_retraction_env(3.5, 5.9, [3.3] * 4, down), **RETRACT).item()
    assert old == pytest.approx(2.6, abs=1e-5)          # without need_floor: unchanged behaviour


def _clearance_env(points):
    robot = SimpleNamespace(data=SimpleNamespace(site_pos_w=torch.tensor([points], dtype=torch.float32)))
    return SimpleNamespace(num_envs=1, device="cpu", scene={"robot": robot})


def test_wheel_clearance_is_zero_at_the_stance_and_ramps_to_one_per_touching_pair():
    stance = [[0.23, 0.20, 0.0], [0.23, -0.20, 0.0], [-0.31, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    kw = dict(site_cfg=SITE, d_safe=0.26, d_touch=0.18)
    assert xr.wheel_clearance(_clearance_env(stance), **kw).item() == 0.0
    narrow = [[0.23, 0.11, 0.0], [0.23, -0.11, 0.0], [-0.31, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(narrow), **kw).item() == pytest.approx(0.5, abs=1e-5)   # 0.22 m
    touch = [[0.23, 0.05, 0.0], [0.23, -0.05, 0.0], [-0.31, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(touch), **kw).item() == pytest.approx(1.0)              # 0.10 m
    fore_aft = [[0.00, 0.20, 0.0], [0.23, -0.20, 0.0], [-0.20, 0.20, 0.0], [-0.31, -0.20, 0.0]]
    assert xr.wheel_clearance(_clearance_env(fore_aft), **kw).item() == pytest.approx(0.75, abs=1e-5)  # FL-RL 0.20 m


def test_track_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert 'stairs' not in c.scene.terrain.terrain_generator.sub_terrains\n"
        "assert 'sprint_speed' not in c.rewards and 'wheel_clearance' in c.rewards\n"
        "r = load_rl_cfg(t)\n"
        "assert r.algorithm.entropy_coef == 0.001 and r.actor.distribution_cfg['std_range'][1] == 0.4\n"
        "print('TRACK_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "TRACK_OK" in out.stdout
