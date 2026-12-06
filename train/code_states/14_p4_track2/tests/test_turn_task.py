"""Run 3 (Phase3-Turn): the evaluator's course operator (scripts/eval_course_dhav1w.py) keeps the
test speed through a 1.4 m corridor with a 90 deg turn and caps yaw at 1 rad/s. model_14799
alone in that corridor, no push: finished at 1.0 and 1.2 m/s, stuck at 1.5, fell at 2.0
(analysis/run3). On the full course its cmd-2/3 runs end at the corridor mouth: the 30 N*s
lateral push spins it (+2.5 rad/s, roll -43 deg at 2 m/s) and it tracks the saturated -1 rad/s
recovery at 0.5-0.85, so it arrives 1.2-2.5 m off the line.

Run 3: the TARGET speed obeys a lateral-acceleration budget (||v_xy|| * |wz| <= a), the sprint
lane also turns, sprint pay needs the commanded yaw rate, and some pushes are lateral and up to
0.15 s long. Obs groups are untouched."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_course_env_cfg import dhav1w_phase3_course_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_turn_env_cfg import dhav1w_phase3_turn_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import commands as xc
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

COLS = ("flat", "obstacles", "stairs")      # 1 row x 3 cols of 24 m tiles: y in [-36, 36)


def _term(cmd, budget=0.0, caps=None, ys=None):
    n = len(cmd)
    term = object.__new__(xc.XTerraVelocityCommand)
    pos = torch.zeros(n, 3)
    pos[:, 1] = torch.tensor(ys if ys is not None else [-30.0] * n)   # default: flat tile
    term.robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    term.vel_command_b = torch.tensor(cmd, dtype=torch.float)
    gen = SimpleNamespace(curriculum=True, size=(24.0, 24.0), sub_terrains={c: None for c in COLS})
    term._env = SimpleNamespace(
        device="cpu", num_envs=n,
        scene=SimpleNamespace(terrain=SimpleNamespace(
            terrain_types=torch.zeros(n, dtype=torch.long), terrain_origins=torch.zeros(1, 3, 3))),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
    )
    term.cfg = SimpleNamespace(terrain_target_caps=caps or {}, turn_accel_budget=budget)
    return term


def test_turn_budget_caps_the_target_speed_by_the_commanded_yaw_rate():
    cmd = [[3.0, 0.0, 1.0], [3.0, 0.0, 0.2], [5.0, 0.0, 0.0], [2.0, 0.0, -0.6], [0.5, 0.0, 1.0],
           [0.0, 2.0, 1.0]]
    term = _term(cmd, budget=1.0)
    tgt = term.target_command
    assert torch.allclose(tgt[0], torch.tensor([1.0, 0.0, 1.0]))          # corridor: 3 m/s -> 1
    assert torch.equal(tgt[1], term.vel_command_b[1])                     # 3 * 0.2 = 0.6 < 1
    assert torch.equal(tgt[2], term.vel_command_b[2])                     # straight: never capped
    assert torch.allclose(tgt[3], torch.tensor([1.0 / 0.6, 0.0, -0.6]))   # yaw sign kept
    assert torch.equal(tgt[4], term.vel_command_b[4])                     # already slow enough
    assert torch.allclose(tgt[5], torch.tensor([0.0, 1.0, 1.0]))          # ||xy|| (any direction)
    assert term.target_capped.tolist() == [True, False, False, True, False, True]


def test_turn_budget_and_terrain_caps_take_the_tighter():
    cmd = [[3.0, 0.0, 0.5], [3.0, 0.0, 1.0], [5.0, 0.0, 0.5], [5.0, 0.0, 0.0]]
    #       stairs (cap 1.0)  obstacles (1.5)  flat (none)      off the grid
    term = _term(cmd, budget=1.0, caps={"stairs": 1.0, "obstacles": 1.5},
                 ys=[30.0, 0.0, -30.0, 50.0])
    tgt = term.target_command
    assert torch.allclose(torch.linalg.norm(tgt[:, :2], dim=1), torch.tensor([1.0, 1.0, 2.0, 5.0]))


def test_no_budget_leaves_the_command_alone():
    term = _term([[3.0, 0.0, 1.0]], budget=0.0)
    assert torch.equal(term.target_command, term.vel_command_b)
    assert term.target_capped.tolist() == [False]


def test_sprint_turns_give_a_share_of_sprint_envs_a_yaw_rate():
    torch.manual_seed(0)
    n = 4000
    term = object.__new__(xc.XTerraVelocityCommand)
    term.vel_command_b = torch.zeros(n, 3)
    term.vel_command_b[:, 0] = 5.0
    term.cfg = SimpleNamespace(sprint_turn_frac=0.35, sprint_turn_wz=(0.2, 1.0))
    term._env = SimpleNamespace(device="cpu", num_envs=n)
    ids = torch.arange(0, n, 2)                       # only these are sprint envs
    term._sprint_turns(ids)
    wz = term.vel_command_b[:, 2]
    assert torch.all(wz[1::2] == 0.0)                 # non-sprint envs untouched
    turning = wz[ids] != 0.0
    assert abs(turning.float().mean().item() - 0.35) < 0.04
    mag = wz[ids][turning].abs()
    assert mag.min() >= 0.2 - 1e-6 and mag.max() <= 1.0 + 1e-6
    assert (wz[ids][turning] > 0).any() and (wz[ids][turning] < 0).any()
    assert torch.all(term.vel_command_b[:, 0] == 5.0)


def test_sprint_turns_off_by_default():
    term = object.__new__(xc.XTerraVelocityCommand)
    term.vel_command_b = torch.zeros(4, 3)
    term.cfg = SimpleNamespace()
    term._env = SimpleNamespace(device="cpu", num_envs=4)
    term._sprint_turns(torch.arange(4))
    assert torch.all(term.vel_command_b == 0.0)


def _sprint_env(cmd, vx, wz):
    asset = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[v, 0.0, 0.0] for v in vx]),
        root_link_ang_vel_b=torch.tensor([[0.0, 0.0, w] for w in wz])))
    cmd_t = torch.tensor(cmd, dtype=torch.float)
    return SimpleNamespace(scene={"robot": asset},
                           command_manager=SimpleNamespace(get_command=lambda name: cmd_t))


def test_sprint_pay_needs_the_commanded_yaw_rate():
    env = _sprint_env([[5.0, 0.0, 0.2], [5.0, 0.0, 0.2], [5.0, 0.0, 0.0], [3.0, 0.0, 0.2]],
                      vx=[5.0, 5.0, 5.0, 5.0], wz=[0.2, -0.05, 0.4, 0.2])
    r = xr.sprint_speed(env, "twist_target", yaw_std=0.25)
    assert math.isclose(r[0].item(), 2.0, rel_tol=1e-6)                            # tracked
    assert math.isclose(r[1].item(), 2.0 * math.exp(-(0.25 / 0.25) ** 2), rel_tol=1e-5)
    assert math.isclose(r[2].item(), 2.0, rel_tol=1e-6)    # straight command: yaw not checked
    assert r[3].item() == 0.0                               # target below the sprint floor
    r0 = xr.sprint_speed(env, "twist_target")               # default: Sprint2's pay unchanged
    assert torch.allclose(r0, torch.tensor([2.0, 2.0, 2.0, 0.0]))


class _FakeAsset:
    def __init__(self, heading):
        self.data = SimpleNamespace(heading_w=torch.tensor(heading))
        self.forces = None

    def write_external_wrench_to_sim(self, forces, torques, env_ids=None, body_ids=None):
        self.forces = (forces.clone(), env_ids.clone())


def _push(heading):
    n = len(heading)
    p = object.__new__(xdr.horizontal_push_impulse)
    p._step_dt = 0.02
    p._device = "cpu"
    p._num_bodies = 1
    p._body_ids = [0]
    p._asset = _FakeAsset(heading)
    p._active = torch.zeros(n, dtype=torch.bool)
    p._time_remaining = torch.zeros(n)
    p._interval_time_left = torch.zeros(n)
    p._sample_cooldown = lambda k: torch.full((k,), 5.0)
    return p


def test_lateral_pushes_are_perpendicular_to_the_heading():
    torch.manual_seed(0)
    heading = [0.0, 0.5 * math.pi, 1.0, -2.0] * 50
    p = _push(heading)
    p(None, None, force_magnitude=(200.0, 200.0), duration_s=(0.1, 0.15), cooldown_s=(5.0, 5.0),
      asset_cfg=None, lateral_frac=1.0)
    f, ids = p._asset.forces
    yaw = torch.tensor(heading)[ids]
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=1)
    fxy = f[:, 0, :2]
    assert torch.allclose(torch.linalg.norm(fxy, dim=1), torch.full((len(ids),), 200.0), atol=1e-3)
    assert torch.allclose((fxy * fwd).sum(dim=1), torch.zeros(len(ids)), atol=1e-3)   # no fore-aft
    left = fxy[:, 1] * fwd[:, 0] - fxy[:, 0] * fwd[:, 1]
    assert (left > 0).any() and (left < 0).any()                                       # both sides
    assert torch.all(f[:, 0, 2] == 0.0)
    assert p._time_remaining.min() >= 0.1 - 1e-6 and p._time_remaining.max() <= 0.15 + 1e-6


def test_push_default_keeps_a_random_heading():
    torch.manual_seed(1)
    heading = [0.0] * 400
    p = _push(heading)
    p(None, None, force_magnitude=(200.0, 200.0), duration_s=(0.1, 0.1), cooldown_s=(5.0, 5.0),
      asset_cfg=None)
    fxy = p._asset.forces[0][:, 0, :2]
    assert (fxy[:, 0].abs() > 150.0).any()       # some pushes along the heading


def test_turn_env_cfg():
    c = dhav1w_phase3_turn_env_cfg(stage=5)
    base = dhav1w_phase3_course_env_cfg(stage=5)
    tw = c.commands["twist"]
    assert tw.turn_accel_budget == 1.0
    assert tw.sprint_turn_frac == 0.35 and tw.sprint_turn_wz == (0.0, 1.0)
    assert c.rewards["sprint_speed"].params["yaw_std"] == 0.25
    assert c.rewards["sprint_speed"].params["command_name"] == "twist_target"
    push = c.events["push_force"].params
    assert push["lateral_frac"] == 0.5 and push["duration_s"] == (0.1, 0.15)
    assert push["force_magnitude"] == base.events["push_force"].params["force_magnitude"]
    # everything Run 2 built is still there
    assert tw.terrain_target_caps == base.commands["twist"].terrain_target_caps
    assert c.curriculum["terrain_target_caps"].params == base.curriculum["terrain_target_caps"].params
    assert list(c.curriculum) == list(base.curriculum)
    assert set(c.rewards) == set(base.rewards)
    for name in c.observations:
        assert set(c.observations[name].terms) == set(base.observations[name].terms), name


def test_turn_budget_lets_the_corridor_speed_through():
    """14799 finished the corridor alone at 1.2 m/s and got stuck at 1.5 (analysis/run3): at the
    operator's 1 rad/s cap the budget must ask for no more than that."""
    c = dhav1w_phase3_turn_env_cfg(stage=5)
    assert c.commands["twist"].turn_accel_budget / 1.0 <= 1.2


def test_turn_play_cfg_has_no_pushes_or_curriculum():
    c = dhav1w_phase3_turn_env_cfg(play=True, stage=5)
    assert "push_force" not in c.events
    assert "terrain_target_caps" not in c.curriculum
