"""Tests for the robust stage: ``mdp/robust.py`` and ``rl/clearance_ppo.py``."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from xterra_loco.mjlab.rl import clearance_ppo as cp
from xterra_loco.mjlab.tasks.velocity.mdp import robust as rb

XML = Path(cp.__file__).resolve().parents[1] / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"
LEGS = ("FL", "FR", "RL", "RR")
DEFAULT = torch.tensor([[0.0, 0.65, -1.44], [0.0, 0.65, -1.44], [0.0, 0.87, -1.37528], [0.0, 0.87, -1.37528]])


# --------------------------------------------------------------------------- #
# Leg kinematics and the clearance loss                                        #
# --------------------------------------------------------------------------- #
def test_axle_positions_match_the_mjcf():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = np.zeros((4, 3))
        for i, leg in enumerate(LEGS):
            for k, j in enumerate(("hip", "thigh", "calf")):
                jid = model.joint(f"{leg}_{j}_joint").id
                lo, hi = model.jnt_range[jid]
                q[i, k] = rng.uniform(lo, hi)
                data.qpos[model.jnt_qposadr[jid]] = q[i, k]
        mujoco.mj_forward(model, data)
        base = model.body("base").id
        rot = data.xmat[base].reshape(3, 3)
        want = np.stack([rot.T @ (data.xpos[model.body(f"{leg}_wheel").id] - data.xpos[base]) for leg in LEGS])
        got = cp.axle_positions(torch.tensor(q, dtype=torch.float64)).numpy()
        assert np.abs(got - want).max() < 1e-6


def _alg(weight=10.0):
    alg = cp.ClearanceVelocityEstimatorPPO.__new__(cp.ClearanceVelocityEstimatorPPO)
    alg.clearance_weight = weight
    alg.clearance_d_min = 2 * cp.WHEEL_RADIUS + 0.03
    alg.clearance_lookahead_s = 0.06
    alg.clearance_kp, alg.clearance_kd = 40.0, 1.0
    alg._q_default = DEFAULT.clone()
    h = 6
    offs = [h * sum(cp._TERM_DIMS[:k]) for k in range(len(cp._TERM_DIMS))]
    alg._pos_start = offs[3] + (h - 1) * 16
    alg._vel_start = offs[4] + (h - 1) * 16
    alg._obs_dim = h * sum(cp._TERM_DIMS)
    return alg


def _obs(alg, q_rel=None, qd=None):
    obs = torch.zeros(1, alg._obs_dim)
    if q_rel is not None:
        obs[0, alg._pos_start:alg._pos_start + 16].view(4, 4)[:, :3] = q_rel
    if qd is not None:
        obs[0, alg._vel_start:alg._vel_start + 16].view(4, 4)[:, :3] = qd * cp._JOINT_VEL_SCALE
    return obs


def test_default_stance_has_clearance_and_no_loss():
    alg = _alg()
    assert float(cp.same_side_gaps(DEFAULT).min()) > alg.clearance_d_min + 0.1
    loss, frac, gap = alg.clearance_loss(_obs(alg), torch.zeros(1, 16))
    assert float(loss) == 0.0 and float(frac) == 0.0 and float(gap) > alg.clearance_d_min


def test_loss_fires_and_pushes_the_action_apart_when_targets_close_the_wheels():
    alg = _alg()
    # Front legs swept back, rear legs swept forward: the same-side wheels meet.
    q_rel = torch.zeros(4, 3)
    q_rel[:2, 1] = 0.5      # front thighs back
    q_rel[2:, 1] = -0.5     # rear thighs forward (gap 0.19 m, wheels not yet crossed)
    assert float(cp.same_side_gaps(DEFAULT + q_rel).min()) < alg.clearance_d_min
    a = torch.zeros(4, 4)
    a[:, 1] = q_rel[:, 1] / 0.25   # targets hold that pose
    action = a.view(1, 16).clone().requires_grad_(True)
    loss, frac, _ = alg.clearance_loss(_obs(alg, q_rel=q_rel), action)
    assert float(loss) > 0.0 and float(frac) == 1.0
    loss.backward()
    g = action.grad.view(4, 4)[:, 1]
    # Descending the loss opens the gap: front thigh targets forward (-), rear back (+).
    assert bool((g[:2] > 0).all()) and bool((g[2:] < 0).all())


def test_closing_speed_alone_triggers_the_predictive_loss():
    alg = _alg()
    q_rel = torch.zeros(4, 3)
    q_rel[:2, 1] = 0.4       # gap 0.255 m: clear while standing still
    q_rel[2:, 1] = -0.4
    a = torch.zeros(4, 4)
    a[:, 1] = q_rel[:, 1] / 0.25
    still, _, _ = alg.clearance_loss(_obs(alg, q_rel=q_rel), a.view(1, 16))
    qd = torch.zeros(4, 3)
    qd[:2, 1] = 6.0      # front thighs still swinging back
    qd[2:, 1] = -6.0     # rear thighs still swinging forward
    closing, _, _ = alg.clearance_loss(_obs(alg, q_rel=q_rel, qd=qd), a.view(1, 16))
    assert float(still) == 0.0 and float(closing) > 0.0


# --------------------------------------------------------------------------- #
# Termination and rewards                                                      #
# --------------------------------------------------------------------------- #
def _contact_env(force, step):
    return SimpleNamespace(
        scene={"self_contact": SimpleNamespace(data=SimpleNamespace(force=force, found=None))},
        common_step_counter=step, num_envs=force.shape[0], device="cpu")


def test_self_contact_termination_ramps_to_certain():
    f = torch.zeros(4000, 4, 3)
    f[:2000, 0, 0] = 5.0
    early = rb.self_contact_ramped(_contact_env(f, 0), p_start=0.2, ramp_steps=7200)
    late = rb.self_contact_ramped(_contact_env(f, 7200), p_start=0.2, ramp_steps=7200)
    assert not bool(early[2000:].any()) and not bool(late[2000:].any())
    assert 0.12 < float(early[:2000].float().mean()) < 0.28
    assert bool(late[:2000].all())
    assert rb.self_contact_any(_contact_env(f, 0)).sum() == 2000


def test_thigh_stroke_share_and_calf_reserve(monkeypatch):
    stance = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
    monkeypatch.setattr(rb, "_stance", lambda env, name: stance)
    monkeypatch.setattr(rb, "speed_gate", lambda env, cmd, v0, v1: torch.ones(1))
    tau = torch.zeros(1, 4, 3)
    qd = torch.zeros(1, 4, 3)
    tau[0, 0] = torch.tensor([0.0, 20.0, 40.0]); qd[0, 0] = torch.tensor([0.0, 9.0, 1.0])   # stance: thigh 180 W, calf 40 W
    tau[0, 1] = torch.tensor([0.0, 0.0, 80.0]); qd[0, 1] = torch.tensor([0.0, 0.0, 9.0])    # swing: ignored by the share
    tau[0, 3] = torch.tensor([0.0, -10.0, 0.0]); qd[0, 3] = torch.tensor([0.0, 5.0, 0.0])   # stance, braking: counts 0
    data = SimpleNamespace(qfrc_actuator=tau.view(1, 12), joint_vel=qd.view(1, 12))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, num_envs=1)
    cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    share = rb.thigh_stroke_share(env, "wheels", "twist", cfg, p_floor=20.0)
    assert abs(float(share) - 180.0 / (180.0 + 40.0 + 20.0)) < 1e-6
    over = rb.calf_speed_over_reserve(env, "twist", cfg, reserve_frac=0.70, no_load_speed=9.52)
    assert abs(float(over) - (9.0 / 9.52 - 0.70) ** 2) < 1e-6


# --------------------------------------------------------------------------- #
# Lanes, payload box and curricula                                             #
# --------------------------------------------------------------------------- #
def test_lane_is_fixed_and_close_to_its_fraction():
    env = SimpleNamespace(num_envs=1536, device="cpu")
    lane = rb.robust_lane(env, 0.6)
    assert lane is rb.robust_lane(env, 0.6)
    assert abs(float(lane.float().mean()) - 0.6) < 0.01


def test_payload_box_grows_with_severity_on_the_robust_lane_only(monkeypatch):
    calls = []
    monkeypatch.setattr(rb, "pseudo_inertia_with_zero_frac",
                        lambda env, ids, **kw: calls.append((ids.clone(), kw)))
    env = SimpleNamespace(num_envs=100, device="cpu", _xt_robust_sev=0.5)
    lane = rb.robust_lane(env, 0.6)
    rb.payload_com_lanes(env, None, alpha_range=(0.0, 0.43), t1_range=(-0.07, 0.07), t2_range=(-0.07, 0.07),
                         t3_range=(-0.03, 0.14), t1_range_end=(-0.133, 0.133), t2_range_end=(-0.133, 0.133),
                         t3_range_end=(-0.03, 0.266), robust_frac=0.6)
    (nom_ids, nom), (rob_ids, rob) = calls
    assert not bool(lane[nom_ids].any()) and bool(lane[rob_ids].all())
    assert nom["t1_range"] == (-0.07, 0.07) and nom["t3_range"] == (-0.03, 0.14)
    assert rob["t1_range"] == pytest.approx((-0.1015, 0.1015)) and rob["t3_range"] == pytest.approx((-0.03, 0.203))


def _terrain_env(types, levels, fell, step=10):
    names = ["flat", "curb_rings", "blocks"]
    n = len(types)
    moves = {}
    terrain = SimpleNamespace(
        terrain_types=torch.tensor(types), terrain_levels=torch.tensor(levels),
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=dict.fromkeys(names))),
        update_env_origins=lambda ids, up, down: moves.update(up=up.clone(), down=down.clone()),
    )
    table = torch.full((3, 2), float("inf"))
    table[1, 0] = table[2, 0] = 3.0
    term = SimpleNamespace(metrics={"expected_net_dx": torch.full((n,), 10.0), "expected_net_dy": torch.zeros(n)},
                           _terrain_cap_table=lambda: table)
    pos = torch.zeros(n, 3)
    pos[:, 0] = 9.5  # covered 95 % of the commanded 10 m
    env = SimpleNamespace(
        scene=SimpleNamespace(terrain=terrain, env_origins=torch.zeros(n, 3),
                              __getitem__=None),
        command_manager=SimpleNamespace(get_term=lambda name: term),
        termination_manager=SimpleNamespace(terminated=torch.tensor(fell)),
        common_step_counter=step, num_envs=n, device="cpu",
    )
    env.scene = _Scene(env.scene, SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos)))
    return env, moves, table


class _Scene:
    def __init__(self, ns, robot):
        self.terrain, self.env_origins, self._robot = ns.terrain, ns.env_origins, robot

    def __getitem__(self, key):
        return self._robot


def test_terrain_promotion_is_gated_on_the_columns_fall_share():
    # 200 curb envs with 30 % falls, 200 block envs with 5 % falls.
    types = [1] * 200 + [2] * 200
    fell = [True] * 60 + [False] * 140 + [True] * 10 + [False] * 190
    env, moves, _ = _terrain_env(types, [5] * 400, fell)
    ids = torch.arange(400)
    out = rb.terrain_levels_fall_gated(env, ids, "twist", promote_ratio=0.8, max_fall_up=0.15, min_episodes=150)
    assert float(out["fall_rate/curb_rings"]) == pytest.approx(0.30)
    assert float(out["gate/curb_rings"]) == 0.0 and float(out["gate/blocks"]) == 1.0
    assert not bool(moves["up"][:200].any())                 # curbs: gate shut, no promotion
    assert int(moves["up"][200:].sum()) == 190               # blocks: every clean run promotes
    assert int(moves["down"].sum()) == 70                    # falls still demote on both


def test_column_caps_follow_fall_share_and_level():
    types = [1] * 200 + [2] * 200
    env, _, table = _terrain_env(types, [13] * 400, [False] * 400)
    cols = {"curb_rings": (3.0, 4.5, 12.0), "blocks": (3.0, 4.5, 12.0)}
    ids = torch.arange(400)
    rb.terrain_levels_fall_gated(env, ids, "twist", min_episodes=150)          # 0 % falls on both
    out = rb.column_speed_caps_gated(env, ids, "twist", columns=cols, cooldown_steps=100)
    assert float(out["cap/blocks"]) == 3.0                                      # inside the cooldown
    env.common_step_counter = 200
    out = rb.column_speed_caps_gated(env, ids, "twist", columns=cols, cooldown_steps=100)
    assert float(out["cap/blocks"]) == 3.25 and float(table[2, 0]) == 3.25
    # Curbs start falling 40 %: their cap comes down, blocks keep rising.
    env.termination_manager.terminated = torch.tensor([True] * 80 + [False] * 320)
    rb.terrain_levels_fall_gated(env, ids, "twist", min_episodes=150)
    env.common_step_counter = 400
    out = rb.column_speed_caps_gated(env, ids, "twist", columns=cols, cooldown_steps=100)
    assert float(out["cap/curb_rings"]) == 3.0 and float(out["cap/blocks"]) == 3.5
    # A column below its level bar does not rise even with no falls.
    env.scene.terrain.terrain_levels = torch.tensor([5] * 400)
    env.termination_manager.terminated = torch.tensor([False] * 400)
    rb.terrain_levels_fall_gated(env, ids, "twist", min_episodes=150)
    env.common_step_counter = 600
    out = rb.column_speed_caps_gated(env, ids, "twist", columns=cols, cooldown_steps=100)
    assert float(out["cap/blocks"]) == 3.5


def test_severity_rises_only_while_the_robust_lane_costs_few_extra_falls():
    n = 2000
    env = SimpleNamespace(num_envs=n, device="cpu", common_step_counter=10,
                          termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)))
    lane = rb.robust_lane(env, 0.6)
    ids = torch.arange(n)

    def run(extra, step):
        fell = torch.rand(n) < 0.10
        fell |= lane & (torch.rand(n) < extra)
        env.termination_manager.terminated = fell
        env.common_step_counter = step
        return rb.robust_severity(env, ids, robust_frac=0.6, cooldown_steps=100, min_episodes=300)

    torch.manual_seed(0)
    run(0.0, 10)                                   # creates the state
    out = run(0.0, 200)
    assert float(out["severity"]) == pytest.approx(0.1) and abs(float(out["excess"])) < 0.05
    out = run(0.30, 400)                           # +30 points of falls: back off
    assert float(out["severity"]) == pytest.approx(0.0) and float(out["excess"]) > 0.15
    out = run(0.10, 600)                           # +10 points: hold
    assert float(out["severity"]) == pytest.approx(0.0)
