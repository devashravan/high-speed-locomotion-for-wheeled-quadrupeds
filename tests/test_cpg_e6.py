"""E6 / E6c: phase lock, speed gate, contact-point slip, configs (CPU, no sim).

Run: pytest tests/test_cpg_e6.py -q
"""

from __future__ import annotations

import pytest
import torch

import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from xterra_loco.mjlab.tasks.velocity.mdp import cpg
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import contact_point_slip, cpg_speed_gate

TROT = torch.tensor([[0.5, 0.0, 0.0, 0.5]])
DUTY = torch.full((1, 4), 0.5)
NONE = torch.zeros(1, 4, dtype=torch.bool)


def _task(tag):
    return f"xTerra-Mjlab-Velocity-HighSpeedCpg{tag}-Dhav1w-Phase1"


# ------------------------------------------------------------- phase lock
def test_wrap_half():
    x = torch.tensor([0.0, 0.4, 0.6, -0.6, 0.999])
    assert torch.allclose(cpg.wrap_half(x), torch.tensor([0.0, 0.4, -0.4, 0.4, -0.001]), atol=1e-6)


def test_no_events_keeps_clock():
    g = torch.tensor([0.37])
    assert torch.equal(cpg.phase_lock(g, TROT, DUTY, NONE, NONE, 0.3), g)


def test_touchdown_pulls_toward_stance_start():
    # FR (offset 0) touches down -> its phase should be 0 -> clock 0.
    td = torch.tensor([[False, True, False, False]])
    g = torch.tensor([0.1])
    out = cpg.phase_lock(g, TROT, DUTY, td, NONE, 0.5)
    assert out.item() == pytest.approx(0.05)
    # Gain 1 snaps exactly; wraps across 1.0 correctly.
    out = cpg.phase_lock(torch.tensor([0.9]), TROT, DUTY, td, NONE, 1.0)
    assert out.item() == pytest.approx(0.0, abs=1e-6) or out.item() == pytest.approx(1.0)


def test_liftoff_pulls_toward_swing_start():
    # FL (offset 0.5, duty 0.5) lifts off -> clock d - phi = 0.
    lo = torch.tensor([[True, False, False, False]])
    out = cpg.phase_lock(torch.tensor([0.2]), TROT, DUTY, NONE, lo, 1.0)
    assert cpg.wrap_half(out).item() == pytest.approx(0.0, abs=1e-6)


def test_lock_converges_to_robot_stride():
    # Robot trots at the clock's frequency but 0.3 cycle out of phase; the
    # locked clock should end up matching the robot's events.
    dt, f, gain = 0.02, 1.5, 0.3
    robot = torch.tensor([0.3])
    g = torch.tensor([0.0])
    prev = cpg.leg_phases(robot, TROT) < DUTY
    for _ in range(400):
        robot = cpg.advance_clock(robot, torch.tensor([f]), dt)
        stance = cpg.leg_phases(robot, TROT) < DUTY
        g = cpg.phase_lock(g, TROT, DUTY, stance & ~prev, ~stance & prev, gain)
        g = cpg.advance_clock(g, torch.tensor([f]), dt)
        prev = stance
    assert abs(cpg.wrap_half(g - robot).item()) < 0.04


# ------------------------------------------------------------- speed gate
def test_speed_gate_ramp():
    v = torch.tensor([0.0, 3.0, 3.4, 3.55, 3.7, 5.0, -3.55])
    out = cpg_speed_gate(v, (3.4, 3.7))
    assert torch.allclose(out, torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.5]), atol=1e-5)
    assert torch.equal(cpg_speed_gate(v, None), torch.ones_like(v))


# ------------------------------------------------------ contact point slip
def test_contact_point_slip_flat_equals_xy():
    v = torch.tensor([[0.3, -0.4, 0.7]])
    assert contact_point_slip(v, torch.tensor([[0.0, 0.0, 1.0]])).item() == pytest.approx(0.5)


def test_contact_point_slip_on_riser():
    # Wheel against a riser (normal along x). Material sliding along the
    # face (a wheel spinning in place against it) is slip...
    n = torch.tensor([[-1.0, 0.0, 0.0]])
    assert contact_point_slip(torch.tensor([[0.0, 0.0, 1.2]]), n).item() == pytest.approx(1.2)
    # ...motion INTO the face (normal) is not.
    assert contact_point_slip(torch.tensor([[0.8, 0.0, 0.0]]), n).item() == pytest.approx(0.0)


# ---------------------------------------------------------------- configs
@pytest.fixture(scope="module")
def cfgs():
    return {t: load_env_cfg(_task(t)) for t in ("E1", "E5", "E6", "E6c")}


def test_e6_actor_and_actions_unchanged(cfgs):
    for t in ("E6", "E6c"):
        assert repr(cfgs[t].observations["actor"]) == repr(cfgs["E1"].observations["actor"])
        assert repr(cfgs[t].actions) == repr(cfgs["E1"].actions)
        assert repr(cfgs[t].scene.entities["robot"]) == repr(cfgs["E1"].scene.entities["robot"])


def test_e6_critic_matches_e5(cfgs):
    assert list(cfgs["E6"].observations["critic"].terms) == list(cfgs["E5"].observations["critic"].terms)
    assert list(cfgs["E6c"].observations["critic"].terms) == list(cfgs["E1"].observations["critic"].terms)


def test_e6_reward_weights_match_e5(cfgs):
    e5, e6 = cfgs["E5"].rewards, cfgs["E6"].rewards
    assert set(e5) == set(e6)
    for n in e5:
        assert e6[n].weight == e5[n].weight, n
    assert e6["cpg_swing_clearance"].params["speed_gate"] == (3.4, 3.7)
    assert e6["cpg_swing_contact_force"].params["speed_gate"] == (3.4, 3.7)
    assert "speed_gate" not in e5["cpg_swing_clearance"].params
    assert e6["cpg_stance_patch_slip"].params["contact_point_sensor_name"] == "wheels_contact_point"


def test_e6_cpg_command(cfgs):
    c = cfgs["E6"].commands["cpg"]
    assert (c.gait_mode, c.v_drive, c.lock_sensor_name) == ("speed_scheduled", 3.4, "wheels_ground_contact")
    assert cfgs["E5"].commands["cpg"].lock_sensor_name is None


def test_e6_probe_and_curriculum(cfgs):
    for t in ("E6", "E6c"):
        tw = cfgs[t].commands["twist"]
        assert (tw.rel_probe_envs, tw.probe_x_forward_only) == (0.20, True)
        assert repr(cfgs[t].curriculum) == repr(cfgs["E1"].curriculum)
    assert cfgs["E1"].commands["twist"].probe_x_forward_only is False


def test_e6_rl_cfg():
    for t in ("E6", "E6c"):
        rl = load_rl_cfg(_task(t))
        assert rl.actor.distribution_cfg["std_range"][1] == 1.5
        assert rl.algorithm.entropy_coef == 0.005
        assert rl.clip_actions == 100.0
        assert load_runner_cls(_task(t)).__name__ == "Dhav1wCpgRunner"
    e5 = load_rl_cfg(_task("E5"))
    assert e5.actor.distribution_cfg["std_range"][1] == 4.0 and e5.algorithm.entropy_coef == 0.01
