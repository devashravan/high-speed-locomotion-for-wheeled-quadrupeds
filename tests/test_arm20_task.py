"""Arm 20 (24 Nov, design review + 17, design review joint-limit check): event-triggered front-leg support shaping for the
forward-high pothole falls. Arm 19's terrain, cohorts and curriculum, from 16b @349, plus one term on the loaded pothole
cohort in the rough: when both front wheels are unsupported, the nose drops faster than 30 deg/s, a front wheel had contact
within 120 ms AND the terrain under the most recently supported front wheel lies below its last supported terrain height by
at least min(3 cm, half the level's hole depth) (and below the rear wheels' terrain by half that), that leg is latched
(until a front wheel touches, the nose-down rate falls below 15 deg/s, or 200 ms pass) and its calf command is pushed toward
q_reach = min(q_actual + 0.20, -0.90): r = -0.5 w_v clip((q_reach - q_cmd) / 0.25, 0, 4). The terrain condition exists
because without it the latch fired on 12 % of all rough steps (ordinary flying-trot flight, 21 % flight fraction). The cap is
-0.90 rad, not design review provisional -0.80: the calf joint range is [-2.80, -0.86] rad."""
import torch


def test_support_cost_table():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20_env_cfg as a
    q = torch.full((6,), -1.30)
    cmd = torch.tensor([-2.10, -1.80, -1.30, -1.20, -1.10, -0.90])
    c = a.support_cost(a.q_reach(q), cmd)
    assert torch.allclose(c, torch.tensor([4.0, 2.8, 0.8, 0.4, 0.0, 0.0]), atol=1e-5)
    assert abs(float(a.q_reach(torch.tensor([-0.95]))[0]) + 0.90) < 1e-6       # inside the joint limit -0.86


def test_depth_threshold_and_depression():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20_env_cfg as a
    thr = a.depth_threshold(torch.tensor([0.03, 0.05, 0.07, 0.10]))
    assert torch.allclose(thr, torch.tensor([0.015, 0.025, 0.03, 0.03]))
    z_ref = torch.tensor([[0.10, 0.10], [0.10, 0.10], [0.10, 0.10]])
    z_now = torch.tensor([[0.07, 0.10], [0.09, 0.10], [0.07, 0.10]])
    rear = torch.tensor([0.10, 0.10, 0.075])                                   # env 2: rear wheels are themselves low
    dep = a.depressed(z_ref, z_now, rear, torch.tensor([0.03, 0.03, 0.03]))
    assert dep.tolist() == [[True, False], [False, False], [False, False]]


def test_latch_state_machine():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20_env_cfg as a
    leg = torch.tensor([-1, -1, -1, -1])
    t_on = torch.zeros(4)
    contact = torch.tensor([[False, False], [False, False], [False, True], [False, False]])
    since = torch.tensor([[0.05, 0.30], [0.30, 0.30], [0.05, 0.0], [0.05, 0.30]])  # env 1: no recent support
    rate = torch.full((4,), 0.6)
    active = torch.ones(4, dtype=torch.bool)
    dep = torch.tensor([[True, False], [True, True], [True, False], [False, True]])  # env 3: FL (the pick) not over a hole
    leg, t_on = a.support_latch(leg, t_on, torch.tensor(1.0), contact, since, rate, active, dep)
    assert leg.tolist() == [0, -1, -1, -1] and float(t_on[0]) == 1.0
    no = torch.zeros(4, 2, dtype=torch.bool)
    leg, t_on = a.support_latch(leg, t_on, torch.tensor(1.1), no, since + 0.1, rate, active, dep)
    assert leg.tolist()[0] == 0
    leg, _ = a.support_latch(leg, t_on, torch.tensor(1.15), torch.tensor([[False, True]] * 4), since, rate, active, dep)
    assert leg.tolist()[0] == -1
    one = torch.zeros(1, 2, dtype=torch.bool)
    leg2, _ = a.support_latch(torch.tensor([1]), torch.tensor([1.0]), torch.tensor(1.21), one, torch.tensor([[0.3, 0.3]]),
                              torch.tensor([0.6]), torch.tensor([True]), one)
    assert leg2.tolist() == [-1]                                               # 200 ms timeout
    leg3, _ = a.support_latch(torch.tensor([1]), torch.tensor([1.0]), torch.tensor(1.05), one, torch.tensor([[0.3, 0.3]]),
                              torch.tensor([0.2]), torch.tensor([True]), one)
    assert leg3.tolist() == [-1]                                               # nose-down rate below 15 deg/s


def test_arm20_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm19_env_cfg as a19
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm19")
    assert set(cfg.rewards) == set(base.rewards) | {"a20_support"}
    assert abs(cfg.rewards["a20_support"].weight + 0.5 * abs(base.rewards["track_lin_vel_x"].weight)) < 1e-9
    assert {"a19_levels", "a20_stats"} <= set(cfg.curriculum)
    assert isinstance(cfg.scene.terrain.terrain_generator.sub_terrains[a19.LOADED], a19._PotholeCourseCfg)
    assert "foot_terrain_patch" in {s.name for s in cfg.scene.sensors}
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 100 and rl.save_interval == 5
