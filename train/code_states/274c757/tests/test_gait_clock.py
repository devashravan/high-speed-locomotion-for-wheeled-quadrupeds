import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE, GaitClockCommandCfg

ALL = torch.arange


def _fixed(env, row=("bound", 2.5, 0.65, 0.05)):
    term = GaitClockCommandCfg(mode="fixed", fixed=row).build(env)
    term._resample_command(ALL(env.num_envs))
    return term


def test_phase_advances_and_wraps(stub_env):
    env = stub_env(2, twist_vx=5.0)
    term = _fixed(env)
    term.phase[:] = 0.99
    term._update_command()
    assert torch.allclose(term.phase, torch.full((2,), 0.04), atol=1e-6)  # 0.99 + 2.5*0.02 wraps


def test_command_layout_and_offsets(stub_env):
    env = stub_env(1, twist_vx=5.0)
    term = _fixed(env, ("gallop", 2.5, 0.70, 0.05))
    term.phase[:] = 0.0
    term._update_command()
    c = term.command[0]
    phi = (0.05 + torch.tensor([0.6, 0.5, 0.0, 0.1])) % 1.0
    assert torch.allclose(c[0:8:2], torch.sin(2 * math.pi * phi), atol=1e-5)
    assert torch.allclose(c[1:8:2], torch.cos(2 * math.pi * phi), atol=1e-5)
    assert abs(float(c[8]) - 0.70) < 1e-6 and abs(float(c[9]) - 0.625) < 1e-6


def test_off_below_v_on(stub_env):
    env = stub_env(1, twist_vx=3.44)
    term = _fixed(env)
    term._update_command()
    assert torch.count_nonzero(term.command) == 0 and not bool(term.on[0])


def test_cells_respected(stub_env):
    n = 4096
    env = stub_env(n, twist_vx=5.5)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(ALL(n))
    names = term.gait_names
    assert "gallop" not in [names[i] for i in term.row_idx.unique().tolist()]  # |vx| 5.5: no gallop
    assert float(term.h_s.min()) >= 0.04 and float(term.h_s.max()) <= 0.06

    def check_cells():
        for i, g in enumerate(names):
            m = term.row_idx == i
            ok = torch.zeros(int(m.sum()), dtype=torch.bool)
            for f_lo, f_hi, s_lo, s_hi in GAIT_TABLE[g].cells:
                f, s = term.freq[m], term.swing[m]
                ok |= (f >= f_lo - 1e-6) & (f <= f_hi + 1e-6) & (s >= s_lo - 1e-6) & (s <= s_hi + 1e-6)
            assert bool(ok.all()), g
            assert torch.allclose(term.offsets[m], torch.tensor(GAIT_TABLE[g].offsets).expand(int(m.sum()), 4))

    check_cells()
    env.command_manager.get_command("twist")[:, 0] = 4.5
    term._resample_command(ALL(n))
    check_cells()
    freq = {g: float((term.row_idx == i).float().mean()) for i, g in enumerate(names)}
    for g, w in (("trot", 0.45), ("bound", 0.35), ("gallop", 0.20)):
        assert abs(freq[g] - w) < 0.03, (g, freq[g])
    # renormalised weights above 5.0 m/s
    env.command_manager.get_command("twist")[:, 0] = 5.5
    term._resample_command(ALL(n))
    assert abs(float((term.row_idx == names.index("trot")).float().mean()) - 0.5625) < 0.03


def test_redraw_on_upward_crossing(stub_env):
    env = stub_env(256, twist_vx=3.0)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(ALL(256))
    before_swing = term.swing.clone()
    term._update_command()
    assert torch.all(term.time_on == 0) and torch.count_nonzero(term.command) == 0
    env.command_manager.get_command("twist")[:, 0] = 4.0
    term._update_command()
    assert torch.all(term.time_on == 0) and bool(term.on.all())
    assert not torch.equal(term.swing, before_swing)  # fresh draw
    row, swing = term.row_idx.clone(), term.swing.clone()
    env.command_manager.get_command("twist")[:, 0] = 4.5
    term._update_command()
    assert torch.equal(term.row_idx, row) and torch.equal(term.swing, swing)
    assert torch.allclose(term.time_on, torch.full((256,), 0.02))


def test_sample_mode_redraws_gallop_above_v_max(stub_env):
    """A gallop env whose command rises 4.5 -> 5.5 without crossing v_on is redrawn in place
    (trot / bound only above gallop's v_max 5.0); other rows keep their draw."""
    n = 512
    env = stub_env(n, twist_vx=4.5)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(ALL(n))
    term._update_command()
    g = term.gait_names.index("gallop")
    gallop = term.row_idx == g
    assert int(gallop.sum()) > 30 and bool(term.on.all())
    keep_row, keep_swing = term.row_idx[~gallop].clone(), term.swing[~gallop].clone()
    env.command_manager.get_command("twist")[:, 0] = 5.5
    term._update_command()
    assert not bool((term.row_idx == g).any())
    assert torch.equal(term.row_idx[~gallop], keep_row) and torch.equal(term.swing[~gallop], keep_swing)
    off = term._offset_table[term.row_idx]
    assert torch.equal(term.offsets, off)
    assert torch.all(term.time_on[gallop] == 0.0) and torch.all(term.time_on[~gallop] > 0.0)
    # fixed mode pins the row: no redraw (the probe / student choose the cell)
    env2 = stub_env(4, twist_vx=4.5)
    t2 = _fixed(env2, ("gallop", 2.5, 0.70, 0.05))
    env2.command_manager.get_command("twist")[:, 0] = 5.5
    t2._update_command()
    assert bool((t2.row_idx == t2.gait_names.index("gallop")).all())


def test_fixed_mode_pins_onset_phase(stub_env):
    env = stub_env(4, twist_vx=3.0)
    term = _fixed(env)
    assert torch.all(term.phase == 0.0)
    for _ in range(5):
        term._update_command()
    assert torch.all(term.phase > 0.0)
    env.command_manager.get_command("twist")[:, 0] = 4.0
    term._update_command()
    assert torch.all(term.phase == 0.0)


def test_sample_mode_onset_phase_random(stub_env):
    env = stub_env(64, twist_vx=3.0)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(ALL(64))
    env.command_manager.get_command("twist")[:, 0] = 4.0
    term._update_command()
    assert float(term.phase.std()) > 0.1


def test_leg_phase_stance_and_swing_progress(stub_env):
    env = stub_env(1, twist_vx=5.0)
    term = _fixed(env)  # bound, s 0.65: swing iff phi_i >= 0.35
    term.phase[:] = 0.0
    assert term.planned_stance().tolist() == [[True, True, False, False]]  # FL,FR phi 0; RL,RR phi .5
    psi = term.swing_progress()
    assert torch.allclose(psi, torch.tensor([[0.0, 0.0, (0.5 - 0.35) / 0.65, (0.5 - 0.35) / 0.65]]), atol=1e-6)
    assert term.leg_phase().shape == (1, 4)


def test_phase_lock_metric(stub_env):
    # bound s 0.65 (stance iff frac < 0.35), phase 0.2: FL,FR frac 0.2 -> stance; RL,RR frac 0.7 -> swing
    F = torch.zeros(1, 4, 3)
    F[0, :2, 2] = 50.0
    env = stub_env(1, twist_vx=5.0, contact_force=F)
    term = _fixed(env)
    term.phase[:] = 0.2
    assert term.lock_now().tolist() == [1.0]
    term._update_metrics()
    term._update_metrics()
    assert float(term.metrics["phase_lock_sum"][0]) == 2.0 and float(term.metrics["phase_lock_cnt"][0]) == 2.0
    env.scene["wheels_ground_contact"].data.force[0, 2, 2] = 50.0
    assert term.lock_now().tolist() == [0.75]


def test_phase_lock_not_counted_while_clock_off(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, :, 2] = 50.0
    env = stub_env(1, twist_vx=1.0, contact_force=F)
    term = _fixed(env)
    term._update_metrics()
    assert float(term.metrics["phase_lock_cnt"][0]) == 0.0 and float(term.metrics["phase_lock_sum"][0]) == 0.0


def _sprint_stub(stub_env, terrain_types, is_sprint, vx_body, cmd_vx=5.2, curriculum=True, since=None):
    n = len(terrain_types)
    env = stub_env(n, twist_vx=cmd_vx, contact_force=torch.zeros(n, 4, 3))
    v_b = torch.zeros(n, 3)
    v_b[:, 0] = torch.tensor(vx_body)
    since = torch.full((n,), 10.0) if since is None else torch.tensor(since, dtype=torch.float32)
    twist = SimpleNamespace(is_sprint_env=torch.tensor(is_sprint), time_since_resample=since,
                            robot=SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=v_b)))
    env.command_manager._terms["twist"] = twist
    env.scene.terrain = SimpleNamespace(terrain_types=torch.tensor(terrain_types))
    gen = SimpleNamespace(curriculum=curriculum, sub_terrains={"flat": None, "random_rough": None})
    env.cfg = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen)))
    return env


def test_sprint_flat_tracking_metrics(stub_env):
    # env 0 flat sprint, 1 rough sprint, 2 flat non-sprint, 3 flat sprint
    env = _sprint_stub(stub_env, [0, 1, 0, 0], [True, True, False, True], [5.0, 4.0, 3.0, 4.8])
    term = _fixed(env)
    term._update_metrics()
    term._update_metrics()
    m = term.metrics
    assert m["sprint_flat_cnt"].tolist() == [2.0, 0.0, 0.0, 2.0]
    assert torch.allclose(m["sprint_flat_cmd_sum"], torch.tensor([10.4, 0.0, 0.0, 10.4]))
    assert torch.allclose(m["sprint_flat_v_sum"], torch.tensor([10.0, 0.0, 0.0, 9.6]))
    # random tiles (no curriculum): columns carry no terrain meaning, nothing is counted
    env = _sprint_stub(stub_env, [0, 0], [True, True], [5.0, 5.0], curriculum=False)
    term = _fixed(env)
    term._update_metrics()
    assert term.metrics["sprint_flat_cnt"].tolist() == [0.0, 0.0]
    # no XTerraVelocityCommand twist (no sprint lane): zeros, no error
    env = stub_env(2, twist_vx=5.0, contact_force=torch.zeros(2, 4, 3))
    term = _fixed(env)
    term._update_metrics()
    assert term.metrics["sprint_flat_cnt"].tolist() == [0.0, 0.0]


def test_sprint_flat_skips_settle_window(stub_env):
    # Acceleration after each command change must not count as a tracking deficit:
    # flat sprint steps within sprint_settle_s (1.5 s) of the twist resample are excluded.
    env = _sprint_stub(stub_env, [0, 0, 0], [True, True, True], [3.0, 5.0, 5.0], since=[0.4, 1.49, 1.5])
    term = _fixed(env)
    term._update_metrics()
    assert term.metrics["sprint_flat_cnt"].tolist() == [0.0, 0.0, 1.0]
    assert term.cfg.sprint_settle_s == 1.5


def test_clamp_count_accumulates(stub_env):
    env = stub_env(2, twist_vx=5.0)
    term = _fixed(env)
    term.add_clamp_count(torch.tensor([1.0, 0.0]), torch.tensor([4.0, 2.0]))
    term.add_clamp_count(torch.tensor([3.0, 0.0]), torch.tensor([4.0, 2.0]))
    s, c = term.metrics["tg_clamp_frac_sum"], term.metrics["tg_clamp_frac_cnt"]
    assert (s / c).tolist() == [0.5, 0.0]


def test_clock_writable_after_inference_step(stub_env):
    F = torch.zeros(2, 4, 3)
    F[:, :2, 2] = 100.0
    env = stub_env(2, twist_vx=3.0, contact_force=F)
    term = GaitClockCommandCfg(mode="sample").build(env)
    term._resample_command(ALL(2))
    with torch.inference_mode():
        term._update_command()
        env.command_manager.get_command("twist")[:, 0] = 4.0  # crossing redraw inside inference mode
        term._update_command()
        term._update_metrics()
        term.add_clamp_count(torch.ones(2), torch.ones(2) * 2)
    term.set_fixed("gallop", 2.5, 0.72, 0.05)
    term._resample_command(ALL(2))
    term.time_on[0] = 0.0
    assert all(not m.is_inference() for m in term.metrics.values())
    for t in (term.phase, term.freq, term.swing, term.h_s, term.row_idx, term.offsets, term.time_on, term.command):
        assert not t.is_inference()
    term.metrics["frac_bound"][0] = 0.0
    term.metrics["tg_clamp_frac_sum"][0] = 0.0


def test_gait_table_v21():
    assert GAIT_TABLE["trot"].offsets == (0.0, 0.5, 0.5, 0.0) and GAIT_TABLE["trot"].cells == ((2.5, 2.5, 0.65, 0.70),)
    assert GAIT_TABLE["bound"].offsets == (0.0, 0.0, 0.5, 0.5) and GAIT_TABLE["bound"].cells == ((2.5, 2.5, 0.65, 0.65),)
    assert GAIT_TABLE["gallop"].offsets == (0.6, 0.5, 0.0, 0.1) and GAIT_TABLE["gallop"].v_max == 5.0
    assert [GAIT_TABLE[g].weight for g in ("trot", "bound", "gallop")] == [0.45, 0.35, 0.20]
    assert all(r.h_s == (0.04, 0.06) for r in GAIT_TABLE.values())
