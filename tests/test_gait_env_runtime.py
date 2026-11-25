"""Phase4-Gait on a real (small) env: the wheel force history and the axle sensor give one sample per physics
substep, the tracker is advanced once per control step inside the reward computation and reset with the
episodes; each gait term is its tracker value times its gate; a standing robot under a sprint command earns
nothing, is charged as overdue only after the grace, and latches the launch term; stepping stays finite."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 32


@pytest.fixture(scope="module")
def gait_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _gait_env_cfg

    cfg = _gait_env_cfg(play=False, base="fast", kind="both")
    cfg.seed = 3
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def test_tracker_reads_the_real_wheels_and_standing_earns_nothing(gait_env):
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr

    env = gait_env
    spec = gr.GAIT_SPEC
    env.reset()
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for _ in range(40):                                               # 0.8 s standing in the default pose
        _, rew, *_ = env.step(act)
        assert torch.isfinite(rew).all()
    names = env.reward_manager.active_terms
    for k in gr.SCORES + gr.PENALTIES:
        assert f"gait_{k}" in names
    assert "standing_launch_pitch" in names and "gait_stats" in env.curriculum_manager.active_terms
    tr = env._xt_gait_tracker
    assert tr.last_step == int(env.common_step_counter)               # advanced once, in this control step
    # ---- the sensors: one sample per physics substep, forces and axle positions side by side
    contact, load, x, dt = gr.read_wheels(env, spec)
    assert contact.shape == load.shape == x.shape == (N, 4, env.cfg.decimation)
    assert abs(dt * env.cfg.decimation - env.step_dt) < 1e-9
    alive = env.episode_length_buf >= 40
    assert int(alive.sum()) >= N // 2
    # standing: the ground pushes every wheel UP on nearly every substep (robots on the rough columns may rock)
    assert float(contact[alive].float().mean()) > 0.9
    total = load[alive].mean(dim=2).sum(dim=1)                        # the four wheels carry the robot (+ payload)
    w = gr.robot_mass(env) * 9.81                                     # ... and the load cap reads the LIVE mass
    assert w.shape == (N,) and float(w.min()) > 0.8 * spec.weight_n
    assert float((total / w[alive]).median()) == pytest.approx(1.0, abs=0.25)
    # the axle sensor's newest sample is where the entity data puts the axle relative to the hip
    asset = env.scene["robot"]
    d = asset.data
    s_loc, _ = asset.find_sites(gr.AXLE_SITES, preserve_order=True)
    b_loc, _ = asset.find_bodies(gr.HIP_BODIES, preserve_order=True)
    fwd = torch.stack((torch.cos(d.heading_w), torch.sin(d.heading_w)), dim=-1).unsqueeze(1)
    ref = ((d.site_pos_w[:, s_loc, :2] - d.body_link_pos_w[:, b_loc, :2]) * fwd).sum(dim=-1)
    assert float((x[alive][:, :, -1] - ref[alive]).abs().max()) < 0.01
    assert float(x[alive].abs().median()) < 0.15
    # ---- the gates. Some robots are COMMANDED to sprint on the flat column but stand: the tracking gate is shut
    # and the launch window pays nothing below 1 m/s
    mask = gr.sprint_mask(env)
    assert bool(mask.any()) and torch.all(gr.track_gate(env) == 0)
    assert torch.equal(tr.mask, mask) and torch.all(tr.gate[alive] == 0)
    assert torch.all(tr.cmd_t[mask & alive] > 0.7)                    # one command since the reset
    # each term is its tracker value times its gate; a quiet standing robot flies and overloads nothing and is
    # not yet charged as overdue (1.25 s grace)
    quiet = alive & (tr.since_pub.amin(dim=1) > 0.5)                  # no stride published lately (spawn bounces are over)
    assert int(quiet.sum()) >= N // 2
    for k in gr.SCORES + gr.PENALTIES:
        t = env.reward_manager.get_term_cfg(f"gait_{k}")
        assert set(t.params) == {"key"}
        val = t.func(env, **t.params)
        gate = tr.gate if k in gr.SCORES else tr.mask.float() * (0.0 if k == "overdue" else 1.0)
        assert torch.allclose(val, gate * tr.out[k]), k
        if k != "bounce":                                             # a rocking robot may re-contact; nothing else
            assert torch.all(val[quiet] == 0), k
    # ---- the launch term: the dash command at the standing reset latched it (pre-physics snapshot event), and it
    # charges exactly the nose-down pitch beyond 6 deg (a standing robot with a forward payload dips a little)
    lt = env.reward_manager.get_term_cfg("standing_launch_pitch")
    assert env._xt_launch_snap[1] == int(env.common_step_counter)     # the event ran at the end of this step
    sel = mask & alive
    assert bool(sel.any()) and torch.all(lt.func.timer[sel] < 1.0)
    g_x = d.projected_gravity_b[:, 0].clamp(-1.0, 1.0)
    exp = ((torch.rad2deg(torch.asin(g_x)) - 6.0) / 10.0).clamp(0.0, 1.0) ** 2
    val = lt.func(env, **lt.params)
    assert torch.allclose(val[sel], exp[sel], atol=1e-6) and float(val[sel].median()) == 0
    assert torch.all(val[torch.isinf(lt.func.timer)] == 0)
    # ---- telemetry is read-only: it reports and clears the sums, the tracker is not advanced
    step_before = tr.last_step
    stats = gr.gait_stats(env, None)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in stats.values())
    assert 0.0 < float(stats["sprint_share"]) < 1.0 and tr.last_step == step_before
    assert float(gr.gait_stats(env, None)["sprint_share"]) == 0.0
    # ---- 1.25 s after the command a wheel that has not touched down is charged: standing under a sprint command
    # (robots that neither touched down nor published a stride in the last 0.5 s: every wheel is fully overdue and
    # every stride credit, which lasts 0.36 s, has run out)
    for _ in range(30):
        env.step(act)
    still = (gr.sprint_mask(env) & (env.episode_length_buf >= 70) & (tr.since_td.amin(dim=1) > 0.5)
             & (tr.since_pub.amin(dim=1) > 0.5))
    assert bool(still.any())
    t = env.reward_manager.get_term_cfg("gait_overdue")
    assert torch.all(t.func(env, **t.params)[still] > 0.9)
    for k in gr.SCORES:
        t = env.reward_manager.get_term_cfg(f"gait_{k}")
        assert torch.all(t.func(env, **t.params)[still] == 0), k


def test_tracker_is_reset_with_the_episodes(gait_env):
    env = gait_env
    tr = env._xt_gait_tracker
    tr.since_td[:] = 0.123
    tr.q["stance"][:] = 0.5
    tr.in_stride[:] = True
    env.reset()
    assert torch.all(tr.since_td == 10.0) and torch.all(tr.q["stance"] == 0) and not bool(tr.in_stride.any())
    assert not bool(tr.seg_valid.any())                               # the next command is a new command
