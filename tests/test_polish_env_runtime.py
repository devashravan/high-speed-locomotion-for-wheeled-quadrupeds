"""Phase4-Polish on a real (small) env: the launch cohort is drawn by the reset event and used by the command
reset; ramped and rolling dashes emit the shaped command (observed by the policy and scored by the rewards) from
t = 0 at the first action; the loaded launches carry the centred or the 7 cm forward 10 kg case; the resample
clock that ``heading_hold`` reads is left alone; launch ticks stay out of the tile exam; stepping stays finite."""
from __future__ import annotations

import types as T
import warnings

import pytest
import torch

N = 64


@pytest.fixture(scope="module")
def polish_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_polish_env_cfg import _polish_env_cfg

    cfg = _polish_env_cfg(play=False)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    tw = cfg.commands["twist"]
    tw.rel_dash_envs = 1.0                       # every flat-column env dashes ...
    tw.dash_profile_probs = (0.0, 0.5, 0.5)      # ... with a standing ramp or a rolling launch ...
    lc = cfg.events["launch_cohort"]
    lc.params = {**lc.params, "loaded_frac": 1.0}   # ... and all of them loaded
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _step(env, k):
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    for _ in range(k):
        _, rew, *_ = env.step(act)
        assert torch.isfinite(rew).all()


def test_launch_profiles_cohort_and_payload(polish_env):
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import dash_profile_value

    env = polish_env
    tw = env.command_manager.get_term("twist")
    pool0 = tw.launch_pool.clone()
    env.reset()
    gen = env.cfg.scene.terrain.terrain_generator
    flat = env.scene.terrain.terrain_types == list(gen.sub_terrains).index("flat")
    dash = tw.is_dash_env.clone()
    assert int(dash.sum()) >= 4 and torch.equal(dash, flat)          # the event's draw reached the command reset
    prof = tw.dash_profile.clone()
    assert torch.all((prof[dash] == 1) | (prof[dash] == 2)) and torch.all(prof[~dash] == 0)
    assert int((prof == 1).sum()) >= 1 and int((prof == 2).sum()) >= 1
    goal = tw._dash_cmd[:, 0].clone()
    assert torch.all((goal[dash] >= 5.5) & (goal[dash] <= 6.5))
    # the loaded launches: centred (case 0) or 7 cm forward (case 1), flagged as loaded
    case = env._xt_full_case
    assert torch.all((case[dash] == 0) | (case[dash] == 1)) and torch.all(env._xt_loaded[dash])
    shift = env._xt_payload_shift[dash]
    assert torch.allclose(shift[:, 2], torch.full_like(shift[:, 2], 0.14), atol=2e-3)
    assert torch.allclose(shift[:, 0], 0.07 * (case[dash] == 1).float(), atol=2e-3)

    cmd = lambda: env.command_manager.get_command("twist")           # noqa: E731  what the policy observes
    tgt = lambda: env.command_manager.get_command("twist_target")    # noqa: E731  what the rewards score
    assert torch.all(cmd()[dash] == 0)                               # the first action sees t = 0: standing
    # pooled statistics: every dash here is a shaped launch with the centred or the forward load
    d = tw.launch_pool - pool0
    assert float(d[1:, 1:, 0].sum()) == float(dash.sum()) and float(d[0].sum()) == 0 and float(d[:, 0].sum()) == 0
    assert "launch_stats" in env.curriculum_manager.active_terms
    r1, r2 = dash & (prof == 1), dash & (prof == 2)
    zero_rows = torch.zeros(N, dtype=torch.long, device=env.device)

    def check(t):
        alive = env.episode_length_buf == round(t / env.step_dt)     # no reset since the start
        # the launch clock counts executed control steps
        assert torch.allclose(tw.launch_time[alive], torch.full_like(tw.launch_time[alive], t), atol=1e-4)
        exp = dash_profile_value(torch.full_like(goal, t), goal, prof)
        for m in (r1 & alive, r2 & alive):
            assert int(m.sum()) >= 1
            assert torch.allclose(cmd()[m, 0], exp[m], atol=1e-4), (t, cmd()[m, 0], exp[m])
            assert torch.allclose(tgt()[m, 0], exp[m], atol=1e-4)
        return alive

    _step(env, 25)                                                   # t = 0.5 s
    a = check(0.5)
    assert torch.allclose(cmd()[r2 & a, 0], torch.full_like(goal[r2 & a], 3.0), atol=1e-4)
    assert torch.allclose(cmd()[r1 & a, 0], 0.5 * goal[r1 & a], atol=1e-4)
    _step(env, 25)                                                   # t = 1.0 s: the ramp has just ended
    a = check(1.0)
    # the step just executed was still a ramp tick: judged by its own tick it is inside the launch
    assert not bool(tw.launch_mask()[r1 & a].any()) and torch.all(tw.launch_mask(0.0, env.step_dt)[r1 & a])
    _step(env, 10)                                                   # t = 1.2 s: rolling still holds
    a = check(1.2)
    assert torch.allclose(cmd()[r1 & a, 0], goal[r1 & a], atol=1e-4)
    assert torch.allclose(cmd()[r2 & a, 0], torch.full_like(goal[r2 & a], 3.0), atol=1e-4)
    # the resample clock keeps running (heading_hold re-takes its reference when it reads ~0) ...
    assert torch.all(tw.time_since_resample[dash & a] > 1.0)
    # ... while the launch mask and the tile exam know the launch is still on
    assert torch.all(tw.launch_mask()[r2 & a]) and not bool(tw.launch_mask()[r1 & a].any())
    assert torch.all(tw.exam_rows(zero_rows)[dash & a] == -1)        # ramp + 1 s, rolling + 1 s: both masked
    assert torch.all(tw.exam_rows(zero_rows)[~dash] == 0)
    # a draw for the NEXT episode must not touch the running one
    before = tw.dash_profile.clone()
    tw.preselect_dash(torch.arange(N, device=env.device))
    assert torch.equal(tw.dash_profile, before)
    tw._pre_valid[:] = False
    _step(env, 70)                                                   # t = 2.6 s: everyone at the goal
    a = check(2.6)
    assert torch.allclose(cmd()[r2 & a, 0], goal[r2 & a], atol=1e-4)
    assert torch.all(tw.exam_rows(zero_rows)[r1 & a] == 0) and torch.all(tw.exam_rows(zero_rows)[r2 & a] == -1)
    assert torch.all(tw.metrics["launch_cnt_ramp"][r1 & a] == 1) and torch.all(tw.metrics["launch_cnt_roll"][r2 & a] == 1)
    assert torch.all(tw.metrics["roll_entry_cnt"][r2 & a] == 1) and torch.all(tw.metrics["dash_v_step_cnt"] == 0)
    d = tw.launch_pool - pool0
    # rolling entries are pooled once each; the robots stand still here, so the entry speed is ~0 (finite)
    assert float(d[2, :, 2].sum()) >= float((r2 & a).sum()) and bool(torch.isfinite(d[2, :, 3]).all())
    assert abs(float(d[2, :, 3].sum())) < 0.5 * float(d[2, :, 2].sum())
    assert torch.all(tw.metrics["launch_loaded_c_cnt"][dash & a] + tw.metrics["launch_loaded_f_cnt"][dash & a] == 1)
    # ended-by-termination telemetry, by profile and load (uses the running episode's profile and case)
    fake = torch.zeros(N, dtype=torch.bool, device=env.device)
    ids = (r2 & a).nonzero().flatten()
    fake[ids[0]] = True
    real_env, tw._env = tw._env, T.SimpleNamespace(num_envs=N, device=env.device,
                                                   termination_manager=T.SimpleNamespace(terminated=fake))
    try:
        tw._log_launch_ends(ids)
    finally:
        tw._env = real_env
    assert float(tw.metrics["launch_term_roll"][ids].sum()) == 1 and float(tw.metrics["launch_term_ramp"].sum()) == 0
    loaded = tw.metrics["launch_term_loaded_c"][ids].sum() + tw.metrics["launch_term_loaded_f"][ids].sum()
    assert float(loaded) == 1
    for k in ("launch_term_roll", "launch_term_loaded_c", "launch_term_loaded_f"):
        tw.metrics[k][:] = 0.0


def test_polish_reward_terms_are_live_and_finite(polish_env):
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import dash_profile_value

    env = polish_env
    env.reset()
    names = env.reward_manager.active_terms
    for k in ("onset_leg_accel", "launch_nose_down", "strafe_heading_error"):
        assert k in names
    _step(env, 10)
    # a periodic resample of a dash keeps its launch phase: force one and compare with the profile
    tw = env.command_manager.get_term("twist")
    ids = (tw.is_dash_env & (env.episode_length_buf == 10)).nonzero().flatten()
    assert ids.numel() >= 1
    t_before, prof_before, goal_before = tw.launch_time[ids].clone(), tw.dash_profile[ids].clone(), tw._dash_cmd[ids, 0].clone()
    clock = tw.time_since_resample[ids].clone()
    others = (~tw.is_dash_env & (env.episode_length_buf == 10)).nonzero().flatten()
    tw._resample(ids)
    # a held shaped dash keeps its resample clock (heading_hold keeps the launch's reference) ...
    assert torch.all(clock > 0.1) and torch.equal(tw.time_since_resample[ids], clock)
    if others.numel():
        tw._resample(others)                                         # ... every other env restarts it
        assert torch.all(tw.time_since_resample[others] == 0)
    assert torch.equal(tw.launch_time[ids], t_before) and torch.equal(tw.dash_profile[ids], prof_before)
    assert torch.equal(tw._dash_cmd[ids, 0], goal_before)
    exp = dash_profile_value(t_before, goal_before, prof_before)
    assert torch.allclose(tw.vel_command_b[ids, 0], exp, atol=1e-4)
    # after a reset the onset term's acceleration baseline is the joint velocity the reset wrote
    env.reset()
    onset = env.reward_manager.get_term_cfg("onset_leg_accel")
    term, acfg = onset.func, onset.params["asset_cfg"]
    assert bool(term.has_prev.all())
    assert torch.allclose(term.prev_jv, env.scene["robot"].data.joint_vel[:, acfg.joint_ids], atol=1e-6)
    # ... and the strafe term holds the heading the reset wrote (read from qpos)
    strafe = env.reward_manager.get_term_cfg("strafe_heading_error").func
    assert not bool(strafe.fresh.any())
    d = strafe.prev_yaw - env.scene["robot"].data.heading_w
    assert torch.allclose(torch.atan2(torch.sin(d), torch.cos(d)), torch.zeros_like(d), atol=1e-4)
