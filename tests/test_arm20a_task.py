"""Arm 20a (24 Nov, ChatGPT round 16): deployable stance with speed locked. The team lead on the 16b @349 videos: the launch squats
into a wide low "spider" (body 0.304 m) and the front legs tuck under the body (front thigh +0.54 rad from default; the
front wheel comes back toward the rear one). From 16b @349:
  A launch height  -0.25 w_v clip((0.40 - h) / 0.05, 0, 2)^2, unloaded flat sprints (cmd >= 5.5), first 2 s, while vx < 3
  B anti-tuck      -0.15 w_v sum_sides clip((0.28 - d_s) / 0.03, 0, 2)^2, d_s = same-side wheel-centre distance (3-D)
  C front thigh    -0.10 w_v sum_front clip((dq - 0.40) / 0.15, 0, 2)^2 (dq = thigh - default; + = leg swings back)
B and C (unloaded flat fast locomotion only) start at update 25, when the sprint anchor's front thigh / calf weights drop
to 25 % (other actions 100 %, no renormalisation). Everything else as 16b."""
import torch


def test_weighted_anchor_dev():
    from xterra_loco.mjlab.rl.estimator import weighted_anchor_dev
    mu = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
    ref = torch.zeros(1, 4)
    sd = torch.ones(1, 4)
    assert abs(float(weighted_anchor_dev(mu, ref, sd, None)) - 0.5 * (1 + 4) / 4) < 1e-6
    w = torch.tensor([1.0, 0.25, 1.0, 1.0])
    assert abs(float(weighted_anchor_dev(mu, ref, sd, w)) - 0.5 * (1 + 0.25 * 4) / 4) < 1e-6   # no renormalisation


def test_costs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    h = a.launch_height_cost(torch.tensor([0.45, 0.40, 0.38, 0.35, 0.304, 0.2]))
    assert torch.allclose(h, torch.tensor([0.0, 0.0, 0.16, 1.0, 3.6864, 4.0]), atol=1e-4)
    t = a.tuck_cost(torch.tensor([0.30, 0.28, 0.25, 0.20]))
    assert torch.allclose(t, torch.tensor([0.0, 0.0, 1.0, 4.0]), atol=1e-5)
    c = a.thigh_cost(torch.tensor([0.0, 0.40, 0.46, 0.55, 1.0]))
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.16, 1.0, 4.0]), atol=1e-4)


def test_stage_switch_relative_to_run_start():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    assert not a.stage_on(counter=1000 + 25 * 48 - 1, t0=1000)
    assert a.stage_on(counter=1000 + 25 * 48, t0=1000)


def test_sprint_stand_and_time_out():
    """The squat is a standing posture (evaluator: 0.449 m at onset with no stand, 0.352 after its default 1 s stand, launch
    min 0.304), so half the unloaded flat sprints stand first (1 s / 3 s / U(0.5, 3) s) and the height floor covers the stand
    and the first 2 s of the launch; those episodes get the stand time added to the horizon."""
    import types
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    torch.manual_seed(0)
    n = 40000
    st = a.sample_sprint_stand(torch.rand(n), torch.rand(n), torch.rand(n))
    assert 0.48 < float((st == 0).float().mean()) < 0.52
    assert 0.11 < float((st == 1.0).float().mean()) < 0.14 and 0.11 < float((st == 3.0).float().mean()) < 0.14
    pos = st[(st > 0) & (st != 1.0) & (st != 3.0)]
    assert float(pos.min()) >= 0.5 and float(pos.max()) <= 3.0
    env = types.SimpleNamespace(num_envs=3, device="cpu", step_dt=0.02, max_episode_length=1000,
                                episode_length_buf=torch.tensor([1000, 1049, 1050]),
                                _xt_a20a_stand=torch.tensor([0.0, 1.0, 1.0]))
    assert a._a20a_time_out(env).tolist() == [True, False, True]


def test_arm20a_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b")
    new = {"a20a_launch_height", "a20a_tuck", "a20a_thigh"}
    assert set(cfg.rewards) == set(base.rewards) | new
    w_v = abs(base.rewards["track_lin_vel_x"].weight)
    for k, f in (("a20a_launch_height", 0.25), ("a20a_tuck", 0.15), ("a20a_thigh", 0.10)):
        assert abs(cfg.rewards[k].weight + f * w_v) < 1e-9
    assert "a20a_stats" in cfg.curriculum
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    assert cfg.terminations["time_out"].func is a._a20a_time_out
    assert cfg.commands["twist"].build.__qualname__.startswith("Arm20aCommandCfg")
    rl = load_rl_cfg(name)
    w = rl.algorithm.anchor_action_weights
    assert len(w) == 16 and [i for i, x in enumerate(w) if x != 1.0] == [1, 2, 5, 6] and w[1] == 0.25
    assert rl.algorithm.anchor_weights_from_update == 25 and rl.algorithm.anchor_mask_key == "anchor_mask"
    assert rl.max_iterations == 100 and rl.save_interval == 5


def test_arm20a2_wiring():
    """ChatGPT round 17: arm 20a moved nothing in 100 updates (launch min 0.304 m, thigh p95 +0.411); arm 20a' restarts
    from 16b @349 with the same terms at 4x (A 1.0, B 0.6, C 0.4 w_v), same staging, 75 updates, @25 gate +30 mm."""
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a2"
    cfg = load_env_cfg(name)
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    for k, f in (("a20a_launch_height", 1.0), ("a20a_tuck", 0.6), ("a20a_thigh", 0.4)):
        assert abs(cfg.rewards[k].weight + f * w_v) < 1e-9
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 75 and rl.algorithm.anchor_weights_from_update == 25


def test_arm20b_unbraked_stance():
    """Round 19: every run of the lineage had actor_freeze_updates 15 and learning rate 3e-6, so the stance runs could not
    move the gait (actor weights identical to the parent after 10 updates). Arm 20b: 4x terms from update 0, freeze 5, a
    larger learning rate, front thigh / calf anchor at 25 % from update 0, speed gate every ~10 updates."""
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20b"
    cfg = load_env_cfg(name)
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    for k, f in (("a20a_launch_height", 1.0), ("a20a_tuck", 0.6), ("a20a_thigh", 0.4)):
        assert abs(cfg.rewards[k].weight + f * w_v) < 1e-9
    assert a.Arm20bCommand.stage_update == 0
    rl = load_rl_cfg(name)
    assert rl.algorithm.actor_freeze_updates == a.A20B_FREEZE and rl.algorithm.learning_rate == a.A20B_LR
    assert a.A20B_LR > 3e-6 and a.A20B_FREEZE < 15
    assert rl.algorithm.anchor_weights_from_update == 0 and rl.algorithm.anchor_action_weights == a.ANCHOR_WEIGHTS
    assert rl.max_iterations == a.A20B_ITERS and rl.save_interval == 5


def test_arm20a3_anchor_off_diagnostic():
    """ChatGPT round 18: 25-update diagnostic. Same terms at 4x, all from update 0 (no staging), the masked sprint anchor
    OFF (all action weights 0 from update 0), same speed lock. Answers: does the anchor block the stance change?"""
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a3"
    cfg = load_env_cfg(name)
    w_v = abs(cfg.rewards["track_lin_vel_x"].weight)
    for k, f in (("a20a_launch_height", 1.0), ("a20a_tuck", 0.6), ("a20a_thigh", 0.4)):
        assert abs(cfg.rewards[k].weight + f * w_v) < 1e-9
    assert a.Arm20a3Command.stage_update == 0
    rl = load_rl_cfg(name)
    assert rl.max_iterations == 25 and rl.algorithm.anchor_weights_from_update == 0
    assert all(w == 0.0 for w in rl.algorithm.anchor_action_weights)
    assert a.stage_on(counter=5, t0=5, stage_update=0)
