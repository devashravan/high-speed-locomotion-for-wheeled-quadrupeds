"""Phase4-Stab wiring (design review, 23 Nov): terrain order / rows / heights, hazard-aimed resets, PS payload."""
import math
import types

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_stab_env_cfg as S


def test_stab_cfg_wiring():
    cfg = S._stab_env_cfg(play=False)
    gen = cfg.scene.terrain.terrain_generator
    assert tuple(gen.sub_terrains) == S.STAB_ORDER
    assert list(gen.sub_terrains).index("flat") == 1          # bordered by obstacles (-y) and rough (+y)
    assert gen.sub_terrains["random_rough"].noise_range == S.STAB_ROUGH_NOISE
    assert gen.sub_terrains["obstacles"].obstacle_height_range == S.STAB_OBSTACLE_HEIGHT
    assert cfg.scene.terrain.max_init_terrain_level == gen.num_rows - 1
    assert cfg.events["reset_base"].func is S._reset_hazard_aim
    assert cfg.events["payload_full_cases"].params["frac"] == S.PS_PAYLOAD_FRAC
    assert cfg.commands["twist"].terrain_target_caps == {"obstacles": 3.0, "random_rough": 5.0}
    assert cfg.commands["twist"].dash_range == (5.5, 6.5)
    play = S._stab_env_cfg(play=True)
    assert tuple(play.scene.terrain.terrain_generator.sub_terrains) == S.STAB_ORDER


def test_hazard_aim_yaws(monkeypatch):
    calls = []
    n = 400
    cfg = S._stab_env_cfg(play=False)
    monkeypatch.setattr(S, "reset_root_state_uniform", lambda env, ids, pose, vel: calls.append((ids.clone(), pose)))
    monkeypatch.setattr(S, "HAZARD_AIM_FRAC", 1.0)
    env = types.SimpleNamespace(
        device="cpu", cfg=cfg,
        scene=types.SimpleNamespace(
            terrain=types.SimpleNamespace(terrain_types=torch.tensor([1, 2] * (n // 2))),
            env_origins=torch.stack([torch.linspace(-100, 100, n), torch.zeros(n), torch.zeros(n)], 1)))
    S._reset_hazard_aim(env, torch.arange(n), {"x": (-1, 1), "y": (-1, 1), "yaw": (-3.14, 3.14)}, {})
    yaw0 = math.asin(12.0 / S.HAZARD_AIM_RUN_M)
    seen = set()
    for ids, pose in calls:
        if pose["yaw"] == (-3.14, 3.14):
            assert (env.scene.terrain.terrain_types[ids] != 1).all()     # only non-flat envs keep the default
            continue
        assert (env.scene.terrain.terrain_types[ids] == 1).all() and pose["y"] == (0.0, 0.0)
        yaw = pose["yaw"][0]
        east = (env.scene.env_origins[ids, 0] < 0).all()
        heading_x = math.cos(yaw)
        assert (heading_x > 0) == bool(east)                              # stays on the grid
        assert abs(abs(math.sin(yaw)) - math.sin(yaw0)) < 1e-6
        seen.add((bool(east), math.sin(yaw) > 0))
    assert len(seen) == 4                                                 # +-x and toward both neighbours


def test_stab2_cfg_wiring():
    cfg = S._stab2_env_cfg(play=False)
    gen = cfg.scene.terrain.terrain_generator
    assert tuple(gen.sub_terrains) == S.STAB_ORDER
    assert abs(sum(s.proportion for s in gen.sub_terrains.values()) - 1.0) < 1e-9
    assert gen.sub_terrains["random_rough"].noise_range == (0.005, 0.10)   # default kept (design review)
    assert cfg.scene.terrain.max_init_terrain_level == gen.num_rows - 1
    assert cfg.events["reset_base"].func is S._reset_stab2
    order = list(cfg.events)
    assert order.index("base_inertia") < order.index("payload_full_cases") < order.index("payload_ps_uniform")
    p = cfg.events["push_force"].params
    assert p["force_magnitude"] == (250.0, 250.0) and p["duration_s"] == (0.1, 0.1) and p["lateral_frac"] == 1.0
    assert cfg.rewards["straight_course_error"].weight == -0.35
    assert cfg.rewards["limb_contact"].weight == -4.0
    assert cfg.commands["twist"].terrain_target_caps == {"obstacles": 2.5, "random_rough": 4.5}


def test_stab2_reset_hard_rows_and_aim(monkeypatch):
    cfg = S._stab2_env_cfg(play=False)
    calls = []
    monkeypatch.setattr(S, "reset_root_state_uniform", lambda env, ids, pose, vel: calls.append((ids.clone(), pose)))
    monkeypatch.setattr(S, "STAB2_HARD_FRAC", 1.0)
    monkeypatch.setattr(S, "STAB2_AIM_FRAC", 1.0)
    n = 600
    types = torch.tensor([0, 1, 2] * (n // 3))
    origins = torch.zeros(20, 5, 3)
    origins[:, :, 0] = torch.arange(20).float()[:, None] * 24 - 228
    origins[:, :, 1] = torch.arange(5).float()[None, :] * 24 - 48
    levels = torch.zeros(n, dtype=torch.long)
    env = types_ns = __import__("types").SimpleNamespace(
        device="cpu", cfg=cfg,
        scene=__import__("types").SimpleNamespace(
            terrain=__import__("types").SimpleNamespace(terrain_types=types, terrain_levels=levels,
                                                         terrain_origins=origins,
                                                         env_origins=origins[levels, types].clone()),
            env_origins=None))
    env.scene.env_origins = env.scene.terrain.env_origins
    S._reset_stab2(env, torch.arange(n), {"x": (-1, 1), "y": (-1, 1), "yaw": (-3.14, 3.14)}, {})
    obst = types == 0
    assert (levels[obst] >= 14).all() and (levels[obst] <= 19).all() and (levels[~obst] == 0).all()
    assert torch.allclose(env.scene.env_origins[obst], origins[levels[obst], 0])
    aimed = torch.cat([ids for ids, pose in calls if pose["y"] == (0.0, 0.0)])
    assert set(aimed.tolist()) == set(torch.nonzero(types == 1).flatten().tolist())
    assert len({pose["yaw"] for _, pose in calls if pose["y"] == (0.0, 0.0)}) >= 6


def test_stab3_cfg_wiring():
    cfg = S._stab3_env_cfg(play=False)
    tw = cfg.commands["twist"]
    assert tw.terrain_target_caps == {"obstacles": 2.5, "random_rough": 4.5}      # ordinary envs: Stab2's
    assert tw.dash_full_target is True                                             # dashes: full target
    assert tuple(tw.dash_terrains) == S.STAB3_DASH_TERRAINS and tw.dash_range == (5.5, 6.5)
    assert tw.dash_frac_by_terrain == S.STAB3_DASH_FRAC
    assert cfg.events["reset_base"].func is S._reset_stab3
    assert cfg.rewards["straight_course_error"].weight == -0.35
    rl = dict(S.phase4_stab_tasks_map())["Stab3"]() if hasattr(S, "phase4_stab_tasks_map") else         [f for n, _e, f in S.phase4_stab_tasks() if n == "Stab3"][0]()
    assert rl.algorithm.estimator_learning_rate == 1e-4 and rl.algorithm.actor_freeze_updates == 50


def test_stab3_reset_force_dash_and_hard_entry(monkeypatch):
    import types as T
    cfg = S._stab3_env_cfg(play=False)
    calls = []
    monkeypatch.setattr(S, "reset_root_state_uniform", lambda env, ids, pose, vel: calls.append((ids.clone(), pose)))
    monkeypatch.setattr(S, "STAB3_AIM_FRAC", 1.0)
    monkeypatch.setattr(S, "STAB3_HARD_ENTRY_FRAC", 1.0)
    n = 600
    tt = torch.tensor([0, 1, 2] * (n // 3))
    origins = torch.zeros(20, 5, 3)
    origins[:, :, 0] = torch.arange(20).float()[:, None] * 24 - 228
    origins[:, :, 1] = torch.arange(5).float()[None, :] * 24 - 48
    levels = torch.zeros(n, dtype=torch.long)
    terr = T.SimpleNamespace(terrain_types=tt, terrain_levels=levels, terrain_origins=origins,
                             env_origins=origins[levels, tt].clone())
    env = T.SimpleNamespace(device="cpu", cfg=cfg, num_envs=n, scene=T.SimpleNamespace(terrain=terr, env_origins=terr.env_origins))
    S._reset_stab3(env, torch.arange(n), {"x": (-1, 1), "y": (-1, 1), "yaw": (-3.14, 3.14)}, {})
    flat = tt == 1
    assert torch.equal(env._xt_force_dash, flat)                       # every aimed (= flat here) env dashes
    aimed_calls = [(ids, pose) for ids, pose in calls if pose["y"] == (0.0, 0.0)]
    for ids, pose in aimed_calls:
        yaw = pose["yaw"][0]
        toward_obst = math.sin(yaw) < 0
        if toward_obst:                                                  # all obstacle approaches are hard entries here
            assert ((levels[ids] >= 14) & (levels[ids] <= 19)).all() and math.cos(yaw) > 0
            dx = pose["x"][0]
            run = math.sqrt(dx * dx + 12.0 * 12.0)                       # launch dx back, 12 m to the column edge
            assert dx < 0 and min(abs(run - r) for r in S.STAB2_AIM_RUNS_M) < 1e-6
    assert any(math.sin(p["yaw"][0]) < 0 for _, p in aimed_calls) and any(math.sin(p["yaw"][0]) > 0 for _, p in aimed_calls)


def test_yaw_rate_bias_ema():
    import types as T
    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr
    n = 3
    cmd = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    data = T.SimpleNamespace(root_link_ang_vel_b=torch.zeros(n, 3))
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02,
                            cfg=T.SimpleNamespace(scene=T.SimpleNamespace(terrain=None)),
                            scene={"robot": T.SimpleNamespace(data=data)},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd))
    term = sr.yaw_rate_bias(None, env)
    out = None
    for k in range(200):                                   # 4 s
        osc = 0.47 * math.sin(2 * math.pi * 3.0 * k * 0.02)
        data.root_link_ang_vel_b[:, 2] = torch.tensor([0.19, osc, 0.19])
        out = term(env, "twist")
    assert abs(out[0].item() - 0.19) < 0.01                # persistent bias survives the EMA
    assert out[1].item() < 0.06                            # 3 Hz ripple through a 0.5 s EMA: ~0.47/9.5
    assert out[2].item() == 0.0                            # slow command: gate closed
    term.reset(torch.tensor([0]))
    assert term.ema[0].item() == 0.0


def test_stab4_cfg_wiring():
    cfg = S._stab4_env_cfg(play=False)
    r = cfg.rewards["yaw_rate_bias"]
    assert r.weight == -2.5 and r.params["command_name"] == "twist" and r.params["terrain_name"] == "flat"
    assert cfg.events["reset_base"].func is S._reset_stab2                       # Stab2 environment
    assert cfg.commands["twist"].terrain_target_caps == {"obstacles": 2.5, "random_rough": 4.5}
    assert not getattr(cfg.commands["twist"], "dash_full_target", False)
    rl = [f for n, _e, f in S.phase4_stab_tasks() if n == "Stab4"][0]()
    assert rl.algorithm.max_learning_rate == 2e-5 and rl.algorithm.estimator_learning_rate == 1e-4
    assert rl.algorithm.actor_freeze_updates == 50 and rl.algorithm.learning_rate == 1e-5


def test_estimator_ppo_lr_ceiling():
    from xterra_loco.mjlab.rl.estimator import EstimatorPPO
    o = EstimatorPPO.__new__(EstimatorPPO)
    o.max_learning_rate = 2e-5
    o.learning_rate = 1e-5
    o.learning_rate = o.learning_rate * 1.5 * 1.5 * 1.5        # what rsl-rl does on small KL
    assert o.learning_rate == 2e-5
    o.max_learning_rate = None
    o.learning_rate = 1e-3
    assert o.learning_rate == 1e-3


def test_stab5_cfg_wiring():
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_file
    cfg = S._stab5_env_cfg(play=False)
    assert cfg.scene.terrain.max_init_terrain_level == 0
    assert cfg.events["reset_base"].params["hard_frac"] == 0.0
    assert cfg.curriculum["terrain_levels"].params["promote_ratio"] == 0.80
    assert cfg.events["payload_ps_uniform"].params["shift_z"] == (0.059, 0.14)
    assert cfg.commands["twist"].dash_cap_band == 0.1
    assert cfg.curriculum["terrain_target_caps"].params["exam_min_row"]["random_rough"] == 0
    sp = cfg.curriculum["speed_levels"]
    assert sp.func is speed_from_file and sp.params["x_min"] == 6.0 and sp.params["x_max"] == 8.0
    rl = [f for n, _e, f in S.phase4_stab_tasks() if n == "Stab5"][0]()
    assert rl.algorithm.max_learning_rate == 2e-5 and rl.algorithm.actor_freeze_updates == 50


def test_speed_from_file(tmp_path):
    import types as T
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_file
    ranges = T.SimpleNamespace(lin_vel_x=(-1.0, 6.0))
    term = T.SimpleNamespace(cfg=T.SimpleNamespace(ranges=ranges))
    env = T.SimpleNamespace(common_step_counter=0, command_manager=T.SimpleNamespace(get_term=lambda n: term))
    f = tmp_path / "cap.txt"
    out = speed_from_file(env, None, "twist", str(f), 6.0, 8.0)             # no file: floor
    assert float(out["speed_cap_x"]) == 6.0 and ranges.lin_vel_x == (-1.0, 6.0)
    f.write_text("6.25\n")
    env.common_step_counter = 100                                            # before the next poll: unchanged
    assert float(speed_from_file(env, None, "twist", str(f), 6.0, 8.0, poll_steps=240)["speed_cap_x"]) == 6.0
    env.common_step_counter = 300
    assert float(speed_from_file(env, None, "twist", str(f), 6.0, 8.0, poll_steps=240)["speed_cap_x"]) == 6.25
    assert ranges.lin_vel_x == (-1.0, 6.25)
    f.write_text("9.9")
    env.common_step_counter = 600
    assert float(speed_from_file(env, None, "twist", str(f), 6.0, 8.0, poll_steps=240)["speed_cap_x"]) == 8.0
    f.write_text("garbage")
    env.common_step_counter = 900
    assert float(speed_from_file(env, None, "twist", str(f), 6.0, 8.0, poll_steps=240)["speed_cap_x"]) == 8.0


def test_payload_severity_curriculum():
    import types as T
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import payload_severity
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import enroll_cohort
    n = 1000
    fell = torch.zeros(n, dtype=torch.bool)
    env = T.SimpleNamespace(common_step_counter=0, _xt_loaded=torch.ones(n, dtype=torch.bool),
                            _xt_cohort_of=torch.full((n,), -1, dtype=torch.long),
                            termination_manager=T.SimpleNamespace(get_term=lambda name: fell))
    ids = torch.arange(n)
    payload_severity(env, ids, s_start=0.3, min_episodes=400, cooldown_steps=480)   # init (startup reset)
    enroll_cohort(env, ids)                                    # 1000 loaded resets, the first 400 enroll
    assert int((env._xt_cohort_of == 0).sum()) == 400 and env._xt_cohort_enrolled == 400
    env.common_step_counter = 1000
    half = ids[:200]                                           # 200 of the 400 finish, all falls
    fell[:] = True
    out = payload_severity(env, half)
    assert abs(float(out["severity"]) - 0.3) < 1e-6 and float(out["cohort_finished"]) == 200   # waits for all
    fell[:] = False
    out = payload_severity(env, ids[200:400])                  # the other 200 finish clean -> 0.5 -> down
    assert abs(float(out["severity"]) - 0.2) < 1e-6 and env._xt_cohort_id == 1
    enroll_cohort(env, ids[:400])                              # next cohort at 0.2
    env.common_step_counter = 2000
    out = payload_severity(env, ids[:400])                     # all clean -> up to 0.3
    assert abs(float(out["severity"]) - 0.3) < 1e-6 and env._xt_payload_full_ok is False
    env._xt_psev_dec = 10
    enroll_cohort(env, ids[:400]); env.common_step_counter = 3000
    payload_severity(env, ids[:400])                           # a clean cohort AT 1.0 opens the gate
    assert env._xt_payload_full_ok is True


def test_mount_scale_keeps_mount():
    from xterra_loco.mjlab.tasks.velocity.mdp.deploy_payload import DHAV1W_MASS_KG, mount_scale
    M, m1 = DHAV1W_MASS_KG, 10.0
    for s in (0.3, 0.5, 1.0):
        k = mount_scale(s, m1)
        pos_full = 0.14 * (M + m1) / m1                  # box offset from c0 at full mass
        pos_s = (0.14 * k) * (M + s * m1) / (s * m1)     # offset produced by the scaled request
        assert abs(pos_full - pos_s) < 1e-9
    assert abs(mount_scale(0.3) * 0.14 - 0.0533) < 1e-3  # design review: +5.33 cm at 3 kg


def test_stab5_payload_curriculum_wiring():
    cfg = S._stab5_env_cfg(play=False)
    assert cfg.events["payload_full_cases"].params["severity_attr"] == S.STAB5_SEV_ATTR
    assert cfg.events["payload_ps_uniform"].params["severity_attr"] == S.STAB5_SEV_ATTR
    assert cfg.curriculum["payload_severity"].params["s_start"] == 0.3
    assert cfg.events["payload_ps_uniform"].params["mass_range"] == (10.0, 10.0)
    assert cfg.curriculum["speed_levels"].params["gate_attr"] == "_xt_payload_full_ok"
    assert cfg.curriculum["terrain_target_caps"].params["gate_attr"] == "_xt_payload_full_ok"


def test_stab6_wiring():
    cfg = S._stab6_env_cfg(play=False)
    assert cfg.events["reset_base"].params["pure_frac"] == S.STAB6_PURE_FRAC
    order = list(cfg.events)
    assert order.index("payload_ps_uniform") < order.index("pure_nominal")
    assert order.index("reset_base") < order.index("payload_full_cases")
    assert cfg.events["push_force"].params["exclude_attr"] == "_xt_pure"
    assert cfg.events["yaw_moment"].params["exclude_attr"] == "_xt_pure"


def test_stab6_reset_marks_pure_sprints(monkeypatch):
    import types as T
    cfg = S._stab6_env_cfg(play=False)
    monkeypatch.setattr(S, "reset_root_state_uniform", lambda env, ids, pose, vel: None)
    monkeypatch.setattr(S, "STAB2_AIM_FRAC", 0.0)
    n = 600
    tt = torch.tensor([0, 1, 2] * (n // 3))
    origins = torch.zeros(20, 5, 3)
    levels = torch.zeros(n, dtype=torch.long)
    terr = T.SimpleNamespace(terrain_types=tt, terrain_levels=levels, terrain_origins=origins,
                             env_origins=origins[levels, tt].clone())
    env = T.SimpleNamespace(device="cpu", cfg=cfg, num_envs=n, scene=T.SimpleNamespace(terrain=terr, env_origins=terr.env_origins))
    calls = []
    monkeypatch.setattr(S, "reset_root_state_uniform", lambda env, ids, pose, vel: calls.append((ids.clone(), pose)))
    terr.env_origins[:, 0] = torch.linspace(-100, 100, n)
    S._reset_stab2(env, torch.arange(n), {"x": (-1, 1), "y": (-1, 1), "yaw": (-3.14, 3.14)}, {}, hard_frac=0.0, pure_frac=1.0)
    assert torch.equal(env._xt_pure, tt == 1) and torch.equal(env._xt_force_dash, tt == 1)
    for ids, pose in calls:                               # pure sprints: centreline, straight along the column
        if pose["y"] == (0.0, 0.0):
            yaw = pose["yaw"][0]
            assert yaw in (0.0, math.pi)
            east = (terr.env_origins[ids, 0] < 0)
            assert bool(east.all()) == (yaw == 0.0)


def test_anchor_pulls_toward_reference():
    from xterra_loco.mjlab.rl.estimator import EstimatorPPO
    o = EstimatorPPO.__new__(EstimatorPPO)
    o._anchor = (1.0, 0.1, 100)
    assert o._anchor[0] > o._anchor[1]


def test_loaded_pitch_rate_only_on_loaded():
    import types as T
    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr
    n = 4
    w = torch.full((n, 3), 5.0)                                   # roll / yaw rates must not count
    w[:, 1] = torch.tensor([1.0, -2.0, 0.5, -0.25])
    env = T.SimpleNamespace(num_envs=n, device="cpu",
                            scene={"robot": T.SimpleNamespace(data=T.SimpleNamespace(root_link_ang_vel_b=w))},
                            _xt_loaded=torch.tensor([True, True, False, False]))
    assert torch.allclose(sr.loaded_pitch_rate(env), torch.tensor([1.0, 2.0, 0.0, 0.0]))
    del env._xt_loaded                                            # no payload events yet: no penalty
    assert torch.all(sr.loaded_pitch_rate(env) == 0)


def test_stab7_wiring():
    from xterra_loco.mjlab.tasks.velocity.mdp import stab_rewards as sr
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_file
    cfg = S._stab7_env_cfg(play=False)
    rb = cfg.events["reset_base"]
    assert rb.func is S._reset_stab2 and rb.params["pure_frac"] == 0.75
    assert "hard_frac" not in rb.params                           # Stab2's 25 % hard obstacle rows kept
    assert cfg.scene.terrain.max_init_terrain_level == cfg.scene.terrain.terrain_generator.num_rows - 1
    order = list(cfg.events)
    assert order.index("payload_ps_uniform") < order.index("pure_nominal")
    assert cfg.events["push_force"].params["exclude_attr"] == "_xt_pure"
    assert cfg.events["leg_motor_law"].params["measured_frac"] == 0.8
    assert cfg.events["leg_motor_law"].params["exact_frac"] == 0.25
    assert "severity_attr" not in cfg.events["payload_full_cases"].params      # full severity
    assert cfg.events["payload_full_cases"].params["frac"] == S.PS_PAYLOAD_FRAC
    assert "payload_severity" not in cfg.curriculum
    sp = cfg.curriculum["speed_levels"]
    assert sp.func is speed_from_file and sp.params["x_min"] == 6.0 and sp.params["x_max"] == 6.0
    r = cfg.rewards["loaded_pitch_rate"]
    assert r.func is sr.loaded_pitch_rate and r.weight == -0.15
    rl = S.phase4_stab7_tasks()[0][2]()
    a = rl.algorithm
    assert a.actor_freeze_updates == 50 and a.learning_rate == 1e-5 and a.schedule == "fixed"
    assert a.estimator_learning_rate == 1e-5 and a.anchor_lambda == 0.0
    assert rl.num_steps_per_env == 48 and rl.save_interval == 50
    play = S._stab7_env_cfg(play=True)
    assert "loaded_pitch_rate" not in play.rewards or play.rewards["loaded_pitch_rate"].weight == -0.15
