"""Phase4-Polish (Codex round 37, 23 Nov): launch profiles of the dash lane, the launch cohort's payload, the three
polish rewards and the task wiring. Unit tests on fake envs; the real env is in test_polish_env_runtime.py."""
import math
import types as T

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import commands as C


# ----------------------------------------------------------------------------- launch profiles
def test_step_profile_is_the_goal_at_all_times():
    t = torch.tensor([0.0, 0.3, 2.0, 9.0])
    v = C.dash_profile_value(t, torch.full((4,), 6.0), torch.zeros(4, dtype=torch.long))
    assert torch.allclose(v, torch.full((4,), 6.0))


def test_standing_ramp_reaches_the_goal_after_ramp_s():
    t = torch.tensor([0.0, 0.25, 0.5, 1.0, 3.0])
    v = C.dash_profile_value(t, torch.full((5,), 6.0), torch.ones(5, dtype=torch.long), ramp_s=1.0)
    assert torch.allclose(v, torch.tensor([0.0, 1.5, 3.0, 6.0, 6.0]))


def test_rolling_profile_ramps_to_3_holds_then_ramps_to_the_goal():
    t = torch.tensor([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 4.0])
    v = C.dash_profile_value(t, torch.full((8,), 6.0), torch.full((8,), 2, dtype=torch.long),
                             ramp_s=1.0, roll_v=3.0, roll_ramp_s=0.5, roll_hold_s=1.0)
    assert torch.allclose(v, torch.tensor([0.0, 1.5, 3.0, 3.0, 3.0, 4.5, 6.0, 6.0]))


def test_profile_end_times():
    end = C.dash_profile_end(torch.tensor([0, 1, 2]), ramp_s=1.0, roll_ramp_s=0.5, roll_hold_s=1.0)
    assert torch.allclose(end, torch.tensor([0.0, 1.0, 2.5]))


# ----------------------------------------------------------------------------- rewards
def _robot(n, jv=None, vx=None, gx=None, yaw=None):
    data = T.SimpleNamespace(
        joint_vel=torch.zeros(n, 16) if jv is None else jv,
        root_link_lin_vel_b=torch.zeros(n, 3) if vx is None else vx,
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1) if gx is None else gx,
        heading_w=torch.zeros(n) if yaw is None else yaw)
    return T.SimpleNamespace(data=data)


def test_onset_leg_accel_fires_only_after_a_command_step():
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 3
    cmd = torch.zeros(n, 3)
    rob = _robot(n)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": rob},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd))
    legs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    acfg = T.SimpleNamespace(name="robot", joint_ids=legs)
    term = pr.onset_leg_accel(T.SimpleNamespace(params={}), env)
    kw = dict(command_name="twist", asset_cfg=acfg, window_s=0.5, min_step=0.3, norm=120.0, clip=2.0)
    term.reset(torch.arange(n))
    assert torch.all(term(env, **kw) == 0)                        # standing, no command change
    cmd[0, 0] = 6.0                                               # env 0: a step from rest
    cmd[1, 0] = 0.12                                              # env 1: one tick of a ramp (< 0.3 m/s)
    rob.data.joint_vel = torch.zeros(n, 16)
    rob.data.joint_vel[:, legs] = 2.4                             # 2.4 rad/s in one 0.02 s tick = 120 rad/s^2
    rob.data.joint_vel[:, 3] = 99.0                               # a wheel: ignored
    out = term(env, **kw)
    assert abs(float(out[0]) - 1.0) < 1e-5 and float(out[1]) == 0 and float(out[2]) == 0
    rob.data.joint_vel = rob.data.joint_vel.clone()
    rob.data.joint_vel[:, legs] += 100.0                          # 5000 rad/s^2: clipped at 2 -> 4
    assert abs(float(term(env, **kw)[0]) - 4.0) < 1e-5
    for _ in range(30):                                           # the 0.5 s window closes
        out = term(env, **kw)
    assert float(out[0]) == 0
    term.reset(torch.tensor([0]))                                 # reset: the held 6.0 is a step from rest again,
    rob.data.joint_vel = rob.data.joint_vel.clone()               # and the reset velocities are the baseline
    rob.data.joint_vel[:, legs] += 2.4                            # the FIRST action of the episode moves the legs
    out = term(env, **kw)
    assert abs(float(out[0]) - 1.0) < 1e-4                        # counted (Codex round 38)
    assert float(out[1]) == 0 and float(out[2]) == 0              # envs 1, 2 were not reset: no window open


def test_launch_nose_down_window_lead_and_sign():
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 4
    goal = torch.zeros(n)
    ramp_end = torch.tensor([0.0, 1.0, 0.0, 0.0])
    target = torch.zeros(n, 3)
    tw = T.SimpleNamespace(launch_goal_vx=goal, launch_ramp_end_s=ramp_end)
    g = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
    rob = _robot(n, gx=g)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": rob},
                            command_manager=T.SimpleNamespace(get_term=lambda name: tw,
                                                              get_command=lambda name: target))
    term = pr.launch_nose_down(T.SimpleNamespace(params={}), env)
    kw = dict(command_name="twist", target_name="twist_target", free_deg=5.0, norm_deg=10.0, clip=3.0,
              min_step=0.3, after_s=1.0, lead=0.3)
    term.reset(torch.arange(n))
    goal[:] = torch.tensor([6.0, 6.0, 6.0, 0.2])                  # env 3: a goal change below 0.3 never arms
    target[:, 0] = torch.tensor([6.0, 6.0, 6.0, 0.2])
    nose = math.sin(math.radians(15.0))                           # 15 deg nose DOWN: g_x > 0
    g[:, 0] = nose
    g[2, 0] = -nose                                               # env 2: nose UP is free
    out = term(env, **kw)
    assert abs(float(out[0]) - 1.0) < 1e-4                        # ((15 - 5) / 10)^2
    assert abs(float(out[1]) - 1.0) < 1e-4 and float(out[2]) == 0 and float(out[3]) == 0
    g[0, 0] = math.sin(math.radians(60.0))                        # clipped at 3 -> 9
    assert abs(float(term(env, **kw)[0]) - 9.0) < 1e-3
    g[0, 0] = nose
    rob.data.root_link_lin_vel_b[0, 0] = 5.8                      # caught up (lead < 0.3): free
    assert float(term(env, **kw)[0]) == 0
    rob.data.root_link_lin_vel_b[0, 0] = 0.0
    for _ in range(60):                                           # 1.2 s later: env 0 (step, 1 s) is out,
        out = term(env, **kw)                                     # env 1 (1 s ramp + 1 s) still in
    assert float(out[0]) == 0 and abs(float(out[1]) - 1.0) < 1e-4
    for _ in range(50):
        out = term(env, **kw)
    assert float(out[1]) == 0


def test_strafe_heading_error_is_referenced_to_segment_onset():
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 3
    cmd = torch.zeros(n, 3)
    yaw = torch.tensor([3.10, 0.0, 0.0])
    tw = T.SimpleNamespace(command=cmd, is_heading_env=torch.zeros(n, dtype=torch.bool))
    rob = _robot(n, yaw=yaw)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": rob},
                            command_manager=T.SimpleNamespace(get_term=lambda name: tw))
    term = pr.strafe_heading_error(T.SimpleNamespace(params={}), env)
    kw = dict(command_name="twist", norm_deg=10.0, clip=3.0)
    term.reset(torch.arange(n))
    cmd[0, 1] = 0.5                                               # env 0: pure strafe
    cmd[1] = torch.tensor([2.0, 0.5, 0.0])                        # env 1: forward + lateral -> not pure
    assert torch.all(term(env, **kw) == 0)                        # onset: heading referenced here
    yaw[0] = -3.10                                                # crossed +-pi: 0.083 rad = 4.77 deg
    yaw[1] = 1.0
    out = term(env, **kw)
    exp = (math.degrees(2 * math.pi - 6.20) / 10.0) ** 2
    assert abs(float(out[0]) - exp) < 1e-3 and float(out[1]) == 0 and float(out[2]) == 0
    cmd[0, 1] = -0.5                                              # a new strafe segment re-references
    assert float(term(env, **kw)[0]) == 0
    cmd[0, 1] = 0.4                                               # the command changes AND the robot yaws in the
    yaw[0] = -3.00                                                # same step: the reference is the heading BEFORE
    out = term(env, **kw)                                         # that first action (-3.10), Codex round 38
    assert abs(float(out[0]) - (math.degrees(0.10) / 10.0) ** 2) < 1e-3
    tw.is_heading_env[0] = True                                   # heading envs steer themselves: not scored
    yaw[0] = 0.0
    assert float(term(env, **kw)[0]) == 0


def test_launch_cohort_counts_each_final_case_once(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 4
    tw = T.SimpleNamespace(preselect_dash=lambda ids: torch.tensor([1, 2, 1, -1])[ids])
    env = T.SimpleNamespace(num_envs=n, device="cpu", command_manager=T.SimpleNamespace(get_term=lambda name: tw),
                            _xt_full_case=torch.tensor([3, -1, 0, 5]),          # the 10 % nine-case draw's marks
                            _xt_full_case_counts=torch.tensor([4, 0, 0, 2, 0, 1, 0, 0, 0]))
    monkeypatch.setattr(pr, "payload_full_extent_cases", lambda *a, **k: None)
    pr.launch_cohort(env, torch.arange(n), loaded_frac=1.0, asset_cfg=None)
    # envs 0 and 2 are overridden: their earlier cases (3 and 0) are uncounted; env 3 is not a ramped launch
    assert env._xt_full_case_counts.tolist() == [3, 0, 0, 1, 0, 1, 0, 0, 0]


def test_avg_velocity_tracking_keeps_one_segment_through_a_ramp(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
    monkeypatch.setattr(xr, "_percmd_err2", lambda env, cmd, v, *a: torch.sum((cmd - v) ** 2, dim=1))
    n = 2
    cmd, v = torch.zeros(n, 3), torch.zeros(n, 3)
    shaped = torch.tensor([True, False])
    tw = T.SimpleNamespace(launch_shaped=shaped)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, episode_length_buf=torch.full((n,), 5),
                            scene={"robot": T.SimpleNamespace(data=T.SimpleNamespace(root_link_lin_vel_b=v))},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd,
                                                              get_term=lambda name: tw))
    kw = dict(command_name="twist_target", window_s=1.0, asset_cfg=T.SimpleNamespace(name="robot"))
    xr.track_avg_lin_vel_xy_percmd_exp(env, **kw)
    for k in range(1, 6):                                         # ramp ticks: command and speed rise together
        cmd[:, 0] = 0.1 * k
        v[:, 0] = 0.1 * k
        out = xr.track_avg_lin_vel_xy_percmd_exp(env, **kw)
    ema, cema = env._xt_avgvel_ema, env._xt_avgvel_cmd_ema
    # env 1 (not shaped): every command change restarts the average at the measured speed (lineage behaviour)
    assert abs(float(ema[1, 0]) - 0.5) < 1e-6 and abs(float(cema[1, 0]) - 0.5) < 1e-6
    # env 0 (shaped dash): the ramp is ONE segment - the average lags, and the target is averaged the same way
    assert float(ema[0, 0]) < 0.1 and abs(float(ema[0, 0]) - float(cema[0, 0])) < 1e-6
    assert abs(float(out[0]) - 1.0) < 1e-6                        # following the ramp exactly scores exp(0)
    shaped[:] = False                                             # no shaped env at all: the lineage function
    cmd[:, 0] = 0.7
    xr.track_avg_lin_vel_xy_percmd_exp(env, **kw)
    assert abs(float(env._xt_avgvel_ema[0, 0]) - 0.5) < 1e-6


def test_onset_leg_accel_first_ever_episode_uses_the_resolved_joints():
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 2
    legs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
    cmd = torch.zeros(n, 3)
    rob = _robot(n)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": rob},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd))
    acfg = T.SimpleNamespace(name="robot", joint_ids=legs)
    term = pr.onset_leg_accel(T.SimpleNamespace(params={"asset_cfg": acfg}), env)
    term.reset(torch.arange(n))                                   # the very first reset: no reward call yet
    cmd[0, 0] = 6.0
    rob.data.joint_vel = torch.zeros(n, 16)
    rob.data.joint_vel[:, legs] = 2.4
    out = term(env, command_name="twist", asset_cfg=acfg)
    assert abs(float(out[0]) - 1.0) < 1e-5 and float(out[1]) == 0  # Codex round 39


def test_strafe_reference_at_a_reset_is_the_reset_heading():
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 1
    cmd = torch.zeros(n, 3)
    rob = _robot(n, yaw=torch.tensor([0.6]))                      # heading after the first action
    qpos = torch.zeros(n, 7)                                      # the reset wrote yaw 0.5 rad
    qpos[:, 3], qpos[:, 6] = math.cos(0.25), math.sin(0.25)
    rob.data.data = T.SimpleNamespace(qpos=qpos)
    rob.data.indexing = T.SimpleNamespace(free_joint_q_adr=torch.arange(7))
    tw = T.SimpleNamespace(command=cmd, is_heading_env=torch.zeros(n, dtype=torch.bool))
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": rob},
                            command_manager=T.SimpleNamespace(get_term=lambda name: tw))
    term = pr.strafe_heading_error(T.SimpleNamespace(params={}), env)
    term.reset(torch.arange(n))
    cmd[0, 1] = 0.5                                               # a strafe that starts at the reset
    out = term(env, command_name="twist")
    assert abs(float(out[0]) - (math.degrees(0.1) / 10.0) ** 2) < 1e-3


def test_launch_stats_reports_pooled_counts():
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import launch_stats
    pool = torch.zeros(3, 3, 4, dtype=torch.float64)
    pool[2, 2] = torch.tensor([10.0, 4.0, 8.0, 23.2])   # rolling, x +7: 10 launched, 4 terminated, 8 entries
    tw = T.SimpleNamespace(launch_pool=pool, dash_step_pool=torch.tensor([90.0, 20.0], dtype=torch.float64))
    env = T.SimpleNamespace(command_manager=T.SimpleNamespace(get_term=lambda name: tw))
    out = launch_stats(env, None, command_name="twist")
    assert float(out["n_roll_f"]) == 10 and abs(float(out["term_frac_roll_f"]) - 0.4) < 1e-6
    assert abs(float(out["entry_frac_roll_f"]) - 0.8) < 1e-6 and abs(float(out["entry_vx_roll_f"]) - 2.9) < 1e-6
    assert abs(float(out["dash_v_step"]) - 4.5) < 1e-6 and float(out["n_step_other"]) == 0


# ----------------------------------------------------------------------------- cohort event
def test_launch_cohort_loads_only_ramped_launches(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    n = 4000
    prof = torch.randint(-1, 3, (n,))
    seen = {}
    tw = T.SimpleNamespace(preselect_dash=lambda ids: prof[ids])
    env = T.SimpleNamespace(num_envs=n, device="cpu", command_manager=T.SimpleNamespace(get_term=lambda name: tw))

    def fake_cases(env_, ids, frac, mass_kg, cases, asset_cfg):
        seen.update(ids=ids.clone(), frac=frac, mass=mass_kg, cases=cases)
    monkeypatch.setattr(pr, "payload_full_extent_cases", fake_cases)
    torch.manual_seed(0)
    pr.launch_cohort(env, torch.arange(n), command_name="twist", loaded_frac=0.25,
                     cases=((0.0, 0.0, 0.14), (0.07, 0.0, 0.14)), asset_cfg=None)
    ramped = int((prof >= 1).sum())
    assert torch.all(prof[seen["ids"]] >= 1)                      # never a step dash or a non-dash env
    assert abs(seen["ids"].numel() / ramped - 0.25) < 0.04
    assert seen["frac"] == 1.0 and seen["mass"] == 10.0 and len(seen["cases"]) == 2


# ----------------------------------------------------------------------------- wiring
def test_polish_wiring():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_polish_env_cfg as P
    from xterra_loco.mjlab.tasks.velocity.mdp import polish_rewards as pr
    cfg = P._polish_env_cfg(play=False)
    tw = cfg.commands["twist"]
    assert tw.dash_profile_probs == (0.5, 0.25, 0.25) and tw.rel_dash_envs == 0.5
    assert tw.dash_range == (5.5, 6.5) and tw.dash_cap_band == 0.0
    assert (tw.dash_ramp_s, tw.dash_roll_v, tw.dash_roll_ramp_s, tw.dash_roll_hold_s) == (1.0, 3.0, 0.5, 1.0)
    order = list(cfg.events)
    assert order.index("payload_full_cases") < order.index("launch_cohort")
    lc = cfg.events["launch_cohort"]
    assert lc.func is pr.launch_cohort and lc.params["loaded_frac"] == 0.25
    assert lc.params["cases"] == ((0.0, 0.0, 0.14), (0.07, 0.0, 0.14))
    assert cfg.events["payload_full_cases"].params["frac"] == 0.10             # FastV65's mix elsewhere
    assert cfg.events["leg_motor_law"].params["measured_frac"] == 0.5          # native motor mix
    R = cfg.rewards
    assert R["onset_leg_accel"].weight == -0.04 and R["onset_leg_accel"].func is pr.onset_leg_accel
    assert R["launch_nose_down"].weight == -0.10 and R["launch_nose_down"].params["target_name"] == "twist_target"
    assert R["strafe_heading_error"].weight == -0.04
    from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import launch_stats
    assert cfg.curriculum["launch_stats"].func is launch_stats
    rl = P.phase4_polish_tasks()[0][2]()
    a = rl.algorithm
    assert rl.max_iterations == 75 and rl.save_interval == 25 and rl.num_steps_per_env == 48
    assert a.actor_freeze_updates == 25 and a.schedule == "fixed"
    assert a.learning_rate == 1e-5 and a.estimator_learning_rate == 1e-5 and a.anchor_lambda == 0.0
