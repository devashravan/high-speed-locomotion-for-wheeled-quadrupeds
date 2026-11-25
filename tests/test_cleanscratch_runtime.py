"""CleanScratch-1 on a real (small) env: the emitted command is what every reward reads and obeys the standing start,
the cap of the ground under the robot and the yaw limit; dashes spawn along their column; the stage settings reach
the events; the row exam latches at the tile exit; timed pushes fire and pause the standing imitation; the exam
accumulators fill; stepping stays finite."""
from __future__ import annotations

import importlib
import math
import warnings

import pytest
import torch

N = 512
cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")


@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = cs.clean_scratch_env_cfg(play=False)
    cfg.seed = 3
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 3
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        e = ManagerBasedRlEnv(cfg, device=device)
    e.reset()
    yield e
    e.close()


def _zero(env):
    return torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)


def _off_axis(env, ids):
    return torch.sin(env.scene["robot"].data.heading_w[ids]).abs()            # 0 for a heading along +x or -x


def _clear(env):
    """Back to a fresh stage-1 curriculum on row 0."""
    env._xt_speed_cs = None
    cs.cs_state(env)
    terrain = env.scene.terrain
    terrain.terrain_levels[:] = 0
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.reset()


def test_reset_state_and_first_steps(env):
    tw = env.command_manager.get_term("twist")
    rm = env.reward_manager                                                   # Round 51 schedule at stage 1
    assert rm.get_term_cfg("cs_fore_aft").weight == pytest.approx(-0.1)
    assert rm.get_term_cfg("track_lin_vel_x").params["std_min"] == pytest.approx(0.40)
    assert rm.get_term_cfg("directional_progress").weight == pytest.approx(0.75)
    terrain = env.scene.terrain
    assert type(tw) is cs.ScratchCommand
    st = cs.cs_state(env)
    assert st is env._xt_speed_cs and [st["exams"][k]["cap"] for k in cs.CLASSES] == [1.0] * 4
    assert int(terrain.terrain_levels.max()) == 0                             # everybody starts on row 0
    assert tw._col_class.tolist() == [2, 2, 1, 0, 2, 1] and tw.flat_col == 3 and tw.n_cols == 6
    shares = [float((terrain.terrain_types == i).float().mean()) for i in range(6)]
    assert shares == pytest.approx(list(cs.TILES.values()), abs=0.005)
    # stage 1 settings reached the event terms
    em = env.event_manager
    assert em.get_term_cfg("push_force").params["force_magnitude"] == (0.0, 0.0)
    assert em.get_term_cfg("leg_motor_law").params["offset_nm"] == pytest.approx(0.75)
    assert em.get_term_cfg("base_inertia").params["alpha_range"] == pytest.approx((-0.0125, 0.0125))
    assert em.get_term_cfg("payload_full_cases").params["frac"] == 0.0 and env._cs_no_yaw.all()
    assert not cs.loaded(env).any() and not (tw.is_free | tw.is_extreme | tw.is_stacked | tw.is_challenge).any()
    # dashes: half of the flat spawns, 55 % of the hazard spawns; they head along their column
    dash = tw.is_dash_env
    flat = terrain.terrain_types == tw.flat_col
    assert 0.38 < float(dash[flat].float().mean()) < 0.62 and 0.43 < float(dash[~flat].float().mean()) < 0.67
    assert float(_off_axis(env, dash).max()) < math.sin(cs.DASH_YAW_JITTER + 0.01)
    assert float(_off_axis(env, ~dash).max()) > 0.5                           # the others keep a random heading
    # terrain-row exams: 40 of the 55 hazard dashes, never on flat; at a 1 m/s cap they are commanded exactly 1 m/s
    exam = tw.row_exam
    assert not exam[flat].any() and (exam <= dash).all()
    assert 0.55 < float(exam[dash & ~flat].float().mean()) < 0.88
    assert torch.allclose(tw.request[exam, 0], torch.ones(int(exam.sum()), device=env.device))
    rest = dash & ~exam & ~tw.is_step
    assert (tw.request[rest, 0] >= 0.5 - 1e-6).all() and (tw.request[rest, 0] <= 1.0 + 1e-6).all()
    assert (tw.request[dash, 1:].abs().sum(dim=1) == 0).all()
    step = tw.is_step
    assert not step[~flat].any() and 0.1 < float(step[dash & flat].float().mean()) < 0.42
    # standing start: about half of the moving episodes; held envs emit zero and are not "locomoting"
    moving = tw.request.abs().sum(dim=1) > 0.1
    held = tw.hold
    assert not held[~moving].any() and 0.38 < float(held[moving].float().mean()) < 0.62
    assert (tw.stand_until[held] >= cs.STAND_LO).all() and (tw.stand_until[held] <= cs.STAND_HI).all()
    assert (tw.command[held] == 0).all() and (tw.since_onset[held] == -1).all()
    assert torch.equal(env._cs_no_push, held)                                 # stage 1: no pushes in the stand
    go = moving & ~held
    assert (tw.since_onset[go] >= 0).all() and (tw.command[go].abs().sum(dim=1) > 0.1).all()
    act = _zero(env)
    for _ in range(12):
        _, rew, *_ = env.step(act)
        assert torch.isfinite(rew).all()
    # what the actor observes is what the rewards score
    assert torch.equal(env.command_manager.get_command("twist"), env.command_manager.get_command("twist_target"))
    assert getattr(env, "_xt_speed_stdk_x", None) is None                     # no inherited tracking-std override
    names = list(env.reward_manager.active_terms)
    assert all(k in names for k in cs.NEW_REWARDS) and not any(k in names for k in cs.REMOVED)
    alive = env.episode_length_buf >= 12
    sel = alive & ~tw.is_heading_env                                          # (the yaw command of a heading env is live)
    assert torch.equal(cs.standing(env)[sel], (tw.hold | ~moving)[sel])       # 0.24 s in: every zero command stands
    assert torch.allclose(tw.spawn_xy[alive], env.scene.env_origins[alive, :2], atol=0.8)
    assert torch.allclose(tw.spawn_dir[alive].norm(dim=1), torch.ones(int(alive.sum()), device=env.device), atol=1e-4)
    assert torch.equal(tw.tile_class()[alive], tw._col_class[terrain.terrain_types[alive].long()])
    for _ in range(60):                                                       # settle: 1.4 s at zero action
        env.step(act)
    mask = env.extras["stand_mask"]
    still = cs.standing(env) & (env.episode_length_buf >= 70) & cs.on_flat_tile(env)
    assert mask.dtype == torch.bool and int(mask.sum()) > N // 8
    # review A23: the mask is taken after the command update, so it describes exactly what the actor is about to see:
    # a zero command, a deliberate stand, an unloaded robot that is nearly still
    data = env.scene["robot"].data
    assert (env.command_manager.get_command("twist")[mask] == 0).all() and cs.standing(env)[mask].all()
    assert not cs.loaded(env)[mask].any()
    assert (data.root_link_lin_vel_b[mask, :2].norm(dim=1) < cs.BC_MAX_V).all()
    assert (data.root_link_ang_vel_b[mask, 2].abs() < cs.BC_MAX_W).all()
    r = env.reward_manager._step_reward[still]
    # the zero action (the standing imitation target) costs next to nothing on the standing terms
    assert float(r[:, names.index("cs_stand_pose")].mean()) > -0.01
    assert float(r[:, names.index("cs_stand_height")].mean()) > -0.02
    for k in ("cs_fore_aft", "cs_min_gap", "cs_track", "cs_dip", "cs_joint_pos", "energy_eff", "directional_progress"):
        assert float(r[:, names.index(k)].abs().max()) == 0.0, k              # locomotion terms are off while standing
    # review A20, on the real model: wheel order FL, RL, FR, RR. Front minus rear along x and left minus right along y
    # are both POSITIVE and of the robot's size (0.545 m wheelbase, about 0.5 m track); a wrong order flips a sign
    _, (fa, tr) = cs._spacing(env)
    assert (fa[still] > 0.45).all() and (fa[still] < 0.65).all() and (tr[still] > 0.35).all() and (tr[still] < 0.65).all()
    rel = (mask & tw.hold).nonzero().flatten()[:30]                           # held robots, released in the next step
    assert rel.numel() >= 10
    tw.stand_until[rel] = env.episode_length_buf[rel].float() * env.step_dt + 0.5 * env.step_dt
    env.step(act)
    alive = env.episode_length_buf[rel] > 1
    assert not tw.hold[rel][alive].any() and (tw.command[rel][alive].abs().sum(dim=1) > 0.1).all()
    assert not env.extras["stand_mask"][rel][alive].any()                     # no zero-action target on a launch command


def test_stage_jump_caps_payload_free_and_extreme(env):
    """Jump the curriculum to stage 4 with unequal caps and the full payload tier; the next reset applies it."""
    _clear(env)
    tw = env.command_manager.get_term("twist")
    st = cs.cs_state(env)
    for name, cap in zip(cs.CLASSES, (6.0, 4.0, 2.0, 3.0)):
        st["exams"][name]["cap"] = cap
    st["ptier"]["tier"] = 3.0
    st["rows"], st["cover"] = {"random_rough": 2.0, "obstacles": 2.0}, {"random_rough": 1.0, "obstacles": 1.0}
    env.reset()
    assert st["peak"] == 6.0 and tw.cfg.ranges.lin_vel_x == (-1.0, 6.0) and cs.payload_tier(env) == 3
    assert tw.cfg.dash_frac_by_terrain["flat"] == 0.75
    em = env.event_manager
    assert em.get_term_cfg("push_force").params["force_magnitude"] == (250.0, 250.0)
    assert em.get_term_cfg("leg_motor_law").params["offset_nm"] == pytest.approx(3.0)
    assert em.get_term_cfg("payload_full_cases").params["frac"] == pytest.approx(0.075)
    assert em.get_term_cfg("payload_ps_uniform").params["frac"] == pytest.approx(0.075 / 0.925)
    assert not env._cs_no_yaw.any() and 0.5 <= env._cs_sev_uniform <= 1.0
    is_loaded = cs.loaded(env)
    assert 0.08 < float(is_loaded.float().mean()) < 0.23                      # 15 % carry a payload
    assert (tw.spawn_class[is_loaded] == cs.PAYLOAD).all() and (tw.spawn_class[~is_loaded] != cs.PAYLOAD).all()
    # FREE 15 %, inside it EXTREME (5 % of episodes, never a dash, never loaded) and STACKED (exact corner loads)
    assert 0.10 < float(tw.is_free.float().mean()) < 0.32
    assert (tw.is_extreme <= tw.is_free).all() and (tw.is_stacked <= tw.is_free).all()
    assert not (tw.is_extreme & (tw.is_dash_env | is_loaded)).any() and 0.005 < float(tw.is_extreme.float().mean()) < 0.06
    assert (tw.is_stacked <= (is_loaded & (env._xt_full_case >= 0))).all() and int(tw.is_stacked.sum()) > 0
    assert not (tw.row_exam & (tw.is_free | is_loaded)).any() and not (tw.is_free & tw.is_challenge).any()
    top = (tw.request[:, 0] == 6.0) & (tw.request[:, 2].abs() == 1.0) & (tw.request[:, 1] == 0)
    assert int((top & tw.is_extreme).sum()) > 0                               # top speed with top yaw rate, as the judge asks
    assert torch.equal(env._cs_no_push, torch.zeros_like(tw.hold))            # from late S3 the stand is pushed too
    # review A13: a FREE dash on a hazard column really asks for the flat cap (it was drawn from its class cap)
    hazard_col = env.scene.terrain.terrain_types != tw.flat_col
    fd = tw.is_free & tw.is_dash_env & ~tw.is_step
    assert int((fd & hazard_col).sum()) > 0 and (tw.request[fd, 0] >= 0.9 * 6.0 - 1e-5).all()
    assert (tw.request[fd, 0] <= 6.0 + 1e-5).all()
    # review A12: aimed crossings are known to the command term; never a challenge or a step dash; half are FREE
    aimed = tw.is_aimed
    assert int(aimed.sum()) > 10 and (aimed <= (tw.is_dash_env & ~hazard_col)).all()
    assert not (aimed & (tw.is_challenge | tw.is_step)).any()
    assert 0.25 < float(tw.is_free[aimed].float().mean()) < 0.80
    # review A14: above 3 m/s the sideways command is removed, the yaw command is not
    fast = tw.request[:, 0] > 3.0 + 1e-6
    assert (tw.request[fast, 1] == 0).all()
    assert int((fast & ~tw.is_dash_env & ~tw.is_heading_env & (tw.request[:, 2].abs() > 0.3)).sum()) > 5
    tw.stand_until[:] = 0.0                                                   # nobody waits: every command is live
    act = _zero(env)
    env.step(act)
    # the sprint exam: ordinary near-cap flat dashes are attempts; aimed, FREE and EXTREME episodes never are
    near = (tw.command[:, 0] >= 0.91 * 6.0) & (tw.raw_tile_class() == cs.FLAT) & ~is_loaded
    plain = near & tw.is_dash_env & ~aimed & ~tw.is_free & ~tw.is_challenge & ~tw.is_step
    assert int(plain.sum()) > 5 and tw.att[plain, cs.FLAT].all()
    assert int((near & aimed).sum()) > 3 and not tw.att[aimed][:, cs.FLAT].any()
    assert int((near & tw.is_free).sum()) > 3 and not tw.att[tw.is_free].any()
    caps = tw.caps()
    tile = tw.tile_class()
    cap = cs.emitted_cap(caps, tile, is_loaded, tw.is_free, tw.is_challenge)
    cmd = tw.command
    assert (cmd[:, :2].norm(dim=1) <= cap + 1e-4).all()
    assert torch.equal(cmd, env.command_manager.get_command("twist_target"))
    live = ~tw.hold & ~tw.is_standing_env
    want = cs.clip_xy(tw.request, cap)
    lim = cs.yaw_limit(1.0, 2.0, want[:, 0])
    lim = torch.where(tw.is_extreme, torch.ones_like(lim), lim)
    h = tw.is_heading_env
    assert torch.allclose(cmd[live, :2], want[live, :2], atol=1e-5)
    assert (cmd[:, 2].abs() <= lim + 1e-5).all()
    assert torch.allclose(cmd[live & ~h, 2], torch.maximum(torch.minimum(want[:, 2], lim), -lim)[live & ~h], atol=1e-5)
    fast_turn = live & ~tw.is_extreme & (cmd[:, 0] >= 4.0) & (tw.request[:, 2].abs() > 0.6)
    assert int(fast_turn.sum()) > 0 and (cmd[fast_turn, 2].abs() <= 2.0 / cmd[fast_turn, 0] + 1e-5).all()
    ext_live = live & tw.is_extreme & top                                     # 6 m/s with 1 rad/s reaches the actor
    assert int(ext_live.sum()) > 0
    assert torch.allclose(cmd[ext_live, 2].abs(), torch.ones(int(ext_live.sum()), device=env.device))
    assert torch.allclose(cmd[ext_live, 0], torch.full((int(ext_live.sum()),), 6.0, device=env.device))
    assert int((fd & hazard_col & live & (tile != cs.FLAT)).sum()) > 0        # a FREE dash keeps its speed on the hazard
    assert torch.allclose(cmd[fd & live, 0], tw.request[fd & live, 0], atol=1e-5)
    obst = (tile == cs.OBSTACLES) & ~is_loaded & ~tw.is_free & live & (tw.request[:, :2].norm(dim=1) > 2.0)
    assert int(obst.sum()) > 0
    assert torch.allclose(cmd[obst, :2].norm(dim=1), torch.full((int(obst.sum()),), 2.0, device=env.device), atol=1e-4)
    # dash speeds: a row exam at 1-2.5 m/s (or its cap), a long dash at 0.5-1.0 of its class cap, a challenge at 6.5
    dash = tw.is_dash_env
    spawn_cap = caps[tw.spawn_class]
    exam = tw.row_exam
    assert (tw.request[exam, 0] >= 1.0 - 1e-5).all() and (tw.request[exam, 0] <= torch.clamp(spawn_cap[exam], max=2.5) + 1e-5).all()
    normal = dash & ~tw.is_challenge & ~exam & ~tw.is_step & ~tw.is_free
    assert (tw.request[normal, 0] >= 0.5 * spawn_cap[normal] - 1e-5).all()
    assert (tw.request[normal, 0] <= spawn_cap[normal] + 1e-5).all()
    assert (tw.request[tw.is_challenge, 0] == 6.5).all() and (tw.spawn_class[tw.is_challenge] == cs.FLAT).all()
    flat_dash = dash & (env.scene.terrain.terrain_types == tw.flat_col)
    assert float((_off_axis(env, flat_dash) > 0.2).float().mean()) > 0.1      # aimed crossings (25 % of flat spawns)
    out = cs.cs_speed(env, torch.zeros(0, dtype=torch.long, device=env.device))
    rm = env.reward_manager                                                   # Round 51 schedule at a 6 m/s stage cap
    assert rm.get_term_cfg("cs_fore_aft").weight == pytest.approx(-0.5) and rm.get_term_cfg("cs_track").weight == pytest.approx(-0.15)
    assert rm.get_term_cfg("cs_joint_pos").weight == pytest.approx(-0.5)
    assert rm.get_term_cfg("track_lin_vel_x").params["std_min"] == pytest.approx(0.15)
    assert rm.get_term_cfg("directional_progress").weight == pytest.approx(0.25)
    assert rm.get_term_cfg("cs_min_gap").weight == -1.0 and float(out["spacing_mult"]) == 1.0
    assert float(out["stage"]) == 4 and float(out["payload_tier"]) == 3 and float(out["cap/flat"]) == 6.0
    assert float(out["hold/flat"]) == 3                                       # 6.1 > min(4, 2) + 1.5: held by the hazards


def test_row_exam_latch_and_exit(env):
    _clear(env)
    tw = env.command_manager.get_term("twist")
    terrain = env.scene.terrain
    act = _zero(env)
    tw.stand_until[:] = 0.0                                                   # no standing start in this test
    for _ in range(5):
        env.step(act)
    ids = (tw.row_exam & (env.episode_length_buf >= 5)).nonzero().flatten()
    assert ids.numel() > 40 and not tw.row_start[ids].any() and not tw.row_done[ids].any()
    assert (tw.spawn_dir[ids, 0] > 0.99).all()                                # row 0 is in the -x half: they head into row 1
    assert torch.allclose(tw.row_exp[ids], torch.full((ids.numel(),), 4 * env.step_dt, device=env.device), atol=0.03)
    tw.spawn_xy[ids] -= 3.0 * tw.spawn_dir[ids]                               # as if 3 m had been covered
    env.step(act)
    assert tw.row_start[ids].all() and torch.allclose(tw.row_d0[ids], torch.full((ids.numel(),), 3.0, device=env.device), atol=0.1)
    e0 = tw.row_e0[ids].clone()
    tw.row_exp[ids] += 8.0                                                    # 8 m more were asked for ...
    tw.spawn_xy[ids] -= 7.6 * tw.spawn_dir[ids]                               # ... and 7.6 m more were covered
    good, back, wide, short = ids[0::4], ids[1::4], ids[2::4], ids[3::4]
    terrain.terrain_levels[ids] = -1                                          # as if the robot (on row 0) had come from the row behind
    terrain.terrain_levels[back] = 1                                          # as if it had left row 1 through its BACK edge
    tw.spawn_xy[wide] += 3.0 * torch.stack((-tw.spawn_dir[wide, 1], tw.spawn_dir[wide, 0]), dim=1)   # 3 m off its line
    tw.spawn_xy[short] += 3.0 * tw.spawn_dir[short]                           # only 4.6 m measured since the 2 m mark
    env.step(act)
    terrain.terrain_levels[ids] = 0
    assert tw.row_done[ids].all() and tw.row_clean[ids].all()
    assert tw.row_valid[good].all()
    assert not tw.row_valid[back].any() and not tw.row_valid[wide].any() and not tw.row_valid[short].any()
    assert torch.allclose(tw.row_ratio[good], torch.full((good.numel(),), 0.95, device=env.device), atol=0.02)
    assert torch.allclose(tw.row_e0[ids], e0)
    no = torch.zeros_like(tw.row_done[ids])
    up, down = cs.row_verdict(tw.row_exam[ids], tw.row_done[ids], tw.row_valid[ids], tw.row_ratio[ids],
                              tw.row_clean[ids], no, no, no, torch.zeros_like(ids), top=2)
    assert up[0::4].all() and not up[1::4].any() and not up[2::4].any() and not up[3::4].any() and not down.any()
    # the same perfect runs, had the robot left the world afterwards (review A7): none goes up
    up, _ = cs.row_verdict(tw.row_exam[ids], tw.row_done[ids], tw.row_valid[ids], tw.row_ratio[ids],
                           tw.row_clean[ids], no, ~no, no, torch.zeros_like(ids), top=2)
    assert not up.any()
    assert not cs.cs_exam_exit(env)[ids].any()
    for _ in range(int(cs.EXIT_RESET_S / env.step_dt) + 2):                   # 2 s later the exam dash is reset
        env.step(act)
    assert (env.episode_length_buf[ids] < 10).all() and not tw.row_done[ids].any()
    _clear(env)


def test_timed_push_and_standing_mask(env):
    _clear(env)
    tw = env.command_manager.get_term("twist")
    act = _zero(env)
    tw.stand_until[:] = 100.0                                                 # everybody stands
    for _ in range(60):
        env.step(act)
    mask = env.extras["stand_mask"]
    ids = (mask & cs.on_flat_tile(env)).nonzero().flatten()[:40]
    assert ids.numel() == 40 and (env._cs_push_clock[ids] > 1.0).all()
    env._cs_no_push.zero_()
    env.event_manager.get_term_cfg("push_force").params["force_magnitude"] = (250.0, 250.0)
    tw.push_timer[ids], tw.push_kind[ids] = 0.03, 1                           # a push from the front in two steps
    vmin = torch.zeros(ids.numel(), device=env.device)
    for k in range(12):
        env.step(act)
        env._cs_no_push.zero_()
        vmin = torch.minimum(vmin, env.scene["robot"].data.root_link_lin_vel_b[ids, 0])
    assert (env._cs_push_req[ids] == 0).all() and (tw.push_timer[ids] < 0).all()
    assert (env._cs_push_clock[ids] < 0.3).all() and float(vmin.median()) < -0.3     # 25 N s on 23 kg, backwards
    assert not env.extras["stand_mask"][ids].any()                            # no imitation while it recovers
    env.event_manager.get_term_cfg("push_force").params["force_magnitude"] = (0.0, 0.0)
    for _ in range(int(cs.BC_AFTER_PUSH_S / env.step_dt) + 30):
        env.step(act)
    alive = env.episode_length_buf[ids] > 150
    assert int(alive.sum()) > 20 and env.extras["stand_mask"][ids][alive].float().mean() > 0.7
    _clear(env)


def test_rollout_attempts_clocks_and_stats(env):
    _clear(env)
    tw = env.command_manager.get_term("twist")
    act = _zero(env)
    steps = 240                                                               # 4.8 s: one periodic resample
    for _ in range(steps):
        cmd = tw.command
        act.zero_()
        for j in (3, 7, 11, 15):
            act[:, j] = 1.25 * cmd[:, 0] / 0.086 / 5.0                        # wheels only
        _, rew, *_ = env.step(act)
        assert torch.isfinite(rew).all()
    alive = env.episode_length_buf >= steps
    assert int(alive.sum()) > N // 2
    t = steps * env.step_dt
    d = alive & tw.is_dash_env & ~tw.is_step
    assert int(d.sum()) > 20
    assert torch.allclose(tw.since_onset[d], (t - tw.stand_until[d]).clamp(max=t), atol=0.05)
    assert (tw.time_since_resample[d] >= t - tw.stand_until[d] - 0.05).all()  # a held dash keeps its heading reference
    o = alive & ~tw.is_dash_env
    assert (tw.time_since_resample[o] <= 4.5 + 0.05).all()
    # flat near-cap dashes: an attempt from the launch on, samples only 3 s after it
    sel = d & (tw.spawn_class == cs.FLAT) & (tw.request[:, 0] >= 0.91) & (tw.raw_tile_class() == cs.FLAT)
    assert int(sel.sum()) > 3 and tw.att[sel, cs.FLAT].all()
    want = ((t - tw.stand_until[sel] - cs.EXAM_SETTLE_S) / env.step_dt).clamp(min=0.0)
    assert (tw.ex_cnt[sel, cs.FLAT] - want).abs().max() <= 3 and (tw.ex_cnt[sel, 1:] == 0).all()
    assert (tw.ex_hi[sel] <= tw.ex_cnt[sel] + 1e-6).all() and torch.isfinite(tw.ex_err).all()
    slow = d & (tw.spawn_class == cs.FLAT) & (tw.request[:, 0] < 0.89)
    assert not tw.att[slow].any() and (tw.ex_cnt[slow].sum(dim=1) == 0).all()
    assert not tw.att[tw.row_exam].any() and (tw.ex_kind.sum(dim=1) <= tw.ex_cnt[:, 1:3].sum(dim=1) + 1e-6).all()
    hz = d & ~tw.row_exam & (tw.spawn_class != cs.FLAT) & (tw.request[:, 0] >= 0.91)
    assert int(hz.sum()) > 3 and (tw.att[hz].sum(dim=1) >= 1).all()           # long hazard dashes are attempts too
    ex = tw.row_exam & alive
    assert int(ex.sum()) > 10 and (tw.row_exp[ex] > 0.5).all()
    out = cs.cs_stats(env, torch.arange(N, device=env.device))
    for k in ("stand_frac", "free_frac", "row_exam_frac", "ground_contact_step_frac", "robot_contact_step_frac"):
        assert k in out and math.isfinite(float(out[k])), k
    assert all(math.isfinite(float(v)) for v in out.values())
    logs = cs.cs_terrain_levels(env, torch.zeros(0, dtype=torch.long, device=env.device))
    assert float(logs["max"]) <= 2 and "class_row_mean/obstacles" in logs and "row19_share/bars" in logs
    st = cs.cs_state(env)
    assert set(st["rows"]) == {"random_rough", "obstacles"} and set(st["cover"]) == {"random_rough", "obstacles"}


def test_robot_contact_ends_the_episode(env):
    tw = env.command_manager.get_term("twist")
    now = tw.robot_contact.clone()
    try:
        tw.robot_contact = torch.zeros_like(now)
        assert not cs.cs_self_contact(env).any()
        tw.robot_contact = torch.ones_like(now)
        assert cs.cs_self_contact(env).all()                                  # every robot, from the first update
    finally:
        tw.robot_contact = now
    assert not env.termination_manager.get_term_cfg("cs_self_contact").time_out


def test_queued_push_is_dropped_by_a_reset(env):
    """Review A22: a timed push asked for in the last step of an episode must not hit the next episode's robot."""
    _clear(env)
    tw = env.command_manager.get_term("twist")
    act = _zero(env)
    for _ in range(10):
        env.step(act)
    cs.cs_state(env)["dist"]["push"] = 1.0                                    # full pushes (a reset rewrites the force)
    env.event_manager.get_term_cfg("push_force").params["force_magnitude"] = (250.0, 250.0)
    ids = torch.arange(0, N, 8, device=env.device)
    env._cs_push_req[ids] = 1
    tw.push_timer[ids] = -1.0
    env.episode_length_buf[ids] = env.max_episode_length                      # the episode times out in this step
    env.step(act)
    assert (env.episode_length_buf[ids] <= 1).all()                           # they were reset ...
    assert (env._cs_push_req[ids] == 0).all() and (env._cs_push_clock[ids] > 50.0).all()   # ... and nothing pushed them
    other = torch.arange(4, N, 8, device=env.device)                          # the same request without a reset does fire
    other = other[env.episode_length_buf[other] > 5]
    env._cs_no_push.zero_()
    env._cs_push_req[other] = 1
    env.step(act)
    fired = env.episode_length_buf[other] > 5
    assert int(fired.sum()) > 20 and (env._cs_push_clock[other][fired] < 0.1).all()
    env.event_manager.get_term_cfg("push_force").params["force_magnitude"] = (0.0, 0.0)
    _clear(env)


def test_evidence_is_dropped_when_what_it_measures_changes(env):
    """Review A5 / A17: a yaw-cap, turn-budget or payload-tier move, and a hazard cap forced down by the flat cap,
    throw away the evidence the robots were still collecting under the old value."""
    _clear(env)
    tw = env.command_manager.get_term("twist")
    st = cs.cs_state(env)
    none = torch.zeros(0, dtype=torch.long, device=env.device)
    col = lambda prefix: [i for i, k in enumerate(cs.AX) if k.startswith(prefix)]     # noqa: E731
    n = cs.TURN_GATE["cnt"]

    def fill_turn():
        st["turn"]["sum"].update(cnt=n, eps=100.0, werr=0.05 * n, wmag=0.5 * n, xerr=0.05 * n, xmag=n, pos=0.5 * n,
                                 hi=0.4 * n, falls=0.0, roll=2.0 * n, rc=0.0)

    # the turn budget moves: the turn sums of the running episodes go, the yaw sums stay
    tw.ax[:] = 3.0
    for _ in range(2):
        fill_turn()
        cs.cs_speed(env, none)
    assert st["turn"]["a_lat"] == 2.5
    assert (tw.ax[:, col("turn_")] == 0).all() and (tw.ax[:, col("yaw_")] == 3.0).all()
    # the yaw cap moves: yaw AND turn evidence go (the yaw cap bounds the turn exam's limit), the open turn window too
    tw.ax[:] = 3.0
    st["mon"]["yaw"].update(err=9.0, cnt=9.0)
    for _ in range(2):
        st["yaw"]["sum"].update(cnt=20000.0, eps=100.0, err=0.05 * 20000, pos=0.5 * 20000, falls=0.0, rc=0.0)
        st["turn"]["sum"]["cnt"] = 777.0
        cs.cs_speed(env, none)
    assert st["yaw"]["cap"] == 1.25 and st["turn"]["sum"]["cnt"] == 0.0 and st["mon"]["yaw"]["cnt"] == 0.0
    assert (tw.ax[:, col("turn_") + col("yaw_")] == 0).all() and (tw.ax[:, col("pay_")] == 3.0).all()
    # the payload tier moves: its own evidence and the payload speed exam start again
    st["exams"]["flat"]["cap"] = st["peak"] = 6.0
    for name in ("random_rough", "obstacles", "payload"):
        st["exams"][name]["cap"] = 5.0
    st["exams"]["payload"].update(cnt=1234.0, good=1)
    tw.ax[:] = 3.0
    tw.ex_cnt[:] = 7.0
    tw.att[:] = True
    for _ in range(2):
        st["ptier"]["sum"].update(eps=100.0, falls=2.0, err=10.0, mag=100.0, up=70.0, rc=0.0)
        cs.cs_speed(env, none)
    assert cs.payload_tier(env) == 2 and (tw.ax[:, col("pay_")] == 0).all()
    assert st["exams"]["payload"]["cnt"] == 0.0 and st["exams"]["payload"]["good"] == 0
    assert (tw.ex_cnt[:, cs.PAYLOAD] == 0).all() and not tw.att[:, cs.PAYLOAD].any()
    assert (tw.ex_cnt[:, cs.ROUGH] == 7.0).all() and tw.att[:, cs.ROUGH].all()
    # the flat cap is below a hazard cap: the hazard cap comes down to it and its exam is empty again
    st["exams"]["flat"]["cap"] = 4.0
    st["exams"]["random_rough"].update(cnt=5000.0, eps=40.0, falls=3.0, good=1, bad=0)
    st["exams"]["random_rough"]["kind"][2] = 99.0
    cs.cs_speed(env, none)
    rough = st["exams"]["random_rough"]
    assert rough["cap"] == 4.0 and all(rough[k] == 0.0 for k in cs.EX_KEYS) and rough["kind"] == [0.0] * 6
    assert rough["good"] == 0 and rough["last"] == int(env.common_step_counter)
    assert (tw.ex_cnt[:, cs.ROUGH] == 0).all() and not tw.att[:, cs.ROUGH].any()
    _clear(env)


def test_top_row_run_up(env):
    """Review A15: three quarters of the top-row hazard dashes start one row back, heading into the top row, so they cross all
    of it at speed; they are not row exams and their terrain row is unchanged."""
    _clear(env)
    tw = env.command_manager.get_term("twist")
    terrain = env.scene.terrain
    terrain.terrain_levels[:] = 2
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    env.reset()
    hazard = terrain.terrain_types != tw.flat_col
    run = tw.no_exam
    assert (run <= (hazard & tw.is_dash_env)).all() and not (run & tw.row_exam).any()
    top = hazard & (terrain.terrain_levels == 2)
    assert cs.RUNUP_FRAC > cs.ROW19_SHARE + 0.2                               # the row-19 sample share it produces
    assert 0.6 < float(run[top & tw.is_dash_env].float().mean()) < 0.9
    ids = run.nonzero().flatten()
    assert ids.numel() > 20 and (terrain.terrain_levels[ids] == 2).all()
    start = terrain.terrain_origins[1, terrain.terrain_types[ids]]
    pos = env.scene["robot"].data.root_link_pos_w[ids]
    assert torch.allclose(pos[:, :2], start[:, :2], atol=0.8)                 # at the centre of the row below the top
    heading = env.scene["robot"].data.heading_w[ids]
    assert (heading.cos() > 0.99).all()                                       # heading +x: 12 m of row 1, then all of row 2
    rest = (top & ~run).nonzero().flatten()
    assert torch.allclose(terrain.env_origins[rest], terrain.terrain_origins[2, terrain.terrain_types[rest]])
    # ChatGPT, Round 49: once it has crossed the top row and left the grid, a run-up is ended as a time-out
    some = ids[:8]
    assert not cs.cs_exam_exit(env)[some].any()
    tw.col_now = tw.col_now.clone()
    tw.col_now[some] = -1
    tw.phys_time[some] = cs.RUNUP_EXIT_S
    assert cs.cs_exam_exit(env)[some].all() and not cs.cs_exam_exit(env)[rest].any()
    env.reset()                                                               # the next reset puts a run-up robot back
    back = ids[~tw.no_exam[ids] & (terrain.terrain_levels[ids] == 2)]
    assert back.numel() > 3
    assert torch.allclose(terrain.env_origins[back], terrain.terrain_origins[2, terrain.terrain_types[back]])
    _clear(env)


def test_real_robot_robot_contact_is_a_failure(env):
    """Review D3: legs driven at random hit each other; every such contact ends that episode at once as a FAILURE
    (not a time-out), and the speed-exam bookkeeping sees it as one."""
    _clear(env)
    torch.manual_seed(0)
    act = _zero(env)
    hits = 0
    for k in range(150):
        if k % 10 == 0:
            act = 3.0 * (2.0 * torch.rand_like(act) - 1.0)
            act[:, [3, 7, 11, 15]] = 0.0
        env.step(act)
        hit = env.termination_manager.get_term("cs_self_contact")
        if hit.any():
            hits += int(hit.sum())
            assert env.termination_manager.terminated[hit].all()
            assert not env.termination_manager.time_outs[hit].any()
            assert (env.episode_length_buf[hit] == 0).all()                   # reset in the same step
    assert hits > 10
    _clear(env)
