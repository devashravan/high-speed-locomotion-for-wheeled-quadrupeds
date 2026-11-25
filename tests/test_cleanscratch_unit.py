"""CleanScratch-1 (plans/CLEAN_SCRATCH_PLAN_FINAL.md): the pure schedule / exam / command functions and the resolved
configuration. The behaviour on a real env is in ``test_cleanscratch_runtime.py``."""
import importlib
import math

import numpy as np
import pytest
import torch

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-CleanScratch1"
BASE = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-MeasStab2"
T, F = True, False


def _cs():
    # the package also exports a FUNCTION called clean_scratch_env_cfg
    return importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")


# ------------------------------------------------------------------ schedules
def test_speed_ladder_and_stages():
    cs = _cs()
    assert [cs.speed_step(c) for c in (1.0, 4.25, 4.5, 5.8, 6.0, 8.9)] == [0.25, 0.25, 0.20, 0.20, 0.10, 0.10]
    assert [cs.stage_of(c) for c in (1.0, 1.75, 2.0, 4.25, 4.5, 5.9, 6.0, 7.4, 7.5, 9.0)] == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    cap, seen = cs.X_MIN, [cs.X_MIN]
    while cap < cs.X_MAX - 1e-6:
        cap = cs.next_cap(cap)
        seen.append(round(cap, 6))
    assert len(seen) - 1 == 14 + 8 + 30 and seen[-1] == 9.0                    # 52 promotions from 1 to 9 m/s
    assert all(any(abs(s - b) < 1e-6 for s in seen) for b in (2.0, 4.5, 6.0, 7.5, 9.0))
    assert cs.next_cap(5.9) == 6.0 and cs.next_cap(4.25) == 4.5 and cs.next_cap(9.0) == 9.0
    # one ladder for both directions (review A3): a demotion is the entry below, 6.0 -> 5.9 and not 5.8
    assert cs.LADDER == tuple(seen) and len(set(cs.LADDER)) == 53
    assert cs.prev_cap(6.0) == pytest.approx(5.9) and cs.prev_cap(4.5) == 4.25 and cs.prev_cap(4.7) == 4.5
    assert cs.prev_cap(1.0) == 1.0 and cs.prev_cap(9.0) == pytest.approx(8.9)
    assert all(cs.next_cap(cs.prev_cap(c)) == pytest.approx(c) for c in cs.LADDER[1:])


def test_stage_schedules():
    cs = _cs()
    assert [cs.push_scale(c) for c in (1.0, 2.0, 4.4, 4.5, 6.0, 9.0)] == [0.0, 0.25, 0.25, 0.25, 1.0, 1.0]
    assert abs(cs.push_scale(5.25) - 0.5) < 1e-9
    assert cs.dr_scale(1.0) == 0.25 and abs(cs.dr_scale(3.25) - 0.375) < 1e-9 and abs(cs.dr_scale(5.25) - 0.75) < 1e-9
    assert [cs.dash_frac_flat(c) for c in (1.0, 2.9, 3.0, 4.4, 4.5, 9.0)] == [0.5, 0.5, 0.65, 0.65, 0.75, 0.75]
    assert [cs.aim_frac(c) for c in (1.0, 4.4, 4.5, 5.2, 5.25, 9.0)] == [0.0, 0.0, 0.10, 0.10, 0.25, 0.25]
    assert [cs.free_frac(c) for c in (1.0, 2.9, 3.0, 4.5, 6.0, 9.0)] == [0.0, 0.0, 0.05, 0.10, 0.15, 0.15]
    assert [cs.extreme_frac(c) for c in (1.0, 2.9, 3.0, 5.9, 6.0, 9.0)] == [0.0, 0.0, 0.02, 0.02, 0.05, 0.05]


def test_terrain_follows_speed():
    cs = _cs()
    assert [cs.row_req(v) for v in (1, 2, 3, 4, 4.5, 5, 6, 9)] == [0, 4, 8, 11, 13, 15, 19, 19]
    # rows whose speed samples count: two rows below the requirement, and only rows 18-19 from 6 m/s
    assert [cs.sample_row(v) for v in (1, 2, 3, 4.5, 5.9, 6, 9)] == [0, 2, 6, 11, 17, 18, 18]
    assert cs.row_req(3.0, num_rows=3) == 1 and cs.sample_row(6.0, num_rows=3) == 1


def test_payload_tiers():
    cs = _cs()
    assert [cs.tier_allowed(c) for c in (1.0, 4.4, 4.5, 5.2, 5.25, 5.9, 6.0, 9.0)] == [0, 0, 1, 1, 2, 2, 3, 3]
    none = {"exact": 0.0, "uniform": 0.0, "sev": (0.0, 0.0)}
    assert cs.payload_plan(4.4, 3) == none and cs.payload_plan(9.0, 0) == none
    p1 = cs.payload_plan(4.5, 1)
    assert p1["exact"] == 0.0 and p1["uniform"] == pytest.approx(0.10) and p1["sev"] == (0.25, 0.50)   # 2.5-5 kg
    assert cs.payload_plan(5.5, 3) == cs.payload_plan(5.5, 2)                  # the stage caps the tier
    p2 = cs.payload_plan(5.5, 2)
    assert p2["exact"] == pytest.approx(0.01) and p2["uniform"] == pytest.approx(0.09) and p2["sev"][1] == 0.75
    assert cs.payload_plan(8.0, 1)["uniform"] == pytest.approx(0.15)           # an unearned tier stays light at S4
    p3 = cs.payload_plan(8.0, 3)
    assert p3["exact"] == pytest.approx(0.075) and p3["uniform"] == pytest.approx(0.075) and p3["sev"] == (0.50, 1.00)


# ------------------------------------------------------------------ command pieces
def test_onset_clock():
    cs = _cs()
    dt = 0.02
    since, zero = torch.tensor([-1.0, -1.0, 2.0, 2.0]), torch.tensor([10.0, 10.0, 0.0, 0.0])
    moving = torch.tensor([F, T, T, F])                       # stays standing, launches, keeps moving, gets a zero
    since, zero = cs.onset_update(since, zero, moving, dt)
    assert since.tolist() == pytest.approx([-1.0, 0.0, 2.02, 2.02]) and zero.tolist() == pytest.approx([10.02, 0, 0, dt])
    for _ in range(8):                                        # 0.18 s of zero command: jitter, the clock runs on
        since, zero = cs.onset_update(since, zero, moving, dt)
    assert since[3] > 2.0 and since[1] == pytest.approx(0.16)
    since, zero = cs.onset_update(since, zero, moving, dt)    # 0.20 s: a stop
    assert since[3] == -1.0
    since, zero = cs.onset_update(since, zero, torch.tensor([F, T, T, T]), dt)   # and a new onset
    assert since[3] == 0.0 and zero[3] == 0.0 and since[2] == pytest.approx(2.0 + 11 * dt)


def test_emitted_cap_yaw_limit_and_hysteresis():
    cs = _cs()
    caps = torch.tensor([6.0, 4.0, 2.0, 3.0])                 # flat, rough, obstacles, payload
    tile = torch.tensor([0, 1, 2, 2, 0, 2, 0, 2])
    is_loaded = torch.tensor([F, F, F, T, T, F, F, F])
    free = torch.tensor([F, F, F, F, F, T, F, F])
    chal = torch.tensor([F, F, F, F, F, F, T, T])
    cap = cs.emitted_cap(caps, tile, is_loaded, free, chal)
    assert cap.tolist() == [6.0, 4.0, 2.0, 2.0, 3.0, 6.0, 6.5, 2.0]            # a challenge: cap + 0.5, on flat only
    assert float(cs.emitted_cap(torch.tensor([8.8, 1, 1, 1.0]), torch.tensor([0]), torch.tensor([F]), torch.tensor([F]),
                                torch.tensor([T]))) == 9.0
    cmd = torch.tensor([[3.0, 4.0, 0.7], [1.0, 0.0, -0.3], [-6.0, 0.0, 0.0]])
    out = cs.clip_xy(cmd, torch.tensor([2.5, 2.5, 2.5]))
    assert torch.allclose(out, torch.tensor([[1.5, 2.0, 0.7], [1.0, 0.0, -0.3], [-2.5, 0.0, 0.0]]), atol=1e-6)
    assert cmd[0, 0] == 3.0                                    # the request is not modified in place
    lim = cs.yaw_limit(2.0, 2.0, torch.tensor([0.0, 0.5, 3.0, -6.0, 9.0]))
    assert lim.tolist() == pytest.approx([2.0, 2.0, 2 / 3, 1 / 3, 2 / 9])
    assert cs.yaw_limit(1.0, 4.0, torch.tensor([3.0, 6.0])).tolist() == pytest.approx([1.0, 2 / 3])
    cur, raw, timer = torch.tensor([0, 0, 2]), torch.tensor([2, 2, 2]), torch.zeros(3)
    cand = cur.clone()
    for k in range(14):                                        # 0.28 s on the new ground: no switch yet
        cur, cand, timer = cs.hysteresis(cur, cand, raw, timer, 0.02)
    assert cur.tolist() == [0, 0, 2] and cand.tolist() == [2, 2, 2]
    raw = torch.tensor([2, 0, 2])                              # env 1 went back: its timer restarts
    cur, cand, timer = cs.hysteresis(cur, cand, raw, timer, 0.02)
    assert cur.tolist() == [2, 0, 2] and timer.tolist() == [0.0, 0.0, 0.0]


def test_hysteresis_needs_one_constant_new_class():
    """Review A4: 0.3 s spent on ground that is not the current class, but alternating between two other classes
    (a robot running along a tile corner), is not 0.3 s on either of them."""
    cs = _cs()
    cur, cand, timer = torch.tensor([0]), torch.tensor([0]), torch.zeros(1)
    for k in range(40):                                        # 0.8 s: rough for 0.1 s, obstacles for 0.1 s, ...
        raw = torch.tensor([1 if (k // 5) % 2 == 0 else 2])
        cur, cand, timer = cs.hysteresis(cur, cand, raw, timer, 0.02)
        assert cur.item() == 0 and timer.item() <= 0.1 + 1e-6
    for k in range(15):                                        # then 0.3 s of obstacles without a break
        cur, cand, timer = cs.hysteresis(cur, cand, torch.tensor([2]), timer, 0.02)
    assert cur.item() == 2 and timer.item() == 0.0


def test_dash_speeds():
    cs = _cs()
    cap = torch.full((6,), 4.0)
    u = torch.tensor([0.1, 0.29, 0.5, 0.95, 0.95, 0.5])
    v = torch.tensor([0.0, 1.0, 1.0, 0.3, 0.3, 0.0])
    flat = torch.tensor([T, T, T, T, F, T])
    speed, chal = cs.dash_speed(cap, u, v, flat)
    assert speed.tolist() == pytest.approx([2.0, 3.6, 3.6, 4.5, 4.0 * (1 - 0.10 * 0.3), 4.0])     # near-cap: top 10 %
    assert chal.tolist() == [F, F, F, T, F, F]
    speed, chal = cs.dash_speed(torch.tensor([2.75, 8.8, 9.0]), torch.full((3,), 0.99), torch.zeros(3), torch.tensor([T, T, T]))
    assert chal.tolist() == [F, T, F] and speed.tolist() == pytest.approx([2.75, 9.0, 9.0])       # from 3 m/s; none at 9
    cap = torch.tensor([6.0, 6.0, 6.0, 6.0, 1.5, 1.0])
    u = torch.tensor([0.10, 0.30, 0.55, 0.90, 0.55, 0.30])
    s = cs.step_dash_speed(cap, u, torch.full((6,), 0.5))
    assert s.tolist() == pytest.approx([0.0, 0.55, 2.3, 4.8, 1.2, 0.55])       # stop, low, middle, top, (no middle), low
    low = cs.low_speed(torch.tensor([0.0, 0.29, 0.31, 0.64, 0.66, 0.99]), torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]))
    assert low.tolist() == pytest.approx([0.1, 0.3, 0.3, 0.6, 0.6, 1.0])


def test_push_directions():
    cs = _cs()
    yaw = torch.zeros(6)
    h = cs.push_heading(yaw, torch.tensor([0.1, 0.5, 0.82, 0.87, 0.95, 0.95]), torch.tensor([0.0, 0.0, 0.0, 0.0, 0.25, 0.5]))
    assert h.tolist() == pytest.approx([-math.pi / 2, math.pi / 2, 0.0, math.pi, math.pi / 2, math.pi])
    u = torch.rand(20000)
    h = cs.push_heading(torch.zeros(20000), u, torch.rand(20000))
    side = ((h + math.pi / 2).abs() < 1e-6) | ((h - math.pi / 2).abs() < 1e-6)
    assert 0.78 < float(side.float().mean()) < 0.83 and 0.04 < float((h == 0).float().mean()) < 0.06


# ------------------------------------------------------------------ exams
def _fill(ex, gate, cap, rel, fall, con=0.0, cmd=0.95, hi=0.3, r19=0.0, kinds=None, rc=0.0, x10=0.0):
    n = gate["cnt"]
    ex.update(cnt=n, eps=gate["eps"], mag=cmd * cap * n, err=rel * cmd * cap * n, hi=hi * n, r19=r19 * n,
              falls=fall * gate["eps"], con=con * gate["eps"], rc=rc, x10=x10 * n)
    if kinds is not None:
        ex["kind"] = [k * n for k in kinds]


def test_exam_two_windows_cooldown_demotion_and_hold():
    cs = _cs()
    g = cs.FLAT_GATE
    ex = cs.new_exam(4.25)
    ex["cnt"], ex["eps"] = g["cnt"] - 1, g["eps"]
    assert cs.exam_judge(ex, g, 1000, 9.0) == 0 and ex["closed"] == 0          # window not full: nothing judged
    _fill(ex, g, 4.25, 0.05, 0.0)
    assert cs.exam_judge(ex, g, 1000, 9.0) == 0 and ex["good"] == 1 and ex["cnt"] == 0.0 and ex["closed"] == 1
    _fill(ex, g, 4.25, 0.12, 0.0)                                              # between pass and fail: the count resets
    assert cs.exam_judge(ex, g, 1100, 9.0) == 0 and ex["good"] == 0 and ex["bad"] == 0
    for step in (1200, 1300):
        _fill(ex, g, ex["cap"], 0.05, 0.04)
        moved = cs.exam_judge(ex, g, step, 9.0)
    assert moved == 1 and ex["cap"] == pytest.approx(4.5) and ex["last"] == 1300
    for step in (1400, 1500):                                                  # two more passes inside the cooldown
        _fill(ex, g, 4.5, 0.05, 0.0)
        assert cs.exam_judge(ex, g, step, 9.0) == 0
    _fill(ex, g, 4.5, 0.05, 0.0)
    assert cs.exam_judge(ex, g, 1300 + cs.COOLDOWN_STEPS, 9.0, hold=True) == 0 and ex["cap"] == pytest.approx(4.5)
    _fill(ex, g, 4.5, 0.05, 0.0)                                               # the hold is lifted: it goes up at once
    assert cs.exam_judge(ex, g, 1300 + cs.COOLDOWN_STEPS + 1, 9.0) == 1 and ex["cap"] == pytest.approx(4.7)
    for k in range(2):                                                         # a hold never blocks a demotion
        _fill(ex, g, 4.7, 0.05, 0.2)
        moved = cs.exam_judge(ex, g, 5000 + k, 9.0, hold=True)
    assert moved == -1 and ex["cap"] == pytest.approx(4.5)
    low = cs.new_exam(1.0)
    for k in range(2):
        _fill(low, g, 1.0, 0.5, 0.5)
        assert cs.exam_judge(low, g, 100 + k, 9.0) == 0 and low["cap"] == 1.0  # never below the floor
    top = cs.new_exam(6.0)                                                     # down the same ladder it came up
    for k in range(2):
        _fill(top, g, 6.0, 0.05, 0.2)
        moved = cs.exam_judge(top, g, 100 + k, 9.0)
    assert moved == -1 and top["cap"] == pytest.approx(5.9)


def test_robot_contact_blocks_every_promotion():
    """Review A1: perfect tracking, no fall, ONE attempt ended by robot-robot contact: no promotion, of anything."""
    cs = _cs()
    for gate, cap in ((cs.FLAT_GATE, 4.25), (cs.HAZ_GATE, 3.0)):
        for rc, want in ((0.0, 1), (1.0, 0)):
            ex = cs.new_exam(cap)
            for k in range(2):
                _fill(ex, gate, cap, 0.02, 0.0, rc=rc)
                moved = cs.exam_judge(ex, gate, 100 + k, 9.0)
            assert moved == want and ex["m"]["robot_contact"] == rc and ex["rc"] == 0.0
    n = cs.TURN_GATE["cnt"]
    for rc, want in ((0.0, 1), (1.0, 0)):
        w = cs.new_window("a_lat", 2.0, cs.TURN_KEYS)
        y = cs.new_window("cap", 1.0, cs.YAW_KEYS)
        t = cs.new_window("tier", 1.0, cs.PTIER_KEYS)
        for k in range(2):
            w["sum"].update(cnt=n, eps=100.0, werr=0.05 * n, wmag=0.5 * n, xerr=0.05 * n, xmag=n, pos=0.5 * n,
                            hi=0.4 * n, falls=0.0, roll=2.0 * n, rc=rc)
            y["sum"].update(cnt=20000.0, eps=100.0, err=0.05 * 20000, pos=0.5 * 20000, falls=0.0, rc=rc)
            t["sum"].update(eps=100.0, falls=0.0, err=5.0, mag=100.0, up=80.0, rc=rc)
            moved = (cs.turn_judge(w, 100 + k), cs.yaw_judge(y, 100 + k), cs.tier_judge(t, 100 + k, allowed=3))
        assert moved == (want, want, want)
    assert cs.FLAT_GATE["p_con"] == cs.HAZ_GATE["p_con"] == 0.05               # and at most 5 % leg-ground attempts
    ex = cs.new_exam(4.25)
    for k in range(2):
        _fill(ex, cs.FLAT_GATE, 4.25, 0.02, 0.0, con=0.06)
        assert cs.exam_judge(ex, cs.FLAT_GATE, 100 + k, 9.0) == 0


def test_forced_reduction_and_exact_load_evidence():
    """Review A17: a cap changed from outside its own exam starts from an empty window. A16: the full-envelope payload
    cap needs samples from the exact 10 kg corner loads."""
    cs = _cs()
    g = cs.HAZ_GATE
    ex = cs.new_exam(5.0)
    _fill(ex, g, 5.0, 0.2, 0.08, kinds=[0.4, 0.3, 0, 0, 0.3, 0])
    assert cs.exam_judge(ex, g, 100, 9.0, kinds=(0, 1, 4)) == 0 and ex["good"] == 1
    _fill(ex, g, 5.0, 0.2, 0.08)                               # half a window more, then the flat cap falls below it
    ex["cnt"] = g["cnt"] / 2
    ex["cap"] = 4.5
    cs.reset_exam(ex, 777)
    assert all(ex[k] == 0.0 for k in cs.EX_KEYS) and ex["kind"] == [0.0] * 6
    assert (ex["good"], ex["bad"], ex["last"], ex["cap"]) == (0, 0, 777, 4.5)
    w = cs.new_window("a_lat", 3.0, cs.TURN_KEYS)
    w["sum"]["cnt"], w["good"] = 500.0, 1
    cs.reset_window(w)
    assert w["sum"]["cnt"] == 0.0 and w["good"] == 0 and w["a_lat"] == 3.0
    for share, want in ((0.10, 0), (0.25, 1)):
        ex = cs.new_exam(6.5)
        for k in range(2):
            _fill(ex, g, 6.5, 0.2, 0.08, x10=share)
            moved = cs.exam_judge(ex, g, 100 + k, 9.0, need_exact=True)
        assert moved == want and ex["m"]["exact_share"] == pytest.approx(share)


def test_exam_evidence_rules():
    cs = _cs()
    h = cs.HAZ_GATE
    kinds = (0, 1, 4)                                                          # the obstacle class's three tile kinds

    def run(cap=3.0, ceiling=9.0, need_r19=False, **kw):
        ex = cs.new_exam(cap)
        for k in range(2):
            _fill(ex, h, cap, 0.2, 0.08, **{"con": 0.04, **kw})
            moved = cs.exam_judge(ex, h, 100 + k, ceiling, kinds=kinds, need_r19=need_r19)
        return moved, ex

    good = [0.4, 0.3, 0, 0, 0.3, 0]
    assert run(kinds=good)[0] == 1
    assert run(kinds=[0.5, 0.35, 0, 0, 0.15, 0])[0] == 0                       # steps gave only 15 % of the samples
    assert run(kinds=good, cmd=0.93)[0] == 0                                   # commands sat at the bottom of the band
    assert run(kinds=good, hi=0.1)[0] == 0                                     # too few samples near the cap itself
    assert run(kinds=good, con=0.06)[0] == 0 and run(kinds=good, con=0.25)[0] == -1   # leg-ground contact: hold, demote
    assert run(cap=6.5, kinds=good, need_r19=True, r19=0.4)[0] == 0            # above 6 m/s: half must be on row 19
    assert run(cap=6.5, kinds=good, need_r19=True, r19=0.6)[0] == 1
    moved, ex = run(cap=3.9, ceiling=4.0, kinds=good)
    assert moved == 1 and ex["cap"] == pytest.approx(4.0)                      # stops at the flat cap
    ex = cs.new_exam(3.0)                                                      # the dead band: 30 % error neither way
    for k in range(3):
        _fill(ex, h, 3.0, 0.30, 0.08, kinds=good)
        assert cs.exam_judge(ex, h, 100 + k, 9.0, kinds=kinds) == 0
    assert ex["cap"] == 3.0 and ex["m"]["rel"] == pytest.approx(0.30)


def test_episode_sums_count_attempts():
    cs = _cs()
    z = torch.zeros(4, 4)
    cnt = z.clone()
    cnt[0, 0] = 100.0                                          # env 0: flat attempt, settled, survived
    cnt[1, 0], cnt[1, 2] = 50.0, 20.0                          # env 1: flat then obstacles, fell on obstacles
    att = torch.zeros(4, 4, dtype=torch.bool)
    att[0, 0] = att[1, 0] = att[1, 2] = True
    att[2, 1] = True                                           # env 2: near-cap on rough, fell before settling
    con = z.clone()
    con[1, 2] = 3.0
    con[3, 1] = 5.0                                            # env 3: slow on rough (no attempt), touched and fell
    fell = torch.tensor([F, T, T, T])
    end = torch.tensor([0, 2, 1, 1])
    rc = torch.tensor([F, F, F, F])
    s, use = cs.episode_sums(cnt * 0.1, cnt * 2.0, cnt, cnt * 0.3, cnt * 0.0, cnt * 0.0, con, att, fell, rc, end)
    keys = cs.EX_KEYS
    assert s.shape == (4, len(keys)) == (4, 14)
    row = lambda k: dict(zip(keys, s[k].tolist()))             # noqa: E731
    # flat: env 0 only. Env 1 tracked well on flat, went onto obstacles and fell there: its flat samples are no
    # evidence of flat competence (review A2), it is dropped from flat and logged as a transition failure
    assert row(0) == pytest.approx({"err": 10.0, "mag": 200.0, "cnt": 100.0, "hi": 30.0, "r19": 0.0, "x10": 0.0,
                                    "eps": 1.0, "falls": 0.0, "con": 0.0, "rc": 0.0, "xfail": 1.0, "xcharge": 0.0,
                                    "hq": 1.0, "hf": 0.0})
    # rough: env 2 fell before its first settled sample (review A9): one attempt, one fall, no samples
    assert row(1) == pytest.approx({"err": 0.0, "mag": 0.0, "cnt": 0.0, "hi": 0.0, "r19": 0.0, "x10": 0.0,
                                    "eps": 1.0, "falls": 1.0, "con": 0.0, "rc": 0.0, "xfail": 0.0, "xcharge": 0.0,
                                    "hq": 1.0, "hf": 1.0})
    r2 = row(2)                                                # obstacles: env 1's attempt, its fall, its contact
    assert (r2["eps"], r2["falls"], r2["con"], r2["cnt"], r2["xfail"]) == (1.0, 1.0, 1.0, 20.0, 0.0)
    assert s[3].abs().sum() == 0
    assert use.tolist() == [[T, F, F, F], [F, F, T, F], [F, T, F, F], [F, F, F, F]]


def test_failure_on_entering_a_hazard_is_never_lost():
    """Review A2, the exact case: a near-cap flat attempt, the robot enters a hazard column and falls. Nothing may
    count it as a clean flat attempt. If the hazard attempt was flagged (the command update does so in the step of the
    class switch), the fall is the hazard class's. If there is NO hazard attempt, the failure is charged to the flat
    attempt as a failed attempt: it may not vanish from every exam (ChatGPT's Round 49 safeguard)."""
    cs = _cs()
    z = torch.zeros(2, 4)
    cnt = z.clone()
    cnt[:, 0] = 80.0
    att = torch.zeros(2, 4, dtype=torch.bool)
    att[:, 0] = True
    att[1, 2] = True                                           # env 1: the hazard attempt was flagged
    fell, rc, end = torch.tensor([T, T]), torch.tensor([F, T]), torch.tensor([2, 2])
    s, use = cs.episode_sums(cnt * 0.1, cnt, cnt, z, z, z, z, att, fell, rc, end)
    d = lambda k: dict(zip(cs.EX_KEYS, s[k].tolist()))         # noqa: E731
    assert d(0)["cnt"] == 0.0 and not use[:, 0].any()          # neither robot gives a flat sample
    assert d(0)["eps"] == 1.0 and d(0)["falls"] == 1.0         # env 0: no hazard attempt, so it is a FAILED flat attempt
    assert d(0)["xfail"] == 2.0 and d(0)["xcharge"] == 1.0 and d(0)["rc"] == 0.0
    assert d(2)["eps"] == 1.0 and d(2)["falls"] == 1.0 and d(2)["rc"] == 1.0   # env 1: ended by robot-robot contact
    total_falls = sum(d(k)["falls"] for k in range(4))
    assert total_falls == 2.0                                  # two failed episodes, two failures in the exams
    # a robot-robot contact with no attempt on its own class blocks the class it is charged to
    s2, _ = cs.episode_sums(cnt[:1], cnt[:1], cnt[:1], z[:1], z[:1], z[:1], z[:1], att[:1], fell[:1], torch.tensor([T]), end[:1])
    assert s2[0, cs.EX_KEYS.index("rc")] == 1.0
    # hard-row attempts are a subset: only env 1's hazard attempt was on a qualifying row
    hard = torch.zeros(2, 4, dtype=torch.bool)
    hard[1, 2] = True
    s3, _ = cs.episode_sums(cnt * 0.1, cnt, cnt, z, z, z, z, att, fell, rc, end, hard)
    assert s3[:, cs.EX_KEYS.index("hq")].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert s3[:, cs.EX_KEYS.index("hf")].tolist() == [0.0, 0.0, 1.0, 0.0]
    # the same two robots, had they stayed on flat and fallen there: two flat attempts, two flat falls
    s, _ = cs.episode_sums(cnt * 0.1, cnt, cnt, z, z, z, z, att, fell, rc, torch.tensor([0, 0]))
    assert s[0, cs.EX_KEYS.index("eps")] == 2.0 and s[0, cs.EX_KEYS.index("falls")] == 2.0


def test_turn_and_yaw_attempts_count_early_failures():
    """Review A10: an attempt from the first step of the command; a failure up to TURN_FAIL_S after it is the exam's."""
    cs = _cs()
    #                    early-fall  settled-ok  fell-2s-after  fell-20s-after  no-attempt  contact-early
    att = torch.tensor([T, T, T, T, F, T])
    fell = torch.tensor([T, F, T, T, T, T])
    rc = torch.tensor([F, F, F, F, F, T])
    ago = torch.tensor([0.0, 0.0, 2.0, 20.0, 100.0, 0.02])
    assert cs.side_exam_counts(att, fell, rc, ago) == (5.0, 3.0, 1.0)
    assert cs.TURN_FAIL_S == 3.0


def test_row_verdict():
    cs = _cs()
    #                 pass  slowish slow  sideways contact fell-after fell-in stalled idle  not-exam  top
    exam = torch.tensor([T, T, T, T, T, T, T, T, T, F, T])
    done = torch.tensor([T, T, T, T, T, T, F, F, F, T, T])
    valid = torch.tensor([T, T, T, F, T, T, F, F, F, T, T])
    ratio = torch.tensor([0.95, 0.6, 0.3, 0.95, 0.95, 0.95, 0.0, 0.0, 0.0, 0.95, 0.95])
    clean = torch.tensor([T, T, T, T, F, T, T, T, T, T, T])
    fell = torch.tensor([F, F, F, F, F, T, T, F, F, F, F])
    lacking = torch.tensor([F, F, F, F, F, F, F, T, F, F, F])
    level = torch.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 19])
    oob = torch.zeros(11, dtype=torch.bool)
    up, down = cs.row_verdict(exam, done, valid, ratio, clean, fell, oob, lacking, level, top=19)
    assert up.tolist() == [T, F, F, F, F, F, F, F, F, F, F]
    assert down.tolist() == [F, F, T, F, F, F, T, T, F, F, F]
    # review A7 / A21: a perfect run that then left the world, left by the wrong edge (not valid), or touched down
    # with a leg after the exit (not clean) is not promoted, and none of them is demoted for it
    one = lambda v: torch.tensor([v])                          # noqa: E731
    args = dict(exam=one(T), done=one(T), ratio=one(0.97), lacking=one(F), level=one(5), top=19)
    assert cs.row_verdict(valid=one(T), clean=one(T), fell=one(F), oob=one(F), **args)[0].item() is True
    for kw in (dict(valid=one(T), clean=one(T), fell=one(F), oob=one(T)),
               dict(valid=one(F), clean=one(T), fell=one(F), oob=one(F)),
               dict(valid=one(T), clean=one(F), fell=one(F), oob=one(F)),
               dict(valid=one(T), clean=one(T), fell=one(T), oob=one(F))):
        up, down = cs.row_verdict(**kw, **args)
        assert not up.item() and not down.item()


def test_turn_yaw_tier_and_monitor_judges():
    cs = _cs()

    def turn(**kw):
        w = cs.new_window("a_lat", 2.0, cs.TURN_KEYS)
        base = {"yaw_mae": 0.08, "yaw_cmd": 0.5, "x_rel": 0.10, "fall": 0.02, "left": 0.5, "hi": 0.4}
        base.update(kw)
        for k in range(2):
            n = cs.TURN_GATE["cnt"]
            w["sum"].update(cnt=n, eps=100.0, werr=base["yaw_mae"] * n, wmag=base["yaw_cmd"] * n, xerr=base["x_rel"] * n,
                            xmag=n, pos=base["left"] * n, hi=base["hi"] * n, falls=base["fall"] * 100.0, roll=2.0 * n)
            moved = cs.turn_judge(w, 100 + k)
        return moved, w

    assert turn()[0] == 1 and turn()[1]["a_lat"] == 2.5
    assert turn(x_rel=0.2)[0] == 0                             # passed by slowing down: no
    assert turn(left=0.9)[0] == 0                              # one direction only: no
    assert turn(hi=0.2)[0] == 0                                # shown only near 3 m/s: no
    assert turn(yaw_mae=0.12)[0] == 1 and turn(yaw_mae=0.14)[0] == 0           # the bar is max(0.10, 25 % of 0.5)
    assert turn(yaw_mae=0.30)[0] == 0 and turn(fall=0.2)[1]["a_lat"] == 2.0    # at the floor: nothing to take away
    w = cs.new_window("cap", 1.0, cs.YAW_KEYS)
    for k in range(2):
        w["sum"].update(cnt=20000.0, eps=100.0, err=0.14 * 20000, pos=0.5 * 20000, falls=3.0)
        moved = cs.yaw_judge(w, 100 + k)
    assert moved == 1 and w["cap"] == 1.25 and w["m"]["mae"] == pytest.approx(0.14)
    t = cs.new_window("tier", 1.0, cs.PTIER_KEYS)
    for k in range(2):
        t["sum"].update(eps=100.0, falls=8.0, err=20.0, mag=100.0, up=55.0)
        moved = cs.tier_judge(t, 100 + k, allowed=1)
    assert moved == 0 and t["tier"] == 1.0                     # earned, but the stage does not allow tier 2 yet
    t["sum"].update(eps=100.0, falls=8.0, err=20.0, mag=100.0, up=55.0)
    assert cs.tier_judge(t, 5000, allowed=3) == 1 and t["tier"] == 2.0
    for k in range(3):                                         # survival 85 %: never promoted, never demoted
        t["sum"].update(eps=100.0, falls=15.0, err=20.0, mag=100.0, up=55.0)
        assert cs.tier_judge(t, 9000 + k, allowed=3) == 0
    for k in range(3):                                         # review A6: earned on the light half of the tier: no
        t["sum"].update(eps=100.0, falls=2.0, err=10.0, mag=100.0, up=45.0)
        assert cs.tier_judge(t, 20000 + k, allowed=3) == 0 and t["m"]["up_share"] == pytest.approx(0.45)
    # and the loads are drawn so that the evidence exists: more than half of them near the top of each tier
    u = torch.linspace(0.0, 1.0, 201)
    for tier, plan_cap in ((1, 4.5), (2, 5.5)):
        lo, hi = cs.payload_plan(plan_cap, tier)["sev"]
        sev = torch.tensor([cs.tier_severity(lo, hi, float(x)) for x in u])
        assert lo - 1e-9 <= float(sev.min()) and float(sev.max()) == pytest.approx(hi)
        assert float((sev >= cs.TIER_UP[tier]).float().mean()) > 0.5
    m = cs.new_monitor()

    def window(mae):
        m["err"], m["cnt"] = mae * cs.MON_CNT, cs.MON_CNT
        return cs.monitor_judge(m, 0.10)

    assert not window(0.30) and not window(0.30) and not window(0.30)          # never met: it cannot regress
    assert not window(0.08) and m["ref"] == pytest.approx(0.08)
    assert not window(0.09) and m["ref"] == pytest.approx(0.09)                # reference = the last passing window
    assert not window(0.105)                                                   # above the threshold but < 1.2 x 0.09
    assert not window(0.12) and window(0.12)                                   # two windows in a row: regressed
    assert not window(0.09)                                                    # recovered


def test_speed_holds():
    cs = _cs()
    st = {"exams": {k: cs.new_exam(c) for k, c in zip(cs.CLASSES, (3.0, 2.0, 2.0, 1.0))},
          "mon": {k: cs.new_monitor() for k in cs.MONITORS}, "rows": {"random_rough": 3.9, "obstacles": 4.0},
          "cover": {"random_rough": 0.9, "obstacles": 0.9}}
    hold = cs.speed_holds(st, 20)                              # next hazard cap 2.25 needs row 5, i.e. a mean of >= 4
    assert hold == {"random_rough": "terrain_row", "obstacles": "", "payload": "", "flat": ""}
    st["cover"]["obstacles"] = 0.7
    assert cs.speed_holds(st, 20)["obstacles"] == "row_coverage"
    st["exams"]["flat"]["cap"] = 3.5                           # next flat cap 3.75 > 2.0 + 1.5
    assert cs.speed_holds(st, 20)["flat"] == "hazard_lag"
    st["exams"]["flat"]["cap"] = 3.25                          # next flat cap 3.5 = 2.0 + 1.5: allowed
    assert cs.speed_holds(st, 20)["flat"] == ""
    st["mon"]["lat"]["worse"] = 2
    assert cs.speed_holds(st, 20)["flat"] == "regress_lat"


def test_transition_tracker():
    cs = _cs()
    tr = cs.Transitions(2, "cpu")
    on = torch.tensor([T, T])
    dt = 0.02
    assert not tr.update(on, torch.tensor([2.0, 4.0]), torch.tensor([0.0, 4.0]), dt).any()     # first command: a step up
    for k in range(100):                                       # env 0 rises to 2.3 then settles at 2.0; env 1 holds 4
        v0 = min(2.3, 0.1 * k) if k < 40 else 2.0
        tr.update(on, torch.tensor([2.0, 4.0]), torch.tensor([v0, 4.0]), dt)
    assert tr.peak[0] == pytest.approx(0.3) and tr.settle[0] == pytest.approx(41 * dt, abs=0.03)
    brake = tr.update(on, torch.tensor([2.0, 1.0]), torch.tensor([2.0, 4.0]), dt)              # env 1: 4 -> 1 m/s
    assert brake.tolist() == [F, T]
    for k in range(50):
        tr.update(on, torch.tensor([2.0, 1.0]), torch.tensor([2.0, max(0.8, 4.0 - 0.2 * k)]), dt)
    tr.update(torch.tensor([F, F]), torch.zeros(2), torch.zeros(2), dt)                        # episodes end: flush
    out = tr.stats()
    assert out["step_up_overshoot"] == pytest.approx(0.15) and out["step_down_undershoot"] == pytest.approx(0.2)
    assert out["unsettled_frac"] == pytest.approx(1 / 3) and abs(out["steady_signed_err"]) < 0.1


def test_gates_and_linear_tracking():
    cs = _cs()
    cmd = torch.tensor([8.0, 8.0, 8.0, 3.2, -6.0, 6.0, 0.0])
    vx = torch.tensor([0.0, 2.75, 6.0, 5.0, -6.0, -6.0, 5.0])
    assert cs.gate_value(cmd, vx).tolist() == pytest.approx([0.0, 0.5, 1.0, 0.4, 1.0, 0.0, 0.0])
    r = cs.x_lin_value(torch.tensor([1.0, 1.0, 6.0, 6.0, 0.0, 0.5]), torch.tensor([0.0, 0.8, 3.0, 6.0, 0.0, 3.0]))
    assert r.tolist() == pytest.approx([0.5, 0.9, 0.5, 1.0, 1.0, 0.0])         # x 1.5: 0.75 at command 1, speed 0


def test_braking_slip_is_free_while_slowing_down_and_dip_cost_numbers():
    cs = _cs()
    #                             cruise  slightly-fast  commanded-slow-down  stop-from-speed  reverse
    cmd = torch.tensor([6.0, 6.0, 2.0, 0.0, -1.0])
    vx = torch.tensor([5.8, 6.4, 6.0, 4.0, -1.0])
    assert cs.brake_free(cmd, vx).tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
    # review A19: the launch-dip cost is 0 up to 4 deg nose-down, ((deg - 4) / 5)^2 above, clipped at 2 before squaring
    deg = torch.tensor([-10.0, 0.0, 4.0, 9.0, 11.5, 14.0, 40.0])
    assert cs.dip_cost(torch.deg2rad(deg)).tolist() == pytest.approx([0.0, 0.0, 0.0, 1.0, 2.25, 4.0, 4.0], abs=1e-4)
    assert (cs.DIP_WINDOW_S, cs.DIP_MIN_CMD, cs.W_DIP) == (3.0, 0.5, 0.5)


def test_wheel_order_and_running_mean():
    """Review A20: the spacing terms index the wheels as FL, RL, FR, RR (pairs 0-1 and 2-3 are the SAME side), and the
    fore-aft running mean restarts when a robot stops locomoting or is reset."""
    cs = _cs()
    a20a = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20a_env_cfg")
    a16b = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm16b_env_cfg")
    want = ("FL_wheel_collision", "RL_wheel_collision", "FR_wheel_collision", "RR_wheel_collision")
    assert a20a.WHEELS == a16b.WHEELS == want and cs._wheel_ids is a20a._wheel_ids
    # a robot at the origin facing +x: FL (+0.27, +0.25), RL (-0.27, +0.25), FR (+0.27, -0.25), RR (-0.27, -0.25)
    pos = torch.tensor([[[0.27, 0.25, 0.0], [-0.27, 0.25, 0.0], [0.27, -0.25, 0.0], [-0.27, -0.25, 0.0]]])
    fa, tr = cs.spacing_b(pos, torch.zeros(1, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert fa.tolist() == [pytest.approx([0.54, 0.54])] and tr.tolist() == [pytest.approx([0.5, 0.5])]
    rm = cs.RunningMean(2, 1, 3, "cpu")
    on = torch.tensor([T, T])
    for v in (1.0, 2.0, 3.0):
        mean, ready = rm.update(torch.full((2, 1), v), on)
    assert ready.tolist() == [T, T] and mean[:, 0].tolist() == pytest.approx([2.0, 2.0])
    mean, ready = rm.update(torch.full((2, 1), 9.0), torch.tensor([T, F]))     # robot 1 stops (or is reset)
    assert ready.tolist() == [T, F]
    for v in (5.0, 5.0):
        mean, ready = rm.update(torch.full((2, 1), v), on)
    assert ready.tolist() == [T, F]                            # two samples since its restart: not a full window yet
    mean, ready = rm.update(torch.full((2, 1), 5.0), on)
    assert ready.tolist() == [T, T] and mean[1, 0] == pytest.approx(5.0)       # nothing of the old run is left in it


def test_bumps_and_potholes_tile():
    from xterra_loco.mjlab.terrains.potholes import tile_heights
    rng = np.random.default_rng(0)
    h = tile_heights((24.0, 24.0), 0.10, 0.10, rng, 0.8, 0.12, 3.0)
    assert h.shape == (241, 241) and -0.10 - 1e-9 <= h.min() <= -0.05
    assert 0.07 <= h.max() <= 0.10 + 1e-9 and (h > 0.01).mean() > 0.1 and (h < -0.01).mean() > 0.02
    mid = h[106:135, 106:135]                                  # inside the 3 m platform: flat
    assert np.abs(mid).max() == 0.0
    easy = tile_heights((24.0, 24.0), 0.10, 0.02, np.random.default_rng(1), 0.8, 0.12, 3.0)
    assert easy.max() <= 0.02 + 1e-9 and easy.min() >= -0.02 - 1e-9


# ------------------------------------------------------------------ resolved configuration
def test_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as g2
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as br
    from xterra_loco.mjlab.terrains.bars import BoxBarsTerrainCfg
    from xterra_loco.mjlab.terrains.potholes import HfBumpsPotholesTerrainCfg
    cs = _cs()
    cfg, base = load_env_cfg(TASK), load_env_cfg(BASE)
    # ---- rewards: exactly the table, nothing rides in
    want = cs.expected_rewards({k: v.weight for k, v in base.rewards.items()})
    want.update({"cs_fore_aft": -0.1, "cs_track": -0.03, "cs_joint_pos": -0.1, "directional_progress": 0.75})
    got = {k: v.weight for k, v in cfg.rewards.items()}
    assert got.keys() == want.keys() and all(got[k] == pytest.approx(want[k]) for k in want)
    for name in cs.REMOVED:
        assert name in base.rewards and name not in cfg.rewards
    R = cfg.rewards
    assert (R["track_lin_vel_x"].weight, R["track_lin_vel_y"].weight, R["track_ang_vel_z"].weight) == (1.5, 1.5, 1.5)
    assert (R["track_lin_vel_y_lin"].weight, R["track_ang_vel_z_lin"].weight, R["track_avg_lin_vel_xy"].weight) == (1, 1, 0.5)
    px, py, pw = R["track_lin_vel_x"].params, R["track_lin_vel_y"].params, R["track_ang_vel_z"].params
    assert (px["k"], px["std_min"], px["std_max"]) == (0.12, 0.40, 1.0)          # stage-1 kernel (Round 51) and (py["std_min"], py["std_max"]) == (0.18, 0.18)
    assert (pw["k"], pw["std_min"], pw["std_max"]) == (0.25, 0.15, 0.35)
    assert R["track_lin_vel_x_lin"].func is cs.cs_track_x_lin and R["track_lin_vel_x_lin"].params == {}
    assert R["track_lin_vel_y_lin"].params["scale"] == 0.75 and R["track_ang_vel_z_lin"].params["scale"] == 1.0
    assert all(t.params.get("loaded_vx_slack", 0.0) == 0.0 for t in R.values())
    p = R["directional_progress"].params
    assert R["directional_progress"].weight == 0.75 and p["max_progress_rate"] == 9.0 and p["cmd_cap_factor"] == 1.0
    relaxed = {k: t.params["_relax"] for k, t in R.items() if t.func is cs.cs_speed_relaxed}
    assert relaxed == {"lin_vel_z": 0.9, "ang_vel_xy": 0.8, "flat_orientation": 0.5, "base_height": 0.9,
                       "action_rate": 0.8, "smoothness": 0.8}
    assert not any(t.func is br.speed_relaxed for t in R.values())             # no command-only relaxation is left
    assert R["energy_eff"].func is cs.cs_energy and R["energy_eff"].params["_relax"] == 1.0
    assert R["soft_landing"].func is g2.soft_landing and R["soft_landing"].weight == -0.0005
    assert not any(k.startswith("_") for k in R["soft_landing"].params)
    assert R["limb_contact"].weight == -4 and R["limb_contact"].params["cap"] == 2.0
    for name in cs.NEW_REWARDS:
        assert R[name].params == {}
    # ---- resolved parameters, written out here and not derived from the module (review A30)
    table = {"track_lin_vel_x": 1.5, "track_lin_vel_y": 1.5, "track_ang_vel_z": 1.5, "track_lin_vel_x_lin": 1.5,
             "track_lin_vel_y_lin": 1.0, "track_ang_vel_z_lin": 1.0, "track_avg_lin_vel_xy": 0.5,
             "directional_progress": 0.75, "touchdown_rim_match": -0.25, "joint_deviation_hip": -0.05,
             "soft_landing": -0.0005, "limb_contact": -4.0, "a16b_wheel_margin": -0.5, "cs_stand_height": -1.0,
             "cs_stand_pose": -0.5, "cs_dip": -0.5, "cs_fore_aft": -0.1, "cs_min_gap": -1.0, "cs_track": -0.03,
             "cs_joint_pos": -0.1}
    assert {k: R[k].weight for k in table} == pytest.approx(table)
    for gone in ("stance_retraction", "wheel_air_dwell", "wheel_contact_cycles", "wheel_clearance",
                 "wheel_clearance_fore_aft", "stand_still", "joint_pos_penalty"):
        assert gone not in R
    # every reward reads the command the actor observes; nothing reads the lineage's separate target term
    used = {(n, k): v for n, t in R.items() for k, v in t.params.items() if k in ("command_name", "_cmd")}
    pose = {("flat_orientation", "command_name"), ("base_height", "command_name")}       # the body-pose command
    assert {k for k, v in used.items() if v == "base_pose"} == pose
    assert len(used) > 15 and all(v == "twist" for k, v in used.items() if k not in pose), used
    assert not any(v == "twist_target" for t in R.values() for v in t.params.values() if isinstance(v, str))
    # the only launch term is cs_dip; no imitation / anchor / launch term of the old lineage rides in
    assert [n for n in R if any(w in n for w in ("launch", "nose", "dip", "anchor", "imitat"))] == ["cs_dip"]
    # braking slip is not charged during a commanded slow-down (review C7); the command-keyed gate stays 3.0 - 3.5
    wb = R["wheel_brake"]
    assert wb.func is cs.cs_unless_braking and wb.params["_outer"].endswith("speed_rewards.wheel_brake_abs_spin")
    assert (wb.params["command_name"], wb.params["v0"], wb.params["v1"]) == ("twist", 3.0, 3.5)
    assert (R["touchdown_rim_match"].params["v0"], R["touchdown_rim_match"].params["v1"]) == (3.0, 3.5)
    # zero-command motion (review C8): the wheel-speed part IS configured in the lineage and was unbounded there
    # (-0.005 x 4 x 45^2 = -40 per second right after a stop command from speed); here it saturates at 5 rad/s
    nc, nc0 = R["no_command_motion"], base.rewards["no_command_motion"]
    assert nc0.params["wheel_asset_cfg"].joint_names == (".*_wheel_joint",) and "max_wheel_vel" not in nc0.params
    assert nc.weight == -0.005 and nc.params["wheel_asset_cfg"].joint_names == (".*_wheel_joint",)
    assert nc.params["max_wheel_vel"] == 5.0 and abs(nc.weight) * 4 * nc.params["max_wheel_vel"] ** 2 == 0.5
    assert "max_lin_vel" not in nc.params and "max_ang_vel" not in nc.params   # the base part is mild: left as it is
    grf = R["ground_reaction_force_moving"].params
    assert (grf["reference_force"], grf["max_excess"]) == (250, 150)
    # the base env is untouched by the edits above
    assert base.rewards["directional_progress"].weight == 1 and base.rewards["track_lin_vel_x"].params["std_max"] == 1.8
    assert base.rewards["energy_eff"].func is br.speed_relaxed and base.events["reset_base"].func is not cs.cs_reset
    assert base.observations["actor"].history_length == 6 and cfg.observations["actor"].history_length == 12
    # ---- terrain: six tile kinds in three classes
    gen = cfg.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == ["obstacles", "bars", "bumps_potholes", "flat", "steps", "random_rough"]
    assert gen.num_cols == 6 and gen.curriculum and gen.num_rows == 20 and tuple(gen.size) == (24.0, 24.0)
    assert {k: v.proportion for k, v in gen.sub_terrains.items()} == cs.TILES and sum(cs.TILES.values()) == pytest.approx(1.0)
    S = gen.sub_terrains
    assert S["obstacles"].obstacle_height_range == (0.02, 0.10) and S["random_rough"].scale_with_difficulty is True
    assert type(S["bars"]) is BoxBarsTerrainCfg and S["bars"].bar_height_range == (0.02, 0.10)
    assert S["bars"].bar_depth_range == (0.05, 0.10) and S["steps"].bar_depth_range == (1.0, 2.5)
    assert type(S["bumps_potholes"]) is HfBumpsPotholesTerrainCfg and S["bumps_potholes"].height_range == (0.02, 0.10)
    assert cfg.scene.terrain.max_init_terrain_level == 0
    assert {cs.TILE_CLASS[k] for k in ("bars", "steps", "obstacles")} == {cs.OBSTACLES}
    # ---- commands: observed = target
    tw = cfg.commands["twist"]
    assert type(tw) is cs.ScratchCommandCfg
    assert tw.ranges.lin_vel_x == (-1.0, 1.0) and tw.ranges.lin_vel_y == (-0.5, 0.5) and tw.ranges.ang_vel_z == (-1.0, 1.0)
    assert (tw.rel_standing_envs, tw.rel_heading_envs, tw.rel_forward_envs, tw.rel_atcap_envs, tw.rel_axis_only_envs,
            tw.rel_lowspeed_envs) == (0.10, 0.30, 0.20, 0.25, 0.15, 0.20)
    assert tw.atcap_band_frac == pytest.approx(0.10) and tw.lowspeed_range == (0.1, 1.0)
    assert tw.terrain_target_caps == {} and tw.terrain_speed_caps == {} and tw.turn_accel_budget == 0.0
    assert tw.dash_profile_probs == () and tw.dash_cruise_frac == 0.0 and tw.rel_sprint_envs == 0.0
    assert tw.straight_above_vx == 3.0 and tw.resampling_time_range == (4.5, 4.5) and tw.init_velocity_prob == 0.0
    assert tw.dash_frac_by_terrain["flat"] == 0.5 and all(tw.dash_frac_by_terrain[k] == pytest.approx(0.55)
                                                          for k in cs.HAZARD_TILES)
    # ---- curriculum, terminations, events
    assert list(cfg.curriculum) == ["cs_speed", "cs_terrain_levels", "cs_stats"]
    assert set(cfg.terminations) == set(base.terminations) | {"cs_probe", "cs_self_contact", "cs_exam_exit"}
    order = list(cfg.terminations)
    assert order.index("cs_probe") < order.index("cs_self_contact") < order.index("cs_exam_exit")
    assert not cfg.terminations["cs_self_contact"].time_out and cfg.terminations["cs_exam_exit"].time_out
    assert cfg.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(70.0))
    ev = cfg.events
    assert tuple(ev) == cs.EVENT_ORDER
    assert ev["reset_base"].func is cs.cs_reset and set(ev["reset_base"].params) == {"pose_range", "velocity_range"}
    for name in ("base_inertia", "leg_motor_law", "payload_full_cases", "payload_ps_uniform", "yaw_moment",
                 "foot_friction", "encoder_bias", "reset_robot_joints"):
        assert ev[name].func is base.events[name].func, name                   # the validated event functions
    assert ev["push_force"].func is cs.StagedPush and issubclass(cs.StagedPush, base.events["push_force"].func)
    bi = ev["base_inertia"].params
    assert bi["corner_frac"] == 0.0 and bi["alpha_range"] == (0.0, 0.0) and bi["zero_frac"] == 0.2
    assert ev["leg_motor_law"].params["measured_frac"] == 1.0 and ev["leg_motor_law"].params["exact_frac"] == 0.25
    assert ev["payload_full_cases"].params["frac"] == 0.0 and ev["payload_ps_uniform"].params["frac"] == 0.0
    assert ev["payload_ps_uniform"].params["mass_range"] == (10.0, 10.0)       # no 10-12 kg overload
    pp = ev["push_force"].params
    assert pp["force_magnitude"] == (0.0, 0.0) and pp["duration_s"] == (0.1, 0.1) and pp["cooldown_s"] == (5.0, 10.0)
    assert pp["exclude_attr"] == "_cs_no_push" and ev["yaw_moment"].params["exclude_attr"] == "_cs_no_yaw"
    assert cfg.episode_length_s == base.episode_length_s == 30.0 and cfg.decimation == 4
    assert set(cs.ROBOT_GROUPS) | {cs.GROUND_GROUP} == set(R["limb_contact"].params["sensor_names"])
    # ---- runner
    rl = load_rl_cfg(TASK)
    a = rl.algorithm
    assert rl.experiment_name == "mjlab/dhav1w_cleanscratch1" and rl.seed == 42 and rl.num_steps_per_env == 48
    assert rl.max_iterations == 1500 and rl.save_interval == 50
    assert rl.actor.distribution_cfg["init_std"] == 1.0 and rl.actor.distribution_cfg["std_range"] == (0.05, 1.0)
    assert rl.actor.mirror is True and tuple(rl.actor.hidden_dims) == (512, 256, 128) and rl.actor.wheel_ff == {"half_track": 0.1976, "radius": 0.086, "scale": 5.0, "ramp_updates": 1}
    assert (a.learning_rate, a.schedule, a.desired_kl, a.entropy_coef, a.clip_param) == (1e-3, "adaptive", 0.01, 0.005, 0.2)
    assert (a.gamma, a.lam, a.num_learning_epochs, a.num_mini_batches, a.max_grad_norm) == (0.99, 0.95, 5, 8, 1.0)
    assert a.actor_freeze_updates == 0 and a.anchor_lambda == 0.0 and a.anchor_mask_key is None
    assert a.launch_bc_teacher is None and a.anchor2_mask_key is None and a.max_learning_rate is None
    assert (a.stand_bc_mask_key, a.stand_bc_learning_rate, a.stand_bc_lambda, a.stand_bc_min_samples) \
        == ("stand_mask", 1e-4, 1.0, 64)
    # review A31: the standing imitation takes 1 epoch x 8 mini-batches = 8 small steps per update
    assert a.stand_bc_epochs == 1 and a.stand_bc_epochs * a.num_mini_batches == 8
    assert (a.value_loss_coef, a.use_clipped_value_loss) == (1.0, True)
    assert tuple(rl.critic.hidden_dims) == (512, 256, 128)


def test_play_cfg_is_the_plain_base_on_the_same_terrain():
    from mjlab.tasks.registry import load_env_cfg
    cs = _cs()
    cfg = load_env_cfg(TASK, play=True)
    assert type(cfg.commands["twist"]) is not cs.ScratchCommandCfg and "cs_probe" not in cfg.terminations
    assert list(cfg.scene.terrain.terrain_generator.sub_terrains) == list(cs.TILES)
    assert cfg.observations["actor"].history_length == 12


def test_stand_reference_layout():
    cs = _cs()
    a = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20a_env_cfg")
    assert len(cs.STAND_SAG) == len(a.LEG_JOINTS) == 12
    sag = dict(zip(a.LEG_JOINTS, cs.STAND_SAG))
    assert sag["FL_hip_joint"] == -sag["FR_hip_joint"] and sag["RL_hip_joint"] == -sag["RR_hip_joint"]   # mirror pair
    assert sag["FL_calf_joint"] == sag["FR_calf_joint"] == -0.186 and sag["RL_calf_joint"] == sag["RR_calf_joint"]
    assert sag["FL_thigh_joint"] == sag["FR_thigh_joint"] and sag["RL_thigh_joint"] == sag["RR_thigh_joint"]


def test_round51_reward_schedule():
    """Round 51: spacing / posture eased to x0.2 at 1 m/s and fully back at 3 m/s; the wider forward kernel and the
    larger progress weight fade from 2 to 4.5 m/s; nothing protecting the wheel gap is eased."""
    cs = _cs()
    assert [cs.spacing_mult(c) for c in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 9.0)] == pytest.approx([0.2, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0])
    want = {1.0: (0.40, 0.75), 2.0: (0.40, 0.75), 2.5: (0.35, 0.65), 3.0: (0.30, 0.55), 3.5: (0.25, 0.45),
            4.0: (0.20, 0.35), 4.5: (0.15, 0.25), 9.0: (0.15, 0.25)}
    for c, (sig, prog) in want.items():
        assert cs.tracking_relief(c) == pytest.approx((sig, prog))
    assert set(cs.RAMPED) == {"cs_fore_aft", "cs_track", "cs_joint_pos"}           # cs_min_gap / margin never eased
    # at full weight, a held track scores better than the passive splay measured in the failed pilot (0.50 m)
    assert float(cs.track_cost(torch.tensor([[0.395, 0.395]]))) == 0.0 < float(cs.track_cost(torch.tensor([[0.395, 0.50]])))


def test_round56_yaw_boost_switch(monkeypatch):
    """The yaw-linear boost is off in the lineage (no env var) and x3 for |wz| >= 0.1 when XT_CS_YAW_BOOST=3."""
    from mjlab.tasks.registry import load_env_cfg
    cs = _cs()
    assert cs.YAW_BOOST == 1.0
    assert load_env_cfg(TASK).rewards["track_ang_vel_z_lin"].func is not cs.cs_yaw_boosted
    f = cs.yaw_boost_factor(torch.tensor([0.0, 0.05, -0.099, 0.1, -0.8, 2.0]), 3.0)
    assert f.tolist() == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]
    monkeypatch.setenv("XT_CS_YAW_BOOST", "3.0")
    mod = importlib.reload(cs)
    try:
        t = mod.clean_scratch_env_cfg(play=False).rewards["track_ang_vel_z_lin"]
        assert t.func is mod.cs_yaw_boosted and t.params["_boost"] == 3.0 and t.weight == 1.0
        assert "." in t.params["_inner"]
    finally:
        monkeypatch.delenv("XT_CS_YAW_BOOST")
        importlib.reload(cs)


def test_round58_turning_aid_pure_functions():
    """Phase continuity, sign, bounds and the schedule of the turning aid; the Jacobian reproduces wheel offsets."""
    cs = _cs()
    x, inv = cs.leg_geometry()
    assert x.tolist() == pytest.approx([0.2291, 0.2291, -0.3077, -0.3077], abs=2e-3)
    dt = 0.0005
    t = torch.arange(0.0, 2.0, dt)
    n = len(t)
    for w in (0.8, -0.8, 1.0):
        dy, dz, unload = cs.aid_offsets(t, torch.zeros(n, dtype=torch.long), torch.full((n,), w), x, 0.025, True)
        assert float(dy.abs().max()) <= cs.AID_DY + 1e-9 and float(dz.max()) <= 0.025 + 1e-9 and float(dz.min()) >= 0
        assert float((dy[1:] - dy[:-1]).abs().max()) < 0.002        # no jump at any phase change (continuous)
        assert float((dz[1:] - dz[:-1]).abs().max()) < 0.001
        # every moment exactly one diagonal is unloading, and the diagonals are FL+RR / FR+RL
        assert bool((unload.sum(dim=1) == 2).all()) and bool((unload[:, 0] == unload[:, 3]).all())
        # supporting wheels slide against the rotation: dy/dt = -w x (where not clipped)
        sup = ~unload[:-1, 0] & ~unload[1:, 0] & (dy[:-1, 0].abs() < cs.AID_DY - 1e-4) & (dy[1:, 0].abs() < cs.AID_DY - 1e-4)
        rate = (dy[1:, 0] - dy[:-1, 0])[sup] / dt
        assert float((rate + w * x[0]).abs().max()) < 1e-3
    dy0, dz0, _ = cs.aid_offsets(t, torch.zeros(n, dtype=torch.long), torch.zeros(n), x, 0.025, False)
    assert float(dy0.abs().max()) == 0.0                     # no lateral part when switched off
    assert [cs.aid_alpha(u) for u in (0, 30, 55, 80, 120)] == pytest.approx([1.0, 1.0, 0.5, 0.0, 0.0])
    dq = cs.aid_joint_offsets(torch.tensor([[0.0, 0.0, 0.0, 0.0]]), torch.tensor([[0.025, 0.0, 0.0, 0.0]]), inv)
    assert dq.shape == (1, 12) and float(dq[0, 3:].abs().max()) == 0.0 and float(dq[0, 0].abs()) < 1e-6
    assert dq[0, 1] > 0.05 and dq[0, 2] < -0.1                # 25 mm lift of FL: thigh +0.071, calf -0.162
    assert cs.AID_FILTER_K == pytest.approx(1.0 - math.exp(-0.02 / 0.04), abs=1e-5)


def test_round58_aid_off_is_the_unchanged_env():
    from mjlab.tasks.registry import load_env_cfg
    cs = _cs()
    assert cs.AID_ON is False
    cfg = load_env_cfg(TASK)
    assert all(type(cfg.actions[f"Pos_{leg}"]) is not cs.AidedJointPositionActionCfg for leg in cs.AID_LEGS)


def test_round59_single_wheel_stepping():
    """One wheel lifted at a time in the order FL, RR, FR, RL; lifts and lateral offsets continuous and bounded; the
    body shift points from the COM toward the triangle of the three supporting wheels."""
    cs = _cs()
    x, _ = cs.leg_geometry()
    y = cs._AID_GEOM["y"]
    dt = 0.001
    t = torch.arange(0.0, 3.2, dt)
    n = len(t)
    com = torch.zeros(n, 2)
    dx, dy, dz, lifted = cs.step_offsets(t, torch.full((n,), 0.8), x, y, com, 0.04, 0.02)
    assert bool((lifted.sum(dim=1) <= 1).all())                  # never two wheels in the air
    first = [int(lifted[i].nonzero()[0]) for i in (int(0.2 / dt), int(0.6 / dt), int(1.0 / dt), int(1.4 / dt))]
    assert first == [0, 3, 1, 2]                                 # FL, RR, FR, RL
    assert float(dz.max()) == pytest.approx(0.04, abs=1e-4) and float(dz.min()) >= 0.0
    assert float(dy.abs().max()) <= cs.AID_DY + 0.02 + 1e-6
    for arr in (dx, dy, dz):
        assert float((arr[1:] - arr[:-1]).abs().max()) < 0.003   # continuous
    mid = int(0.2 / dt)                                          # FL lifted: body moves toward FR, RL, RR (-y, -x)
    assert float(dx[mid, 1]) > 0.0 and float(dy[mid, 1]) > -cs.AID_DY - 0.02   # wheels move opposite to the body
