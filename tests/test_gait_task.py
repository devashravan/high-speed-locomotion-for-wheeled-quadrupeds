"""Phase4-Gait (design review Nov): the measured-law controls, the gait tracker, the gates, the
standing-launch term and the task wiring. Unit tests on fake envs; the real env is in test_gait_env_runtime.py."""
import math
import types as T

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_gait_env_cfg as G


def test_measured_controls_change_only_the_motor_law():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_fast_env_cfg as F
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_stab_env_cfg as S
    for base, ref in (("fast", F._fast_env_cfg(False, F.FAST_STAGES["V65"])), ("stab2", S._stab2_env_cfg(False))):
        cfg = G._meas_env_cfg(False, base)
        assert cfg.events["leg_motor_law"].params["measured_frac"] == 1.0
        assert ref.events["leg_motor_law"].params["measured_frac"] == 0.5
        assert cfg.events["leg_motor_law"].params["exact_frac"] == ref.events["leg_motor_law"].params["exact_frac"]
        assert list(cfg.rewards) == list(ref.rewards) and list(cfg.events) == list(ref.events)
        assert {k: v.weight for k, v in cfg.rewards.items()} == {k: v.weight for k, v in ref.rewards.items()}
        assert cfg.commands["twist"].dash_range == (5.5, 6.5)
    names = [s for s, _e, _r in G.phase4_meas_tasks()]
    assert names == ["MeasFast", "MeasStab2", "MeasFastV70"]
    v70 = G._meas_env_cfg(False, "fast70")
    assert v70.commands["twist"].dash_range == (6.0, 7.0) and v70.events["leg_motor_law"].params["measured_frac"] == 1.0
    play = G._meas_env_cfg(True, "fast")                               # play runs the nominal measured motor
    assert play.events["leg_motor_law"].params["measured_frac"] == 1.0
    assert play.events["leg_motor_law"].params["exact_frac"] == 1.0
    rl = G.phase4_meas_tasks()[0][2]()
    a = rl.algorithm
    assert rl.max_iterations == 175 and rl.save_interval == 25 and rl.num_steps_per_env == 48
    assert a.actor_freeze_updates == 25 and a.schedule == "fixed"
    assert a.learning_rate == 1e-5 and a.estimator_learning_rate == 1e-5 and a.anchor_lambda == 0.0


# ----------------------------------------------------------------------------- gait tracker (pure, no sim)
DT = 0.005          # physics substep in the tests
H = 4               # substeps per control step
SWEEP = 2.16        # the axle moves back at this speed relative to the hip while loaded [m/s]


def _run(tracker, contact_fn, x_fn=None, *, steps, load_n=150.0, n=1, weight=None, seg=None, stats=False,
         collect=None):
    """Drive the tracker for ``steps`` control steps. ``contact_fn(i) -> [4] bool`` and ``x_fn(i) -> [4]`` (axle
    ahead of the hip) per substep ``i``. ``seg`` = (sprint mask [n], commanded speed [n]) for ``begin_step``."""
    out = None
    for s in range(steps):
        if seg is not None:
            tracker.begin_step(seg[0], seg[1], H * DT)
        c = torch.stack([torch.as_tensor(contact_fn(s * H + k), dtype=torch.bool) for k in range(H)], dim=1)   # [4, H]
        x = torch.stack([torch.as_tensor(x_fn(s * H + k) if x_fn else [0.16] * 4, dtype=torch.float32)
                         for k in range(H)], dim=1)
        c, x = c.unsqueeze(0).expand(n, 4, H), x.unsqueeze(0).expand(n, 4, H)
        out = tracker.advance(c, c.float() * load_n, x, DT, weight)
        if collect is not None:
            collect.append({k: v.clone() for k, v in out.items()})
        if stats:
            tracker.accumulate(torch.ones(n), torch.full((n,), 6.0))
    return out


def _gait(stance=0.125, stride=0.300, lags=(0.0, 0.150, 0.150, 0.0), x_td=0.16, loaded=None):
    """Periodic gait: wheel w touches down ``lags[w]`` into the stride and is loaded for ``stance`` (or on the
    stance substeps listed in ``loaded``); the axle starts ``x_td`` ahead of the hip and sweeps back at SWEEP.
    Returns (contact_fn, x_fn). Wheel order FL, FR, RL, RR."""
    ns, nt = round(stance / DT), round(stride / DT)
    nl = [round(g / DT) for g in lags]

    def phase(i, w):
        return (i - nl[w]) % nt if i >= nl[w] else -1

    def cfn(i):
        return [0 <= phase(i, w) < ns and (loaded is None or phase(i, w) in loaded) for w in range(4)]

    def xfn(i):
        return [x_td - SWEEP * max(phase(i, w), 0) * DT if 0 <= phase(i, w) < ns else x_td for w in range(4)]
    return cfn, xfn


def test_tracker_scores_the_target_trot_fully():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, *_gait(), steps=75)                            # 1.5 s = 5 strides
    for k in gr.SCORES:
        assert float(out[k]) > 0.97, (k, float(out[k]))
    for k in gr.PENALTIES:
        assert float(out[k]) == 0, (k, float(out[k]))
    # the raw events behind it: 125 ms loaded, 300 ms apart, landing 16 cm ahead, leaving ~10 cm behind
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.125), atol=1e-4)
    assert torch.allclose(tr.ev["period"], torch.full((1, 4), 0.300), atol=1e-4)
    assert torch.allclose(tr.ev["x_td"], torch.full((1, 4), 0.16), atol=1e-4)
    assert torch.allclose(tr.ev["stroke"], torch.full((1, 4), SWEEP * 24 * DT), atol=1e-4)


def test_tracker_gives_short_taps_nothing():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    # 10 ms loaded, 60 ms in the air: real strides, but a 10 ms run is not a touchdown
    out = _run(tr, *_gait(stance=0.010, stride=0.070, lags=(0.0, 0.035, 0.035, 0.0)), steps=60)
    for k in gr.SCORES:
        assert float(out[k]) == 0, (k, float(out[k]))
    assert float(out["bounce"]) == 0                              # 60 ms in the air is a real swing, not a bounce
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.010), atol=1e-4)
    assert float(out["overdue"]) > 0.9                            # design review: the wheel stays overdue
    assert not bool(tr.td_last.any())


def test_tracker_taps_bridged_into_one_stance_earn_no_stance_credit():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    taps = {0, 1, 5, 6, 10, 11, 15, 16, 20, 21}                   # 10 ms taps 15 ms apart inside a 125 ms "stance"
    out = _run(tr, *_gait(loaded=taps), steps=75)
    assert float(out["stance"]) == 0 and float(out["place"]) == 0  # design review: taps must not earn 125 ms of credit
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.010), atol=1e-4)      # the longest continuous run
    assert torch.allclose(tr.ev["loaded"], torch.full((1, 4), 0.050), atol=1e-4)   # all loaded samples of the stride
    assert float(tr.bounce_total.sum()) > 0                       # each 15 ms gap is a bounce
    assert float(out["overdue"]) > 0.9


def test_tracker_support_run_rules():
    """The stance of a stride is its longest continuous support run: at most ONE bridged single-substep gap, no
    credit up to 20 ms, full credit from 60 ms; placement and stroke are that run's end points."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    tr = gr.GaitTracker(1, "cpu", spec)
    # 40 ms, a 10 ms bounce, 40 ms, a 10 ms bounce, 25 ms: the best run is 40 ms -> half credit
    out = _run(tr, *_gait(loaded=set(range(0, 8)) | set(range(10, 18)) | set(range(20, 25))), steps=75)
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.040), atol=1e-4)
    assert torch.allclose(tr.ev["loaded"], torch.full((1, 4), 0.105), atol=1e-4)
    assert abs(float(out["place"]) - 0.5) < 0.01                  # lands 16 cm ahead (1.0) x half credit
    assert abs(float(out["stance"]) - 0.5 * (1 - (0.125 - 0.040) / 0.125)) < 0.01
    assert torch.allclose(tr.ev["stroke"], torch.full((1, 4), SWEEP * 7 * DT), atol=1e-4)   # of that run only
    tr = gr.GaitTracker(1, "cpu", spec)
    # one 5 ms dropout inside 65 ms: bridged, a 60 ms run -> full credit
    out = _run(tr, *_gait(loaded=set(range(0, 6)) | set(range(7, 13))), steps=75)
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.060), atol=1e-4) and float(out["place"]) > 0.97
    assert bool(tr.valid_last.all())
    tr = gr.GaitTracker(1, "cpu", spec)
    # two dropouts: the second starts a new run, the best run is 20 + 20 = 40 ms
    out = _run(tr, *_gait(loaded=set(range(0, 4)) | set(range(5, 9)) | set(range(10, 14))), steps=75)
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.040), atol=1e-4) and not bool(tr.valid_last.any())


def test_tracker_touchdown_needs_more_than_20_ms_and_weighs_timing_by_its_own_run():
    """design review: exactly 20 ms is not a touchdown (it would clear "overdue" for nothing); the timing terms are
    scaled by the run that gave the touchdown its time stamp, the stance terms by the longest run."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    tr = gr.GaitTracker(1, "cpu", spec)
    out = _run(tr, *_gait(loaded={0, 1, 2, 3}), steps=75)         # 20 ms
    assert not bool(tr.td_last.any()) and float(out["overdue"]) > 0.9
    assert all(float(out[k]) == 0 for k in gr.SCORES)
    tr = gr.GaitTracker(1, "cpu", spec)
    out = _run(tr, *_gait(loaded={0, 1, 2, 3, 4}), steps=75)      # 25 ms: a touchdown, worth (25 - 20) / 40
    assert bool(tr.td_last.all()) and float(out["overdue"]) == 0
    assert abs(float(out["place"]) - 0.125) < 1e-3 and abs(float(out["sync"]) - 0.125) < 1e-3
    tr = gr.GaitTracker(1, "cpu", spec)
    # a 25 ms run gives the touchdown, a 10 ms bounce, then a 60 ms run: full stance credit from the second run
    # (it starts 7 samples into the sweep), an eighth of the timing credit
    out = _run(tr, *_gait(loaded={0, 1, 2, 3, 4} | set(range(7, 19))), steps=75)
    assert torch.allclose(tr.ev["dur"], torch.full((1, 4), 0.060), atol=1e-4)
    x0 = 0.16 - SWEEP * 7 * DT
    assert abs(float(out["place"]) - (x0 - (spec.td_ahead_m - spec.td_scale_m)) / spec.td_scale_m) < 1e-3
    assert abs(float(out["sync"]) - 0.125) < 1e-3 and abs(float(out["alt"]) - 0.125) < 1e-3


def test_tracker_flight_needs_confirmed_support():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, lambda i: [(i % 9) == 0] * 4, steps=45)        # a 5 ms tap every 45 ms
    assert float(out["flight"]) == 1.0                            # design review: a lone sample does not end the flight
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, lambda i: [(i % 9) < 2] * 4, steps=45)         # 10 ms of support every 45 ms: 35 ms flights
    assert float(out["flight"]) == 0


def test_tracker_bounces_chatter_and_rolling():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    # 5 ms taps every 20 ms: 15 ms in the air is a bounce (10 ms <= gap < 40 ms), and it never becomes a stride
    out = _run(tr, lambda i: [(i % 4) == 0] * 4, steps=40)
    assert float(out["bounce"]) == 4.0                            # one per wheel in the last control step
    assert float(out["overdue"]) > 0.9 and all(float(out[k]) == 0 for k in gr.SCORES)
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, lambda i: [(i % 2) == 0] * 4, steps=40)        # loaded every other substep: 5 ms gaps = chatter
    assert float(out["bounce"]) == 0 and float(tr.chatter_total.sum()) > 0
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, lambda i: [True] * 4, steps=40)                # pure rolling, never lifting
    assert float(out["overdue"]) > 0.9 and float(out["stance"]) == 0 and float(out["bounce"]) == 0


def test_tracker_touchdown_placement_and_stroke():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    tr = gr.GaitTracker(1, "cpu", spec)
    # every wheel lands 6 cm ahead of the hip and sweeps back; the axle is read on the touchdown SUBSTEP
    out = _run(tr, *_gait(lags=(0.105,) * 4, x_td=0.06), steps=75)
    exp = (0.06 - (spec.td_ahead_m - spec.td_scale_m)) / spec.td_scale_m
    assert abs(float(out["place"]) - exp) < 1e-4
    assert float(out["stroke"]) > 0.97                            # 26 cm, ending behind the hip
    tr = gr.GaitTracker(1, "cpu", spec)
    out = _run(tr, *_gait(lags=(0.105,) * 4, x_td=0.30), steps=75)  # same stroke, but it ends AHEAD of the hip
    assert float(out["stroke"]) == 0 and float(out["place"]) > 0.97


def test_tracker_pair_timing_uses_the_actual_touchdowns():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, *_gait(lags=(0.0,) * 4), steps=75)             # all four in step (pronk)
    assert float(out["sync"]) > 0.97 and float(out["alt"]) < 0.03
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, *_gait(lags=(0.0, 0.150, 0.150, 0.075)), steps=75)   # RR lands 75 ms after its partner FL
    assert 0.4 < float(out["sync"]) < 0.7                         # FL, RR ~0.08 each; FR, RL 1.0
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    out = _run(tr, *_gait(stride=0.400, lags=(0.0, 0.200, 0.200, 0.0)), steps=100)   # a slower trot, still alternating
    assert float(out["sync"]) > 0.97 and float(out["alt"]) < 0.6 and float(out["period"]) < 0.7


def test_tracker_pair_timing_is_symmetric_for_short_strides():
    """design review: FL lands for 25 ms, its partner RR 55 ms later. FL's stride is over before RR's touchdown
    counts, so FL waits until its timing window has closed: both get the same credit for the same pair."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    tr = gr.GaitTracker(1, "cpu", spec)
    _run(tr, *_gait(stance=0.025, lags=(0.0, 0.150, 0.150, 0.055)), steps=75)
    exp = (1 - (0.055 - spec.sync_tol_s) / spec.sync_scale_s) * 0.125       # 55 ms apart, a 25 ms run
    assert abs(float(tr.q["sync"][0, 0]) - exp) < 1e-3 and abs(float(tr.q["sync"][0, 3]) - exp) < 1e-3
    assert abs(float(tr.q["sync"][0, 1]) - 0.125) < 1e-3          # FR and RL land together


def test_tracker_flight_load_and_reset():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    tr = gr.GaitTracker(2, "cpu", spec)
    out = _run(tr, lambda i: [i < 8] * 4, steps=5, n=2)           # in the air from 40 ms on
    # flight excess is accumulated per substep, one substep behind (a loaded sample is support only once a
    # second one confirms it): 40, 45, 50, 55 ms of flight are accounted in the last control step
    assert abs(float(out["flight"][0]) - (0.0 + 0.125 + 0.25 + 0.375) / 4) < 1e-5
    tr.reset(torch.tensor([1]))
    assert float(tr.flight_run[1]) == 0 and float(tr.flight_run[0]) > 0 and not bool(tr.in_stride[1].any())
    tr = gr.GaitTracker(2, "cpu", spec)
    w = torch.tensor([spec.weight_n, 1.25 * spec.weight_n])       # the second robot is a quarter heavier
    out = _run(tr, lambda i: [True] * 4, steps=1, load_n=700.0, n=2, weight=w)
    assert abs(float(out["load"][0]) - 4 * (700.0 / spec.weight_n - spec.load_cap_bw)) < 1e-4       # 3.11 weights
    assert abs(float(out["load"][1]) - 4 * (560.0 / spec.weight_n - spec.load_cap_bw)) < 1e-4       # 2.49 of ITS weights
    out = _run(tr, lambda i: [True] * 4, steps=1, load_n=400.0, n=2, weight=w)
    assert float(out["load"].abs().sum()) == 0                    # 1.78 / 1.42 weights: under the cap, never negative


def test_tracker_command_clock_and_wheel_history():
    """design review-r45. The wheel history is wiped before the next samples whenever the command is new (episode
    reset, commanded speed 0.3 m/s away) or the sprint mask flips (the robot left or entered the flat column).
    Only a NEW COMMAND restarts the command clock that opens the launch window and the overdue grace."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    step = H * DT
    tr = gr.GaitTracker(2, "cpu", spec)
    on, cmd = torch.tensor([True, True]), torch.tensor([6.0, 6.0])
    out = _run(tr, *_gait(), steps=75, n=2, seg=(on, cmd))
    assert float(out["stance"][0]) > 0.97 and float(tr.cmd_t[0]) > 1.4
    tr.begin_step(on, torch.tensor([6.4, 6.1]), step)             # robot 0 is retargeted, robot 1 is not (0.1 m/s)
    assert float(tr.q["stance"][0].sum()) == 0 and float(tr.q["stance"][1].sum()) > 3.9
    assert float(tr.out["stance"][0]) == 0 and float(tr.out["stance"][1]) > 0.97
    assert not bool(tr.in_stride[0].any()) and torch.all(tr.since_td[0] == 10.0)
    assert float(tr.cmd_t[0]) == 0 and float(tr.cmd_t[1]) > 1.4
    tr.begin_step(torch.tensor([True, False]), torch.tensor([6.4, 6.1]), step)    # robot 1 leaves the flat column
    assert float(tr.q["stance"][1].sum()) == 0 and float(tr.hist_t[1]) == 0
    assert float(tr.cmd_t[1]) > 1.4                               # ... its command clock runs on
    tr.begin_step(torch.tensor([True, True]), torch.tensor([6.4, 6.1]), step)     # ... and comes back
    assert float(tr.hist_t[1]) == 0 and float(tr.cmd_t[1]) > 1.4
    # no second launch window and no second grace for it; but a wheel cannot be more overdue than its history is old
    out = _run(tr, lambda i: [True] * 4, steps=10, n=2, seg=(torch.tensor([True, True]), torch.tensor([6.4, 6.1])))
    assert float(out["overdue"][1]) == 0 and abs(float(tr.hist_t[1]) - 0.2) < 1e-4
    out = _run(tr, lambda i: [True] * 4, steps=20, n=2, seg=(torch.tensor([True, True]), torch.tensor([6.4, 6.1])))
    assert float(out["overdue"][1]) == 1.0
    tr.reset(torch.tensor([0]))                                   # an episode reset is a new command
    tr.begin_step(torch.tensor([True, True]), torch.tensor([6.4, 6.1]), step)
    assert float(tr.cmd_t[0]) == 0 and float(tr.cmd_t[1]) > 2.0


def test_tracker_bonus_gate_launch_window():
    """The stride bonus is gated by tracking, except in the first ``launch_pay_s`` after a new command, where it
    ramps in with the forward speed (0 at 1.0 m/s, full at 2.5 m/s; design review) and still fades above the target."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    step = H * DT
    n = 6
    tr = gr.GaitTracker(n, "cpu", spec)
    mask = torch.tensor([True, True, True, True, True, False])
    cmd = torch.full((n,), 6.0)
    tr.begin_step(mask, cmd, step)
    speed = torch.tensor([0.5, 1.75, 3.0, 6.6, 6.0, 3.0])
    track = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    g = tr.bonus_gate(track, speed, cmd)
    # standing: nothing; 1.75 m/s: half; 3 m/s: full; 0.6 m/s too fast: nothing; tracking: full; no sprint: nothing
    assert torch.allclose(g, torch.tensor([0.0, 0.5, 1.0, 0.0, 1.0, 0.0]), atol=1e-5)
    for _ in range(round(spec.launch_pay_s / step)):
        tr.begin_step(mask, cmd, step)
    g = tr.bonus_gate(track, speed, cmd)                          # the window is over: tracking only
    assert torch.allclose(g, torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), atol=1e-5)
    assert abs(float(tr.bonus_gate(torch.full((n,), 0.4), speed, cmd)[2]) - 0.4) < 1e-6


def _mean_last(rows, key, steps):
    return float(torch.stack([r[key] for r in rows[-steps:]]).mean())


def test_tracker_dense_support_and_sweep():
    """Dense terms (design review): every supporting substep of a stride is paid in proportion to how
    long the support has lasted without a break (full at 125 ms, fading to nothing at 250 ms), and the rearward
    axle travel made in that substep is paid with the same factor; both fade out between 1.5 and 2 robot weights.
    Normalised so that the target trot earns 1."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    spec = gr.GaitSpec()
    rows = []
    _run(gr.GaitTracker(1, "cpu", spec), *_gait(), steps=90, collect=rows)
    assert 0.95 < _mean_last(rows, "support", 15) < 1.10 and 0.95 < _mean_last(rows, "sweep", 15) < 1.10
    rows = []                                                     # the skitter: 30 ms of support, 4.9 times a second
    _run(gr.GaitTracker(1, "cpu", spec), *_gait(stance=0.030, stride=0.205, lags=(0.0, 0.100, 0.100, 0.0)),
         steps=123, collect=rows)
    assert 0.05 < _mean_last(rows, "support", 41) < 0.13 and 0.05 < _mean_last(rows, "sweep", 41) < 0.13
    rows = []                                                     # twice the support: about four times the pay
    _run(gr.GaitTracker(1, "cpu", spec), *_gait(stance=0.060, stride=0.205, lags=(0.0, 0.100, 0.100, 0.0)),
         steps=123, collect=rows)
    assert 0.30 < _mean_last(rows, "support", 41) < 0.42
    rows = []                                                     # rolling, never lifting: no stride, no pay
    _run(gr.GaitTracker(1, "cpu", spec), lambda i: [True] * 4, steps=60, collect=rows)
    assert _mean_last(rows, "support", 30) == 0 and _mean_last(rows, "sweep", 30) == 0
    rows = []                                                     # planted for 400 ms of every 500: paid for the
    _run(gr.GaitTracker(1, "cpu", spec), *_gait(stance=0.400, stride=0.500, lags=(0.0, 0.250, 0.250, 0.0)),
         steps=150, collect=rows)                                 # first 150 ms only -> under the target trot
    assert _mean_last(rows, "support", 25) < 0.80
    rows = []                                                     # a tiny sweep then a hold: support but no sweep
    cfn, _x = _gait()
    _run(gr.GaitTracker(1, "cpu", spec), cfn, lambda i: [0.16] * 4, steps=90, collect=rows)
    assert _mean_last(rows, "support", 15) > 0.95 and _mean_last(rows, "sweep", 15) == 0
    for bw, lo, hi in ((1.4, 0.95, 1.10), (1.75, 0.45, 0.58), (2.1, -1e-9, 1e-9)):   # the overload fade
        rows = []
        _run(gr.GaitTracker(1, "cpu", spec), *_gait(), steps=90, load_n=bw * spec.weight_n, collect=rows)
        assert lo <= _mean_last(rows, "support", 15) <= hi, bw


def test_tracker_report_is_per_stride_and_cleared():
    """Telemetry: stride values are means over the strides published under a sprint command (each once), the
    qualities are means over robot-steps, and a report empties the sums."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    tr = gr.GaitTracker(1, "cpu", gr.GaitSpec())
    _run(tr, *_gait(), steps=150, seg=(torch.tensor([True]), torch.tensor([6.0])), stats=True)
    r = {k: float(v) for k, v in tr.report(H * DT).items()}
    assert abs(r["stance_ms"] - 125.0) < 0.5 and abs(r["loaded_ms"] - 125.0) < 0.5
    assert abs(r["stride_ms"] - 300.0) < 0.5 and abs(r["td_ahead_cm"] - 16.0) < 0.1
    assert abs(r["stroke_cm"] - 100 * SWEEP * 24 * DT) < 0.2
    assert r["valid_share"] == 1.0 and r["touchdown_share"] == 1.0
    assert abs(r["strides_per_wheel_s"] - 1 / 0.3) < 0.5        # 3 s: the first and the last stride are not counted
    assert r["sprint_share"] == 1.0 and abs(r["sprint_speed"] - 6.0) < 1e-4 and r["gate_mean"] == 1.0
    for k in gr.SCORES:                 # 3 s: each wheel's first stride is unpaid, its second has no interval yet
        assert 0.7 < r[f"q_{k}"] <= 1.0, (k, r[f"q_{k}"])
    assert 0.8 < r["q_support"] < 1.1 and 0.8 < r["q_sweep"] < 1.1
    assert r["bounces_per_step"] == 0 and r["flight_excess"] == 0 and r["load_excess"] == 0
    assert all(float(v) == 0 for v in tr.report(H * DT).values())


# ----------------------------------------------------------------------------- gates (fake env)
def _env(n, cmd, v_w, yaw=None):
    data = T.SimpleNamespace(root_link_lin_vel_w=v_w, heading_w=torch.zeros(n) if yaw is None else yaw)
    return T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02,
                             scene={"robot": T.SimpleNamespace(data=data)},
                             command_manager=T.SimpleNamespace(get_command=lambda name: cmd,
                                                               get_term=lambda name: T.SimpleNamespace()))


def test_sprint_mask_and_track_gate():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    n = 7
    cmd = torch.tensor([[6.0, 0, 0], [6.0, 0, 0], [6.0, 0, 0], [6.0, 0, 0], [5.0, 0, 0], [6.0, 0.2, 0], [6.0, 0, 0.3]])
    v = torch.zeros(n, 3)
    v[:, 0] = torch.tensor([6.0, 6.3, 6.5, 5.7, 5.0, 6.0, 6.0])
    env = _env(n, cmd, v)
    mask = gr.sprint_mask(env, cmd_min=5.5)
    assert mask.tolist() == [True, True, True, True, False, False, False]      # command and terrain only
    g = gr.track_gate(env, cmd_min=5.5, tol_full=0.15, tol_zero=0.45)
    # full within 0.15 m/s of the target, none beyond 0.45, on BOTH sides: overspeed earns nothing (design review)
    assert torch.allclose(g, torch.tensor([1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0]), atol=1e-5)
    env = _env(1, torch.tensor([[6.0, 0, 0]]), torch.tensor([[0.0, 6.0, 0.0]]), yaw=torch.tensor([math.pi / 2]))
    assert abs(float(gr.track_gate(env)) - 1.0) < 1e-5            # speed along the HEADING, whatever the world axis


# ----------------------------------------------------------------------------- standing launch (fake env)
def test_standing_launch_pitch_latches_for_a_second_and_cancels():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    n = 3
    cmd = torch.zeros(n, 3)
    v = torch.zeros(n, 3)
    g = torch.tensor([[0.0, 0.0, -1.0]]).repeat(n, 1)
    data = T.SimpleNamespace(root_link_lin_vel_w=v, heading_w=torch.zeros(n), projected_gravity_b=g)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, scene={"robot": T.SimpleNamespace(data=data)},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd))
    term = gr.standing_launch_pitch(T.SimpleNamespace(params={}), env)
    kw = dict(command_name="twist_target", free_deg=6.0, norm_deg=10.0, window_s=1.0, v_stand=0.25, min_step=0.3)
    term.reset(torch.arange(n))
    assert torch.all(term(env, **kw) == 0)                        # standing, no command
    v[2, 0] = 3.0                                                 # env 2 is already rolling when its command rises
    term(env, **kw)
    cmd[:, 0] = 6.0
    g[:, 0] = math.sin(math.radians(11.0))                        # 11 deg nose DOWN
    out = term(env, **kw)
    assert abs(float(out[0]) - 0.25) < 1e-3 and abs(float(out[1]) - 0.25) < 1e-3   # ((11 - 6) / 10)^2
    assert float(out[2]) == 0                                     # not a standing start
    v[0, 0] = 5.9                                                 # env 0 has caught up: STILL charged in its first second
    assert abs(float(term(env, **kw)[0]) - 0.25) < 1e-3
    g[:, 0] = math.sin(math.radians(40.0))
    assert abs(float(term(env, **kw)[0]) - 1.0) < 1e-3            # clipped at 1
    cmd[1, 0] = 2.0                                               # a superseding command cancels env 1
    out = term(env, **kw)
    assert float(out[1]) == 0 and float(out[0]) > 0
    for _ in range(50):                                           # the second is over
        out = term(env, **kw)
    assert float(out[0]) == 0


def test_standing_launch_pitch_uses_the_pre_physics_snapshot():
    """design review: a step-mode event stores the speed along the heading after the reset and the command update,
    i.e. BEFORE the next step's physics; the latch reads it with the plain 0.25 m/s rule on every step."""
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    n = 3
    cmd = torch.zeros(n, 3)
    v = torch.zeros(n, 3)
    g = torch.tensor([[math.sin(math.radians(11.0)), 0.0, -1.0]]).repeat(n, 1)
    data = T.SimpleNamespace(root_link_lin_vel_w=v, heading_w=torch.zeros(n), projected_gravity_b=g)
    env = T.SimpleNamespace(num_envs=n, device="cpu", step_dt=0.02, common_step_counter=10,
                            scene={"robot": T.SimpleNamespace(data=data)},
                            command_manager=T.SimpleNamespace(get_command=lambda name: cmd))
    term = gr.standing_launch_pitch(T.SimpleNamespace(params={}), env)
    term.reset(torch.arange(n))
    v[:, 0] = torch.tensor([0.0, 0.4, 2.0])                       # after a reset: standing, creeping, rolling entry
    cmd[:, 0] = 6.0
    gr.launch_snapshot(env, None)                                 # end of step 10
    env.common_step_counter = 11
    v[:, 0] = torch.tensor([0.4, 0.4, 2.2])                       # one step later the standing robot moves already
    out = term(env, command_name="twist")
    assert abs(float(out[0]) - 0.25) < 1e-3                       # it stood at the snapshot: latched
    assert float(out[1]) == 0 and float(out[2]) == 0              # 0.4 m/s and 2.0 m/s at the snapshot: not standing
    assert torch.equal(term(env, command_name="twist"), out)      # a second call in the same step changes nothing
    assert float(term.timer[0]) == 0.0


# ----------------------------------------------------------------------------- wiring
def test_gait_wiring():
    from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr
    gait_terms = sorted(f"gait_{k}" for k in gr.SCORES + gr.PENALTIES)
    for base in ("fast", "stab2"):
        ctl = G._meas_env_cfg(False, base)
        for kind, extra in (("gait", gait_terms), ("launch", ["standing_launch_pitch"]),
                            ("both", sorted(gait_terms + ["standing_launch_pitch"]))):
            cfg = G._gait_env_cfg(False, base, kind)
            assert sorted(k for k in cfg.rewards if k not in ctl.rewards) == extra, (base, kind)
            assert {k: v.weight for k, v in ctl.rewards.items()} == {k: cfg.rewards[k].weight for k in ctl.rewards}
            # these runs change rewards only: the one new event just stores the pre-physics speed for the launch
            # term, the one new sensor just buffers the axle positions per substep for the stride terms
            snap = ["launch_snapshot"] if kind != "gait" else []
            assert list(cfg.events) == list(ctl.events) + snap
            if snap:
                assert cfg.events["launch_snapshot"].mode == "step" and cfg.events["launch_snapshot"].func is gr.launch_snapshot
            axle = ["axle_hip_x"] if kind != "launch" else []
            assert [s_.name for s_ in cfg.scene.sensors] == [s_.name for s_ in ctl.scene.sensors] + axle
            assert cfg.events["leg_motor_law"].params["measured_frac"] == 1.0
            assert ("gait_stats" in cfg.curriculum) == (kind != "launch")
        cfg = G._gait_env_cfg(False, base, "both")
        for k in gr.SCORES:
            t = cfg.rewards[f"gait_{k}"]
            assert t.func is gr.gait_score and t.weight > 0 and t.params["key"] == k
        for k in gr.PENALTIES:
            assert cfg.rewards[f"gait_{k}"].weight < 0
        lnd = cfg.rewards["standing_launch_pitch"]
        assert lnd.func is gr.standing_launch_pitch and lnd.weight == -0.30
    assert [s for s, _e, _r in G.phase4_gait_tasks()] == ["GaitFast", "LaunchFast", "GaitStab2", "LaunchStab2",
                                                         "GaitLaunchFast", "GaitLaunchStab2"]
    assert abs(sum(G.GAIT_BONUS.values()) - 0.45) < 1e-9          # design review: at most 0.45 per sprint step
    diag = G.phase4_diag_tasks()                                  # drift diagnosis: same env, frozen estimator
    assert [s for s, _e, _r in diag] == ["MeasFastF25", "MeasFastF100", "MeasFastStatic", "MeasFastLR3",
                                         "MeasFastAnchor", "MeasFastE1", "MeasFastAnchor1"]
    ctl_rl = G.phase4_meas_tasks()[0][2]()                        # the anti-drift controls: one optimiser knob each
    lr3, anc, anc1 = diag[3][2](), diag[4][2](), diag[6][2]()
    assert anc1.algorithm.anchor_lambda == anc1.algorithm.anchor_lambda_end == 1.0      # the dose bracket
    assert anc1.algorithm.learning_rate == 1e-5
    assert lr3.algorithm.learning_rate == 3.0e-6 and lr3.algorithm.anchor_lambda == 0.0
    assert anc.algorithm.learning_rate == 1e-5 and anc.algorithm.anchor_lambda == anc.algorithm.anchor_lambda_end == 0.1
    for r in (lr3, anc, anc1):
        assert r.max_iterations == 175 and r.algorithm.actor_freeze_updates == 25 and r.algorithm.schedule == "fixed"
        assert r.algorithm.estimator_learning_rate == ctl_rl.algorithm.estimator_learning_rate
    for i in (3, 4, 5, 6):
        assert list(diag[i][1]().rewards) == list(G._meas_env_cfg(False, "fast").rewards)
    st, ctl0 = diag[2][1](), G._meas_env_cfg(False, "fast")       # frozen curricula, everything else the control's
    assert st.curriculum["terrain_levels"].params["promote_ratio"] > 1e6
    assert st.curriculum["terrain_target_caps"].params["step"] == 0.0
    assert ctl0.curriculum["terrain_levels"].params["promote_ratio"] == 0.9
    assert list(st.rewards) == list(ctl0.rewards) and list(st.events) == list(ctl0.events)
    assert diag[2][2]().max_iterations == 175 and diag[2][2]().algorithm.actor_freeze_updates == 25
    for (_s, env_fn, rl_fn), freeze in zip(diag[:2], (25, 100)):
        a = rl_fn()
        assert a.algorithm.actor_freeze_updates == freeze and a.max_iterations == freeze + 50 and a.save_interval == 5
        assert a.algorithm.estimator_learning_rate == 0.0 and a.algorithm.learning_rate == 1e-5
        assert list(env_fn().rewards) == list(G._meas_env_cfg(False, "fast").rewards)
    sweep = G.phase4_gait_sweep_tasks()                           # the stronger launch arm: only the weight differs
    assert [s for s, _e, _r in sweep] == ["LaunchFastW10", "LaunchStab2W10", "GaitFastX4", "GaitFastX10",
                                          "GaitDenseFast", "GaitDenseStab2"]
    for (_s, env_fn, _r), b in zip(sweep[4:], ("fast", "stab2")):
        # the dense arm: x4, with the per-stride stance and stroke payouts REPLACED by the per-substep ones
        dn, ref4 = env_fn(), G._gait_env_cfg(False, b, "gait", gait_scale=4.0)
        assert "gait_stance" not in dn.rewards and "gait_stroke" not in dn.rewards
        assert dn.rewards["gait_support"].func is gr.gait_score and dn.rewards["gait_support"].params["key"] == "support"
        assert abs(dn.rewards["gait_support"].weight - ref4.rewards["gait_stance"].weight) < 1e-9
        assert abs(dn.rewards["gait_sweep"].weight - ref4.rewards["gait_stroke"].weight) < 1e-9
        same = [k for k in ref4.rewards if k not in ("gait_stance", "gait_stroke")]
        assert {k: dn.rewards[k].weight for k in same} == {k: ref4.rewards[k].weight for k in same}
        assert list(dn.events) == list(ref4.events)
    base_g = G._gait_env_cfg(False, "fast", "gait")
    for (_s, env_fn, _r), k in zip(sweep[2:], (4.0, 10.0)):      # the stride arms: the ten weights scaled, nothing else
        arm_g = env_fn()
        assert list(arm_g.rewards) == list(base_g.rewards)
        for name, t in base_g.rewards.items():
            exp_w = t.weight * (k if name.startswith("gait_") else 1.0)
            assert abs(arm_g.rewards[name].weight - exp_w) < 1e-9, name
    ref, arm = G._gait_env_cfg(False, "fast", "launch"), sweep[0][1]()
    assert arm.rewards["standing_launch_pitch"].weight == -1.0 and ref.rewards["standing_launch_pitch"].weight == -0.30
    assert arm.rewards["standing_launch_pitch"].params == ref.rewards["standing_launch_pitch"].params
    assert {k: v.weight for k, v in arm.rewards.items() if k != "standing_launch_pitch"} == {
        k: v.weight for k, v in ref.rewards.items() if k != "standing_launch_pitch"}


def test_live_epochs_only_after_the_warm_up():
    from xterra_loco.mjlab.rl.estimator import EstimatorPPO
    o = EstimatorPPO.__new__(EstimatorPPO)
    o.num_learning_epochs = 5
    o._live_epochs = 1
    assert o._ppo_epochs(frozen=True) == 5            # critic warm-up: unchanged
    assert o._ppo_epochs(frozen=False) == 1           # live: one pass
    o._live_epochs = None
    assert o._ppo_epochs(frozen=False) == 5           # off by default


def test_measfast_e1_task():
    diag = {s: (e, r) for s, e, r in G.phase4_diag_tasks()}
    e1 = diag["MeasFastE1"][1]()
    ctl = G.phase4_meas_tasks()[0][2]()
    assert e1.algorithm.live_learning_epochs == 1 and ctl.algorithm.live_learning_epochs is None
    assert e1.algorithm.num_learning_epochs == ctl.algorithm.num_learning_epochs == 5
    for k in ("learning_rate", "estimator_learning_rate", "actor_freeze_updates", "schedule", "clip_param",
              "num_mini_batches", "anchor_lambda"):
        assert getattr(e1.algorithm, k) == getattr(ctl.algorithm, k), k
    assert e1.max_iterations == ctl.max_iterations and e1.num_steps_per_env == ctl.num_steps_per_env
    assert list(diag["MeasFastE1"][0]().rewards) == list(G._meas_env_cfg(False, "fast").rewards)
