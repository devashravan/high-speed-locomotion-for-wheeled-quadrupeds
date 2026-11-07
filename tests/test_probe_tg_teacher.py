import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_tg_teacher import analyse  # noqa: E402


def test_analyse_counts_strides_duty_and_cot():
    T, B = 500, 1
    dt = 0.02
    vx = torch.full((T, B), 5.0)
    power = torch.full((T, B), 1000.0)
    found = torch.zeros(T, B, 4, dtype=torch.bool)
    found[::25, :, :2] = True  # a front touchdown every 0.5 s
    r = analyse(vx, found, power, dt, mass=22.9)
    assert r["mean_v"] == pytest.approx(5.0) and r["strides_per_s"] == pytest.approx(2.0, abs=0.2)
    assert r["cot"] == pytest.approx(1000 / (22.9 * 9.81 * 5.0), rel=1e-3) and r["flight_frac"] > 0.9
    assert r["leg_strides_per_s"] == pytest.approx(1.0, abs=0.1)  # hind legs never touch down
    assert r["duty_meas"] < 0.05


def test_analyse_per_leg_stride_and_duty():
    T, B = 1000, 1
    found = torch.zeros(T, B, 4, dtype=torch.bool)
    t = torch.arange(T)
    for leg in range(4):  # 2.5 Hz at dt 0.02 -> period 20 steps, stance 13 of 20 (0.65)
        found[:, 0, leg] = ((t + 3 * leg) % 20) < 13
    r = analyse(torch.full((T, B), 5.0), found, torch.zeros(T, B), 0.02, mass=22.9)
    assert r["leg_strides_per_s"] == pytest.approx(2.5, abs=0.1)
    assert r["duty_meas"] == pytest.approx(0.65, abs=0.02)


def test_analyse_warmup_and_falls():
    T, B = 500, 2
    vx = torch.zeros(T, B)
    vx[250:] = 4.0  # only the second half counts (warmup 5 s at dt 0.02)
    found = torch.ones(T, B, 4, dtype=torch.bool)  # rolling: no flight, no strides
    r = analyse(vx, found, torch.zeros(T, B), 0.02, mass=22.9, n_falls=3)
    assert r["mean_v"] == pytest.approx(4.0) and r["flight_frac"] == 0.0 and r["strides_per_s"] == 0.0
    assert r["falls"] == 3 and r["cot"] == 0.0


def _row(**kw):
    base = {"mean_v": 6.5, "lock": 0.9, "falls": 0, "f": 2.5, "s": 0.65, "cmd": 5.0, "payload": 0.0,
            "leg_strides_per_s": 2.5, "duty_meas": 0.35, "clamp": 0.0}
    base.update(kw)
    return base


CONTROL = {(5.0, 0.0): 6.1, (5.0, 10.0): 5.7}


def test_gate_requires_lock_stride_duty_clamp():
    from probe_tg_teacher import gate

    failing = [
        _row(mean_v=6.2),             # 9799 + 0.1: not faster by the margin
        _row(lock=0.6),               # not locked to the clock
        _row(leg_strides_per_s=1.9),  # stride frequency off the clock by > 0.3 Hz
        _row(duty_meas=0.55),         # stance fraction off 1 - s by > 0.10
        _row(clamp=0.05),             # stance clamp fraction >= 1 %
        _row(falls=1),
        _row(payload=10.0, mean_v=5.8),  # compared with the 10 kg control (5.7), not the 0 kg one
    ]
    ok, best = gate(failing, CONTROL)
    assert not ok and best is not None
    ok, row = gate([*failing, _row(mean_v=6.35)], CONTROL)  # 9799 + 0.25
    assert ok and row["mean_v"] == 6.35
    assert gate([_row(payload=10.0, mean_v=5.95)], CONTROL)[0]
    assert gate([], CONTROL)[0] is False


def test_touchdown_chatter_does_not_count():
    T = 500
    found = torch.zeros(T, 1, 4, dtype=torch.bool)
    t = torch.arange(T)
    found[:, 0, :] = ((t % 20) < 13)[:, None]  # clean 2.5 Hz stride
    clean = analyse(torch.full((T, 1), 5.0), found, torch.zeros(T, 1), 0.02, 22.9, warmup_s=0.0)
    chatter = found.clone()
    chatter[3::20, 0, :] = False  # a one-step unloading inside every stance
    r = analyse(torch.full((T, 1), 5.0), chatter, torch.zeros(T, 1), 0.02, 22.9, warmup_s=0.0)
    assert r["leg_strides_per_s"] == pytest.approx(clean["leg_strides_per_s"], abs=0.05)
    assert r["leg_strides_per_s"] == pytest.approx(2.5, abs=0.1)


def test_expected_fail_marking():
    from probe_tg_teacher import default_settings, feasible_at

    # gallop is only drawn at |vx| <= 5.0: never run, and infeasible, at 5.5 / 6.0
    for v in (5.5, 6.0):
        assert not any(c[1] == "gallop" for c in default_settings([v]))
        assert not feasible_at("gallop", 2.5, 0.70, v)
    # 6.0: nothing is modelled feasible
    for _, row, f, s, _ in default_settings([6.0]):
        assert not feasible_at(row, f, s, 6.0)
    # 5.5: the spec 3A subset
    assert feasible_at("trot", 2.5, 0.65, 5.5) and feasible_at("trot", 2.5, 0.70, 5.5)
    assert feasible_at("bound", 2.5, 0.65, 5.5)
    assert all(feasible_at(r, f, s, 5.0) for _, r, f, s, _ in default_settings([5.0]))


def test_defaults_cover_library():
    from probe_tg_teacher import build_parser, default_settings

    a = build_parser().parse_args(["--ckpt", "x.pt"])
    assert a.cmds == [5.0, 5.5, 6.0] and a.payloads == [0.0, 10.0]
    assert a.num_envs == 32 and a.duration == 10.0 and a.warmup == 5.0
    cells = default_settings(a.cmds)
    at5 = {(r, f, s, h) for c, r, f, s, h in cells if c == 5.0}
    want = {(r, 2.5, s, h) for r, ss in (("trot", (0.65, 0.70)), ("bound", (0.65,)), ("gallop", (0.70, 0.75)))
            for s in ss for h in (0.04, 0.06)}
    assert at5 == want
    assert {(r, s) for c, r, _, s, _ in cells if c == 5.5} == {("trot", 0.65), ("trot", 0.70), ("bound", 0.65)}
    assert len(cells) == 10 + 6 + 6


def test_ratio_since_snapshot():
    """Lock and clamp are the clock's own sum / cnt accumulators, differenced from a k0 snapshot
    (the training convention: lock scored on the phase the action was decoded from)."""
    from probe_tg_teacher import ratio_since
    m = {"phase_lock_sum": torch.tensor([3.0, 5.0]), "phase_lock_cnt": torch.tensor([4.0, 8.0])}
    snap = {"phase_lock_sum": torch.tensor([1.0, 1.0]), "phase_lock_cnt": torch.tensor([2.0, 2.0])}
    assert ratio_since(m, snap, "phase_lock") == pytest.approx(6.0 / 8.0)
    assert ratio_since(m, None, "phase_lock") == pytest.approx(8.0 / 12.0)
    assert ratio_since({"x_sum": torch.zeros(2), "x_cnt": torch.zeros(2)}, None, "x") == 0.0


def test_probe_load_is_not_a_resume(tmp_path):
    """The probe's load_cfg restores the actor only: no iteration, no curriculum / terrain state
    and no entropy-switch state into the play env."""
    from types import SimpleNamespace

    from probe_tg_teacher import PROBE_LOAD_CFG

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import rl_cfg

    assert PROBE_LOAD_CFG == {"actor": True, "iteration": False}
    ck = tmp_path / "model_1.pt"
    torch.save({"iter": 1234, "infos": {"tg_entropy_switch_iter": 7},
                "xt_curriculum": {"_xt_speed_cap_x": 3.9}, "xt_terrain": {"levels": [1]}}, ck)
    r = object.__new__(rl_cfg.Dhav1wTGTeacherRunner)
    seen = {}
    r.alg = SimpleNamespace(entropy_coef=0.01,
                            load=lambda d, cfg, strict: seen.setdefault("cfg", cfg).get("iteration", False))
    r.current_learning_iteration = 0
    r._tg_entropy_switch_iter = None
    r._restore_curriculum = lambda xt: pytest.fail("curriculum restored")
    r._restore_terrain = lambda t: pytest.fail("terrain restored")
    r.load(str(ck), load_cfg=dict(PROBE_LOAD_CFG), strict=True, map_location="cpu")
    assert seen["cfg"]["actor"] is True and r.current_learning_iteration == 0
    assert r.alg.entropy_coef == 0.01 and r._tg_entropy_switch_iter is None


@pytest.mark.parametrize("task", ["xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher",
                                  "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3"])
def test_build_cfg_eval_contact_and_delay(task, monkeypatch):
    """--eval-contact swaps in the evaluator's contact (EVAL_COLLISION) and --no-delay the undelayed
    articulation, for the teacher rows and the 9799 control rows alike; defaults are unchanged."""
    monkeypatch.setenv("XT_STAGE", "5")
    import xterra_loco.mjlab.tasks  # noqa: F401  (registers the tasks)
    from probe_tg_teacher import _build_cfg
    from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import (
        DHAV1W_ARTICULATION, DHAV1W_ARTICULATION_DELAYED, EVAL_COLLISION,
    )

    first = (5.0, "bound", 2.5, 0.65, 0.05)
    base = _build_cfg(task, 5.0, 0.0, 4, first).scene.entities["robot"]
    assert base.collisions != (EVAL_COLLISION,)
    assert base.articulation == DHAV1W_ARTICULATION_DELAYED
    ev = _build_cfg(task, 5.0, 0.0, 4, first, eval_contact=True, delay=False).scene.entities["robot"]
    assert ev.collisions == (EVAL_COLLISION,)
    assert ev.articulation == DHAV1W_ARTICULATION
