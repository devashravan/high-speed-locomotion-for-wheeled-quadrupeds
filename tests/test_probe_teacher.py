import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_teacher import analyse  # noqa: E402


def test_analyse_counts_strides_and_cot():
    T, B = 500, 1
    dt = 0.02
    vx = torch.full((T, B), 5.0)
    power = torch.full((T, B), 1000.0)
    found = torch.zeros(T, B, 4, dtype=torch.bool)
    found[::25, :, :2] = True  # a front touchdown every 0.5 s
    r = analyse(vx, found, power, dt, mass=22.9)
    assert r["mean_v"] == pytest.approx(5.0) and r["strides_per_s"] == pytest.approx(2.0, abs=0.2)
    assert r["cot"] == pytest.approx(1000 / (22.9 * 9.81 * 5.0), rel=1e-3) and r["flight_frac"] > 0.9


def test_analyse_warmup_and_falls():
    T, B = 500, 2
    vx = torch.zeros(T, B)
    vx[250:] = 4.0  # only the second half counts (warmup 5 s at dt 0.02)
    found = torch.ones(T, B, 4, dtype=torch.bool)  # rolling: no flight, no strides
    r = analyse(vx, found, torch.zeros(T, B), 0.02, mass=22.9, n_falls=3)
    assert r["mean_v"] == pytest.approx(4.0) and r["flight_frac"] == 0.0 and r["strides_per_s"] == 0.0
    assert r["falls"] == 3 and r["cot"] == 0.0


def test_gate_passes_on_any_locked_fast_row():
    from probe_teacher import gate

    rows = [{"mean_v": 5.2, "lock": 0.3, "falls": 0}, {"mean_v": 4.8, "lock": 0.9, "falls": 0}]
    ok, row = gate(rows)
    assert ok and row["mean_v"] == 4.8  # the fastest row is not locked; the slower locked one passes the gate
    assert gate([{"mean_v": 5.2, "lock": 0.3, "falls": 0}])[0] is False
    assert gate([{"mean_v": 4.8, "lock": 0.9, "falls": 2}])[0] is False  # falling rows do not pass


def test_probe_defaults_follow_the_teacher_library():
    from probe_teacher import build_parser

    a = build_parser().parse_args(["--ckpt", "x.pt"])
    assert a.gaits == ["bound", "gallop"]
    assert a.freqs == [3.0, 3.5, 4.0, 4.5]
    assert a.cmds == [5.0, 6.0]
