"""CPU tests for the CPG (mdp/cpg.py) and its per-env command term.

No simulator: the command term only needs ``num_envs``, ``device``,
``step_dt`` and a command manager for the speed-scheduled mode, so a small
fake env drives it.

Run: pytest tests/test_cpg.py -q
"""

from __future__ import annotations

import math

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import cpg
from xterra_loco.mjlab.tasks.velocity.mdp.cpg_command import (
    CpgContactCommand,
    CpgContactCommandCfg,
)

DT = 0.02  # policy step: 0.005 s x decimation 4


class _FakeCmdManager:
    def __init__(self, twist: torch.Tensor):
        self.twist = twist

    def get_command(self, name: str) -> torch.Tensor:
        assert name == "twist"
        return self.twist


class _FakeEnv:
    def __init__(self, n: int, vx: float = 0.0):
        self.num_envs = n
        self.device = "cpu"
        self.step_dt = DT
        twist = torch.zeros(n, 3)
        twist[:, 0] = vx
        self.command_manager = _FakeCmdManager(twist)


def _term(n=16, **kw) -> tuple[CpgContactCommand, _FakeEnv]:
    env = _FakeEnv(n, vx=kw.pop("vx", 0.0))
    term = CpgContactCommandCfg(**kw).build(env)
    term.reset(torch.arange(n))
    return term, env


def _step(term: CpgContactCommand, k: int = 1) -> None:
    for _ in range(k):
        term.compute(DT)


# ------------------------------------------------------------- eq (2) maths
def test_smooth_contact_stance_and_swing_values():
    duty = torch.full((1, 4), 0.5)
    mid_stance = torch.full((1, 4), 0.25)
    mid_swing = torch.full((1, 4), 0.75)
    assert cpg.smooth_contact(mid_stance, duty).min() > 0.99
    assert cpg.smooth_contact(mid_swing, duty).max() < 0.01


def test_smooth_contact_range_and_nan_free_over_all_phases():
    g = torch.linspace(0.0, 1.0, 1001).unsqueeze(-1).expand(-1, 4)
    for d in (0.0, 0.3, 0.5, 0.85, 1.0):
        c = cpg.smooth_contact(g, torch.full_like(g, d))
        assert c.shape == g.shape
        assert torch.isfinite(c).all()
        assert (c >= 0).all() and (c <= 1).all()


@pytest.mark.parametrize("duty", [0.3, 0.5, 0.6, 0.85])
def test_time_average_matches_duty(duty):
    g = torch.linspace(0.0, 1.0, 20001)[:-1].unsqueeze(-1)
    c = cpg.smooth_contact(g, torch.full_like(g, duty))
    assert abs(c.mean().item() - duty) < 0.01


def test_drive_duty_one_dips_at_wrap_as_eq2_defines():
    # Eq (2) with d=1 is ~1 mid-cycle and ~0.5 at the wrap (documented).
    d = torch.ones(1, 1)
    assert cpg.smooth_contact(torch.full((1, 1), 0.5), d).item() > 0.99
    assert abs(cpg.smooth_contact(torch.zeros(1, 1), d).item() - 0.5) < 0.02


def test_clock_wraps_and_offsets_apply():
    g = cpg.advance_clock(torch.tensor([0.99]), torch.tensor([1.0]), DT)
    assert torch.allclose(g, torch.tensor([0.01]), atol=1e-6)
    ph = cpg.leg_phases(torch.tensor([0.7]), torch.tensor([[0.5, 0.0, 0.0, 0.5]]))
    assert torch.allclose(ph, torch.tensor([[0.2, 0.7, 0.7, 0.2]]), atol=1e-6)


def test_trot_diagonals_share_phase():
    off = torch.tensor([cpg.TABLE_I[0].offsets[0]])
    ph = cpg.leg_phases(torch.tensor([0.3]), off)
    assert ph[0, 0] == ph[0, 3] and ph[0, 1] == ph[0, 2]
    assert ph[0, 0] != ph[0, 1]


def test_sample_gait_within_table_ranges():
    gen = torch.Generator().manual_seed(0)
    s = cpg.sample_gait(5000, "cpu", generator=gen)
    assert set(s.family.unique().tolist()) == {0, 1, 2}
    for k, fam in enumerate(cpg.TABLE_I):
        m = s.family == k
        assert (s.duty[m] >= fam.duty_range[0] - 1e-6).all()
        assert (s.duty[m] <= fam.duty_range[1] + 1e-6).all()
        assert (s.freq[m] >= fam.freq_range[0] - 1e-6).all()
        assert (s.freq[m] <= fam.freq_range[1] + 1e-6).all()
        rows = {tuple(round(x, 4) for x in r) for r in s.offsets[m].tolist()}
        assert rows <= {tuple(o) for o in fam.offsets}
        assert len(rows) == len(fam.offsets)  # every row is reachable


def test_sample_gait_family_probs():
    s = cpg.sample_gait(1000, "cpu", family_probs=(1.0, 0.0, 0.0))
    assert (s.family == 0).all()
    with pytest.raises(ValueError):
        cpg.sample_gait(10, "cpu", family_probs=(1.0, 0.0))


# ------------------------------------------------------------- command term
def test_command_shape_range_nan():
    term, _ = _term(64)
    for _ in range(200):
        _step(term)
        c = term.command
        assert c.shape == (64, 4)
        assert torch.isfinite(c).all()
        assert (c >= 0).all() and (c <= 1).all()


def test_clock_advances_by_policy_dt():
    term, _ = _term(8)
    g0 = term.clock.clone()
    _step(term)
    expected = torch.remainder(g0 + term.freq * DT, 1.0)
    assert torch.allclose(term.clock, expected, atol=1e-6)


def test_no_resample_without_reset():
    term, _ = _term(8)
    off, duty, freq = term.offsets.clone(), term.duty.clone(), term.freq.clone()
    _step(term, 1000)  # 20 s, longer than any twist resample
    assert torch.equal(off, term.offsets)
    assert torch.equal(duty, term.duty)
    assert torch.equal(freq, term.freq)


def test_per_env_reset_is_independent():
    torch.manual_seed(1)
    term, _ = _term(32)
    _step(term, 10)
    keep = torch.arange(16, 32)
    before = {
        k: getattr(term, k)[keep].clone()
        for k in ("clock", "offsets", "duty", "freq", "contact")
    }
    term.reset(torch.arange(0, 16))
    for k, v in before.items():
        assert torch.equal(getattr(term, k)[keep], v), k
    # and the stepped envs keep advancing on their own clocks
    _step(term)
    exp = torch.remainder(before["clock"] + before["freq"] * DT, 1.0)
    assert torch.allclose(term.clock[keep], exp, atol=1e-6)


def test_reset_redraws_state():
    torch.manual_seed(2)
    term, _ = _term(256)
    clock, freq = term.clock.clone(), term.freq.clone()
    term.reset(torch.arange(256))
    assert not torch.equal(clock, term.clock)
    assert not torch.equal(freq, term.freq)


def test_contact_consistent_with_state_after_reset():
    term, _ = _term(16)
    ph = cpg.leg_phases(term.clock, term.offsets)
    assert torch.allclose(term.command, cpg.smooth_contact(ph, term.duty, term.cfg.sigma))


def test_speed_scheduled_drive_below_threshold():
    term, _ = _term(8, gait_mode="speed_scheduled", vx=1.0)
    _step(term, 50)
    assert (term.command > 0.99).all()
    assert (term.family == 2).all()


def test_speed_scheduled_trot_above_threshold():
    term, env = _term(4, gait_mode="speed_scheduled", vx=6.0)
    _step(term, 3)
    assert (term.family == 0).all()
    assert torch.allclose(term.freq, torch.full((4,), cpg.TABLE_I[0].freq_range[1]))
    assert torch.allclose(term.duty, torch.full((4, 4), cpg.TABLE_I[0].duty_range[0]))
    # swing exists within one cycle
    mins = torch.ones(4, 4)
    for _ in range(int(math.ceil(1.0 / (2.0 * DT))) + 1):
        _step(term)
        mins = torch.minimum(mins, term.command)
    assert (mins < 0.05).all()


def test_no_ranges_attribute_so_deploy_writer_skips_it():
    assert not hasattr(CpgContactCommandCfg(), "ranges")


def test_bad_gait_mode_raises():
    with pytest.raises(ValueError):
        CpgContactCommandCfg(gait_mode="nope").build(_FakeEnv(2))
