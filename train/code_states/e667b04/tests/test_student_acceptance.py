import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from student_gait_acceptance import aligned_lock, pair_offset, touchdown_times  # noqa: E402

DT = 0.02
BOUND = (0.0, 0.0, 0.5, 0.5)
TROT = (0.0, 0.5, 0.5, 0.0)


def _periodic(offsets, f, s, B=8, T=250, seed=0):
    """Contacts of a perfect runner of one row: stance iff frac(phase + offset_i) < 1 - s,
    each env at its own random phase."""
    g = torch.Generator().manual_seed(seed)
    ph0 = torch.rand(B, generator=g)
    t = torch.arange(T) * DT
    phase = (f * t[:, None] + ph0[None]).remainder(1.0)  # [T, B]
    off = torch.tensor(offsets)
    return (phase[..., None] + off).remainder(1.0) < (1.0 - s)


def test_aligned_lock_perfect_runner_is_one():
    contact = _periodic(BOUND, 2.5, 0.65)
    lock = aligned_lock(contact, torch.full((8,), 2.5), BOUND, 0.65, DT)
    assert lock.shape == (8,) and float(lock.min()) >= 0.99


def test_aligned_lock_random_contacts_low():
    g = torch.Generator().manual_seed(1)
    contact = torch.rand(250, 8, 4, generator=g) < 0.5
    lock = aligned_lock(contact, torch.full((8,), 2.5), BOUND, 0.65, DT)
    assert float(lock.max()) < 0.6


def test_pair_offset_bound():
    contact = _periodic(BOUND, 2.5, 0.65)
    off = pair_offset(touchdown_times(contact, DT), torch.full((8,), 2.5))
    assert float((off - 0.5).abs().max()) < 0.01


def test_pair_offset_trot():
    # trot offsets (0, .5, .5, 0): RL is index 2 with offset 0.5 -> RL - FL touchdown gap = half a cycle
    contact = _periodic(TROT, 2.5, 0.65)
    off = pair_offset(touchdown_times(contact, DT), torch.full((8,), 2.5))
    assert float((off - 0.5).abs().max()) < 0.01


def test_aligned_lock_tolerates_frequency_error():
    contact = _periodic(BOUND, 2.5, 0.65)
    lock = aligned_lock(contact, torch.full((8,), 2.6), BOUND, 0.65, DT)
    assert float(lock.min()) >= 0.95


def test_stride_freq_not_quantised():
    from student_gait_acceptance import stride_freq
    contact = _periodic(BOUND, 2.5, 0.65)
    f = stride_freq(touchdown_times(contact, DT), 5.0)
    assert float((f - 2.5).abs().max()) < 0.05


def test_fall_terms_guard():
    from student_gait_acceptance import fall_term_names
    assert fall_term_names(["fell_over", "x"]) == ["fell_over"]
    with pytest.raises(RuntimeError):
        fall_term_names(["time_out"])


GALLOP = (0.6, 0.5, 0.0, 0.1)


def test_pair_offset_gallop():
    # Leg i touches down at phi = 1 - o_i: FL at 0.4, RL at 0 (= 1.0), so the RL touchdown that
    # follows an FL touchdown comes (o_FL - o_RL) mod 1 = 0.6 cycles later.
    contact = _periodic(GALLOP, 2.5, 0.725)
    off = pair_offset(touchdown_times(contact, DT), torch.full((8,), 2.5))
    assert float((off - 0.6).abs().max()) < 0.01
    from student_gait_acceptance import evaluate
    st = {"v": 5.0, "stride": 2.5, "duty": 0.3, "flight": 0.1, "lock_al": 0.9, "pair": float(off.mean())}
    assert evaluate(st, dict(st), GALLOP)["pair"]
    assert not evaluate({**st, "pair": 0.4}, dict(st), GALLOP)["pair"]  # the RL - FL reading
