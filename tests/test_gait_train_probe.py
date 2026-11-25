from types import SimpleNamespace

import pytest
import torch

from scripts.gait_train_probe import GaitAdoptionProbe
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_night56_env_cfg as night


def contacts(onsets, stance=6):
    tick = torch.arange(16)[:, None]
    return ((tick - torch.tensor(onsets)) % 16 < stance).float()


@pytest.mark.parametrize(("name", "onsets", "stance"), [
    ("trot", (0, 8, 8, 0), 8),
    ("flying_trot", (0, 8, 8, 0), 6),
    ("pace", (0, 8, 0, 8), 6),
    ("bound", (8, 8, 0, 0), 6),
    ("half_bound_FL_first", (7, 9, 0, 0), 6),
    ("half_bound_FR_first", (9, 7, 0, 0), 6),
    ("rotary_gallop", (8, 10, 2, 0), 6),        # mirrored from the probe's prototype
    ("transverse_gallop", (10, 8, 2, 0), 6),
])
def test_probe_picks_gait_and_preserves_night56_score(name, onsets, stance):
    env = SimpleNamespace(num_envs=2, device="cpu", step_dt=0.02)
    probe = GaitAdoptionProbe(env.num_envs, night.TEMPLATE_TICKS, env.device)
    reward = night.GaitTemplateReward(SimpleNamespace(params={"onsets": night.HALF_BOUND}), env)
    pattern = contacts(onsets, stance).bool()
    eligible = torch.ones(2, dtype=torch.bool)
    for frame in torch.stack((pattern, pattern.roll(5, dims=0)), dim=1):
        support = torch.stack((frame, torch.zeros_like(frame)), dim=2)
        rewarded = reward.record(support.float().mean(dim=2))
        probe.record(support, support.float() * 50, torch.full((2,), 100.0), eligible, ~eligible)

    names, scores, winners, _, _ = probe.summarize()
    assert [names[i] for i in winners] == [name, name]
    assert scores[:, names.index(name)].tolist() == pytest.approx([0.5, 0.5])
    half_bound = scores[:, [names.index("half_bound_FL_first"), names.index("half_bound_FR_first")]]
    assert half_bound.max(dim=1).values.tolist() == pytest.approx(rewarded.tolist())


def test_probe_windows_restart_after_gap_and_episode_end():
    probe = GaitAdoptionProbe(2, night.TEMPLATE_TICKS, "cpu")
    support = torch.ones(2, 4, 2, dtype=torch.bool)
    expected_windows = {22: 0, 23: 1, 24: 2, 38: 2, 39: 3, 40: 4}
    for tick in range(41):
        # Robot 0 skips tick 8 and completes at 24; robot 1 ends at 7 and completes at 23.
        probe.record(support, support.float(), torch.ones(2),
                     torch.tensor([tick != 8, True]), torch.tensor([False, tick == 7]))
        if tick in expected_windows:
            names, scores, winners, _, _ = probe.summarize()
            assert winners.tolist() == [len(names)] * expected_windows[tick]
            assert (scores.abs() < 1e-6).all()


def test_probe_counts_substep_support_and_normalizes_each_wheel_peak():
    probe = GaitAdoptionProbe(3, night.TEMPLATE_TICKS, "cpu")
    up_force = torch.tensor([
        [0., 10., 10., 10., 10.],
        [-1., 0., 20., 20., 20.],
        [0., 0., 0., 30., 30.],
        [0., 0., 0., 0., 40.],
    ]).expand(3, -1, -1)
    probe.record(up_force > 5, up_force, torch.tensor([100., 200., 99.]),
                 torch.tensor([True, True, False]), torch.zeros(3, dtype=torch.bool))
    _, _, winners, counts, peaks = probe.summarize()
    assert winners.numel() == 0
    assert counts.tolist() == [2, 2, 2, 2, 2]
    assert peaks[0].tolist() == pytest.approx([.1, .2, .3, .4])
    assert peaks[1].tolist() == pytest.approx([.05, .1, .15, .2])
