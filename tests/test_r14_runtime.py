"""r14: per-delay top-speed teacher rows, command blend, calibration cap (stubbed R7 chain, no simulator)."""
import torch

from xterra_loco.mjlab.rl import r14_bc
from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH

H = 6


class O(dict):
    def keys(self):
        return dict.keys(self)


def _obs(cx, lag):
    n = len(cx)
    a = torch.zeros(n, ONE_STEP_WIDTH * H)
    for i, c in enumerate(cx):
        a[i, torch.arange(H) * 3] = c
    return O(actor=a, xt_r5_lag=torch.tensor(lag, dtype=torch.float32).view(n, 1))


def _stub(monkeypatch, cal=None):
    def base(self, obs):
        n = obs["actor"].shape[0]
        f = torch.zeros(n, dtype=torch.bool)
        return torch.ones(n, 16), torch.zeros(n, 16), {"r1_obst": f, "r1_loaded": f, "r1_stop": f,
                                                       "r5_mid_teach": f.clone()}

    monkeypatch.setattr(r14_bc.R7BCPPO, "_r1_weights", base)
    m = object.__new__(r14_bc.R14BCPPO)
    m._r14_paths = {0: "t0", 3: "t3"}
    m._r14_lags = [0, 2, 3, 4, 6]
    m._r14_lo, m._r14_full, m._r14_w, m._r14_cap = 6.0, 6.5, 3.0, 0.15
    m._r14_cal = cal or {}
    m._ramp = lambda: 1.0
    seen = {}

    def teach(k, x):
        seen.setdefault(k, []).append(x[:, 0].clone())
        return torch.full((x.shape[0], 16), 1.0 if k == 0 else 2.0)
    m._r14_teacher = teach
    return m, seen


def test_rows_and_blend(monkeypatch):
    m, _ = _stub(monkeypatch)
    W, tgt, sets = r14_bc.R14BCPPO._r1_weights(m, _obs([5.9, 6.25, 6.5, 7.0, 7.0, 7.0], [0, 0, 0, 3, 6, 2]))
    assert sets["r14_top_teach"].tolist() == [False, True, True, True, True, True]
    assert torch.allclose(W[:, 0], torch.tensor([1.0, 3, 3, 3, 3, 3]))
    assert torch.allclose(tgt[:, 0], torch.tensor([0.0, 0.5, 1.0, 2.0, 0.0, 0.0]))   # lag 6 / 2: anchor label


def test_calibration_cap(monkeypatch):
    cal = {0: ([6.0, 6.5], [6.0, 7.5])}                       # teacher runs 6.5 at command 7.5
    m, seen = _stub(monkeypatch, cal)
    r14_bc.R14BCPPO._r1_weights(m, _obs([6.5, 6.8], [0, 0]))
    assert torch.allclose(seen[0][0], torch.tensor([6.65, 6.8]))  # +0.15 cap inside the table, identity outside


def test_overlap_guard(monkeypatch):
    m, _ = _stub(monkeypatch)

    def base(self, obs):
        n = obs["actor"].shape[0]
        f = torch.zeros(n, dtype=torch.bool)
        return torch.ones(n, 16), torch.zeros(n, 16), {"r1_obst": f, "r1_loaded": f, "r1_stop": f,
                                                       "r5_mid_teach": torch.ones(n, dtype=torch.bool)}
    monkeypatch.setattr(r14_bc.R7BCPPO, "_r1_weights", base)
    try:
        r14_bc.R14BCPPO._r1_weights(m, _obs([6.2], [0]))
    except AssertionError:
        return
    raise AssertionError("overlap not caught")
