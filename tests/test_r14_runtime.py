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
    m._r14_hold_w = 0.0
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


class _Ref:
    def __call__(self, obs, stochastic_output=True):
        self.output_distribution_params = (torch.full((obs["actor"].shape[0], 16), 5.0),)


class OT(dict):
    def keys(self):
        return dict.keys(self)

    def __getitem__(self, k):
        if isinstance(k, torch.Tensor):
            return OT({kk: v[k] for kk, v in self.items()})
        return dict.__getitem__(self, k)


def test_obstacle_hold(monkeypatch):
    def base(self, obs):
        n = obs["actor"].shape[0]
        f = torch.zeros(n, dtype=torch.bool)
        W = torch.ones(n, 16)
        W[1, 1] = 0.35                                          # relaxed thigh on the obstacle row
        return W, torch.zeros(n, 16), {"r1_obst": torch.tensor([False, True, False]),
                                        "r1_loaded": torch.tensor([False, False, True]),
                                        "r1_stop": torch.tensor([False, False, True]), "r5_mid_teach": f.clone()}

    monkeypatch.setattr(r14_bc.R7BCPPO, "_r1_weights", base)
    m, _ = _stub(monkeypatch)
    monkeypatch.setattr(r14_bc.R7BCPPO, "_r1_weights", base)
    m._r14_hold_w = 3.0
    m._ref = lambda: _Ref()
    o = _obs([7.0, 7.0, 0.0], [0, 0, 0])
    W, tgt, sets = r14_bc.R14BCPPO._r1_weights(m, OT(o))
    assert sets["r14_hold"].tolist() == [False, True, True]
    assert torch.all(W[1] == 3.0) and torch.all(W[2] == 3.0)      # all 16 outputs, relax overridden
    assert torch.all(tgt[1] == 5.0) and torch.all(tgt[2] == 5.0)  # anchor labels
    assert float(W[0, 0]) == 3.0 and float(tgt[0, 0]) == 1.0     # the sprint row keeps its teacher label
