"""r13: extra weight only on the sprint rows where the teacher changes the target (stubbed R9t chain, no simulator)."""
import torch

from xterra_loco.mjlab.rl import r13_bc


class _Ref:
    def __init__(self, out):
        self.out = out

    def __call__(self, obs, stochastic_output=True):
        self.output_distribution_params = (self.out[: obs.shape[0]],)


def _stub(monkeypatch, ramp):
    rows = torch.tensor([True, False, True, True])

    def base(self, obs):
        W = torch.ones(4, 16)
        W[rows] = 3.0
        return W, torch.zeros(4, 16), {"r4_sprint_teach": rows}

    monkeypatch.setattr(r13_bc.R9tBCPPO, "_r1_weights", base)
    m = object.__new__(r13_bc.R13BCPPO)
    m._r13_x, m._r13_thr = 3.0, 0.01
    m._ramp = lambda: ramp
    lab = torch.zeros(3, 16)
    lab[0, 1] = 0.2                       # row 0: teacher differs -> active
    lab[2, 3] = 0.005                     # row 3: below the threshold -> not active
    m._sprint_teacher = lambda a: lab[: a.shape[0]]
    m._ref = lambda: _Ref(torch.zeros(3, 16))
    return m


def test_active_rows_only(monkeypatch):
    m = _stub(monkeypatch, 1.0)
    obs = {"actor": torch.zeros(4, 360)}

    class O(dict):
        def __getitem__(self, k):
            return torch.zeros(len(k), 360) if isinstance(k, torch.Tensor) else dict.__getitem__(self, k)

        @property
        def shape(self):
            return (4,)
    W, _, sets = r13_bc.R13BCPPO._r1_weights(m, O(obs))
    assert torch.equal(W[:, 0], torch.tensor([9.0, 1.0, 3.0, 3.0]))
    assert sets["r13_active"].tolist() == [True, False, False, False]


def test_ramp(monkeypatch):
    m = _stub(monkeypatch, 0.5)

    class O(dict):
        def __getitem__(self, k):
            return torch.zeros(len(k), 360) if isinstance(k, torch.Tensor) else dict.__getitem__(self, k)
    W, _, _ = r13_bc.R13BCPPO._r1_weights(m, O({"actor": torch.zeros(4, 360)}))
    assert float(W[0, 0]) == 6.0          # 3 x (1 + 0.5 x 2)


def test_mro():
    names = [c.__name__ for c in r13_bc.R13BCPPO.__mro__]
    assert names.index("R9tBCPPO") < names.index("R7BCPPO") < names.index("R4BCPPO")
