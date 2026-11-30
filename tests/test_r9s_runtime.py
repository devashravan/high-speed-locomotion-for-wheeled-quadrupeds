"""r9s: the sprint teacher rows and the XT_R9_W weight, on a stub of the R4 / R6 chain (no simulator)."""
import os

import torch

from xterra_loco.mjlab.rl import r9s_bc


def test_mro_order():
    names = [c.__name__ for c in r9s_bc.R9sBCPPO.__mro__]
    assert names.index("R6BCPPO") < names.index("R4BCPPO") < names.index("R3BCPPO")


def test_weight_scaling(monkeypatch):
    rows = torch.tensor([True, False, True])

    def base(self, obs):
        return torch.ones(3, 16), torch.zeros(3, 16), {"r4_sprint_teach": rows}

    monkeypatch.setattr(r9s_bc.R6BCPPO, "_r1_weights", base)
    m = object.__new__(r9s_bc.R9sBCPPO)
    m._r9_w = 3.0
    W, _, _ = r9s_bc.R9sBCPPO._r1_weights(m, None)
    assert torch.equal(W[:, 0], torch.tensor([3.0, 1.0, 3.0]))
    assert abs(m._r9_frac - 2 / 3) < 1e-6
