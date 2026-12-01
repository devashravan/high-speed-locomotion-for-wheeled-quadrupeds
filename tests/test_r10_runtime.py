"""r10: the trainer must not shadow any method of the BC chain (the r2a2 low-speed teacher is self._teacher)."""
from xterra_loco.mjlab.rl import r10_bc
from xterra_loco.mjlab.rl.r7_bc import R7BCPPO


def test_no_shadowed_methods():
    own = {k for k, v in vars(r10_bc.R10BCPPO).items() if callable(v)}
    allowed = {"__init__", "process_env_step", "_r1_weights", "update"}
    inherited = {k for c in R7BCPPO.__mro__ for k in vars(c)}
    assert (own & inherited) <= allowed, own & inherited - allowed


def test_own_attributes_prefixed():
    import inspect
    import re
    src = inspect.getsource(r10_bc.R10BCPPO)
    attrs = set(re.findall(r"self\.(_\w+)\s*=", src))
    assert all(a.startswith("_r10") for a in attrs), attrs


def test_hold_and_release(monkeypatch):
    import torch
    n, h = 4, 6
    a = torch.zeros(n, 360)
    for f in range(h):
        a[:, 3 * f] = torch.tensor([7.0, 7.0, 3.0, 7.0])          # rows 0, 1, 3 sprint; row 2 not
    a[3, 1] = 0.5                                                # row 3 has a lateral command: not straight
    sets = {"r1_obst": torch.zeros(n, dtype=torch.bool), "r1_loaded": torch.zeros(n, dtype=torch.bool),
            "r1_stop": torch.zeros(n, dtype=torch.bool)}
    monkeypatch.setattr(R7BCPPO, "_r1_weights", lambda self, obs: (torch.ones(n, 16), torch.zeros(n, 16), dict(sets)))
    m = object.__new__(r10_bc.R10BCPPO)
    m._r10_path, m._r10_cx, m._r10_hold_w, m._r10_turf_legs = "", 6.49, 3.0, 0.5
    m._r10_turf_cols = [2, 6]

    class Obs(dict):
        pass
    obs = Obs(actor=a)
    obs[r10_bc.KEY] = torch.tensor([1.0, 0.0, 1.0, 0.0])          # row 0 turf, row 1 not
    W, _, _ = r10_bc.R10BCPPO._r1_weights(m, obs)
    assert torch.allclose(W[1], torch.full((16,), 3.0))          # non-turf sprint row: hold, all outputs
    assert float(W[0, 2]) == 0.5 and float(W[0, 6]) == 0.5                 # turf: front calves released
    assert float(W[0, 1]) == 1.0 and float(W[0, 10]) == 1.0 and float(W[0, 3]) == 1.0   # other outputs kept
    assert torch.allclose(W[2], torch.ones(16)) and torch.allclose(W[3], torch.ones(16))
