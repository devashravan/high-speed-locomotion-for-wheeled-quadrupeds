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
