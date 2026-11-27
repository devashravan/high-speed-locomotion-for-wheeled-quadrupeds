"""Run one eval_scenario_dhav1w scenario and record every policy input/output (DISTIL_PROGRESS.md §3.3).

    python scripts/distil/record_policy.py <out.npz> -- <eval_scenario_dhav1w.py args...>     (from the repo root)

Wraps the TorchScript policy returned by sim2sim's _build_torch_policy so each call's
input (1, N) and output (1, 16) are kept; saves obs (T, N) and act (T, 16) to <out.npz>.
"""
import sys
from pathlib import Path

import os
os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import torch

out_path = sys.argv[1]
assert sys.argv[2] == "--"
eval_args = sys.argv[3:]

sys.path.insert(0, str(Path.cwd() / "scripts"))
import sim2sim_mujoco_dhav1w as drv  # noqa: E402

OBS, ACT = [], []


class Recorder:
    def __init__(self, m):
        self.m = m

    def __call__(self, x):
        y = self.m(x)
        OBS.append(x.detach().numpy().astype(np.float32).copy())
        ACT.append(y.detach().numpy().astype(np.float32).copy())
        return y

    def __getattr__(self, k):
        return getattr(self.m, k)


_orig = drv._build_torch_policy


def _patched(*a, **kw):
    kind, pol, n1, hist = _orig(*a, **kw)
    return kind, Recorder(pol), n1, hist


drv._build_torch_policy = _patched
import eval_scenario_dhav1w as ev  # noqa: E402

ev.drv._build_torch_policy = _patched
sys.argv = ["eval_scenario_dhav1w.py"] + eval_args
try:
    ev.main()
finally:
    if OBS:
        np.savez_compressed(out_path, obs=np.concatenate(OBS), act=np.concatenate(ACT))
        print(f"[record] {len(OBS)} steps -> {out_path}")
