#!/usr/bin/env python3
"""Check the wheel contact a task actually trains with, after its randomisation.

Builds the task's TRAINING env (startup + reset events applied), then prints the
compiled wheel condim / solimp and, per wheel, the min / max over envs of the
three friction coefficients (slide, torsion, rolling) and the solref time
constant. For ``...HighSpeedStride3GaitEval...`` expect condim 6, slide
0.25-1.5 (``foot_friction``), torsion 0.02, rolling 0.005-0.015
(``wheel_contact_softness``), time constant 0.02-0.03. A rolling value of
0.25-1.5 would mean ``foot_friction`` writes every axis: do not train then.

  python scripts/mjlab/check_wheel_contact_dr.py <TASK_ID> [--device cuda:0] [--num-envs 64]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))  # repo root, as in train.py

import argparse
import re

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

WHEEL = re.compile(r"[FR][LR]_wheel_collision$")


def _to_np(x):
    """mjlab model fields are torch tensors or thin wrappers around one (CUDA)."""
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    for attr in ("_tensor", "tensor", "data"):
        t = getattr(x, attr, None)
        if torch.is_tensor(t):
            return t.detach().cpu().numpy()
    if hasattr(x, "cpu"):
        y = x.cpu()
        return y.numpy() if hasattr(y, "numpy") else np.asarray(y)
    return torch.as_tensor(x).detach().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=64)
    a = ap.parse_args()

    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=a.device, render_mode=None)
    env.reset()
    print("# events:", list(cfg.events))

    import mujoco
    m = env.sim.mj_model
    ids = [i for i in range(m.ngeom)
           if WHEEL.search(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
    fr = _to_np(env.sim.model.geom_friction)
    sr = _to_np(env.sim.model.geom_solref)
    if fr.ndim == 2:
        fr, sr = fr[None], sr[None]
    print(f"# per-env friction array {fr.shape}, solref {sr.shape}")
    for i in ids:
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)
        f = fr[:, i, :]
        print(f"{name}: condim {int(m.geom_condim[i])}  solimp {np.round(m.geom_solimp[i], 4).tolist()}")
        for k, lab in enumerate(("slide", "torsion", "rolling")):
            print(f"    {lab:8s} min {f[:, k].min():.4f}  max {f[:, k].max():.4f}")
        print(f"    timeconst min {sr[:, i, 0].min():.4f}  max {sr[:, i, 0].max():.4f}")
    bad = [i for i in ids if fr[:, i, 2].max() > 0.05 or int(m.geom_condim[i]) != 6]
    print("RESULT:", "FAIL (rolling friction or condim wrong)" if bad else "OK")


if __name__ == "__main__":
    main()
