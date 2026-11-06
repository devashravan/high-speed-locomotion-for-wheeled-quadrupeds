#!/usr/bin/env python3
"""Wrap a TorchScript dhav1w policy so it is exactly left/right mirror-symmetric.

    python scripts/mirror_policy.py logs/.../model_1500_jit.pt --out logs/.../model_1500m_jit.pt

Ported from soumil_old (``scripts/mirror_policy.py``, Phase3 Stage 4), using
this repo's own mirror maps (``rl/velocity_estimator.mirror_maps``, the ones
``VelocityEstimatorMLPModel(mirror=True)`` trains with), so any history length
works (``--history``):

    pi_sym(s) = 0.5 * [ pi(s) + M_a( pi( M_s(s) ) ) ]

M_s mirrors the robot about its x-z plane: FL <-> FR, RL <-> RR, the hip
(x-axis joint) changes sign, thigh / calf / wheel keep it; gyro roll and yaw,
gravity y, commanded vy and wz and the pose-command roll flip. M_a is the same
leg map on the 16 actions. Both maps are linear involutions, so
``pi_sym(M_s s) = M_a pi_sym(s)`` holds exactly for ANY inner policy: from a
symmetric state on a straight command the action is symmetric, so no built-in
turn or lean survives. Stateless, same input/output widths: the deploy.yaml
contract is unchanged.

Zero-training test of the mirror-equivariant actor (Soumil: model_7299 drift
14.6 m -> 0.4 m). Check in sim2sim / stride_diag that the wrapped policy still
launches into its trot from rest: from an EXACTLY symmetric state the
wrapped mean action is symmetric too.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from xterra_loco.mjlab.rl.velocity_estimator import ONE_STEP_WIDTH, mirror_maps


class MirrorSymmetric(nn.Module):
    def __init__(self, inner: torch.jit.ScriptModule, obs_dim: int):
        super().__init__()
        self.inner = inner
        oi, os_, ai, as_ = mirror_maps(obs_dim)
        self.register_buffer("obs_idx", oi)
        self.register_buffer("obs_sgn", os_.float())
        self.register_buffer("act_idx", ai)
        self.register_buffer("act_sgn", as_.float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_m = obs.index_select(-1, self.obs_idx) * self.obs_sgn
        both = self.inner(torch.cat([obs, obs_m], dim=0))
        n = obs.shape[0]
        return 0.5 * (both[:n] + both[n:].index_select(-1, self.act_idx) * self.act_sgn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="TorchScript policy (60 * history -> 16)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--history", type=int, default=6, help="actor history frames (deploy.yaml)")
    a = ap.parse_args()

    obs_dim = ONE_STEP_WIDTH * a.history
    inner = torch.jit.load(str(a.policy), map_location="cpu").eval()
    sym = MirrorSymmetric(inner, obs_dim).eval()
    ts = torch.jit.script(sym)

    oi, os_, ai, as_ = mirror_maps(obs_dim)
    with torch.no_grad():
        x = torch.randn(256, obs_dim) * 0.5
        xm = x[:, oi] * os_
        assert torch.equal(xm[:, oi] * os_, x), "observation mirror is not an involution"
        err_sym = (ts(xm) - ts(x)[:, ai] * as_).abs().max().item()
        p, pm = inner(x), inner(xm)
        err_inner = (pm - p[:, ai] * as_).abs().mean().item()
        scale = p.abs().mean().item()
    print(f"[mirror] wrapped policy equivariance error (max): {err_sym:.2e}")
    print(f"[mirror] inner policy asymmetry on random obs: mean |pi(Ms) - Ma pi(s)| = {err_inner:.3f} "
          f"(mean |action| {scale:.3f})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[mirror] wrote {a.out}")


if __name__ == "__main__":
    main()
