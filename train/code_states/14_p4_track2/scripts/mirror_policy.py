#!/usr/bin/env python3
"""Wrap a TorchScript DHAV policy so it is exactly left/right mirror-symmetric.

    python scripts/mirror_policy.py runs/p3_s3/model_7299_jit.pt --out <dir>/model_7299m.pt

pi_sym(s) = 0.5 * [ pi(s) + M_a( pi( M_s(s) ) ) ]

M_s mirrors the robot about its x-z plane (left <-> right):
  * legs:   FL <-> FR, RL <-> RR; hip (x-axis joint) changes sign, thigh /
            calf / wheel (y-axis joints) keep it -- all joints share the same
            axis on both sides in xmls/dhav1w.xml, and the default pose is
            symmetric (hip 0), so joint_pos_rel mirrors about 0;
  * base:   gyro roll and yaw flip, pitch kept (angular velocity is a
            pseudovector); gravity y flips;
  * command: vy and wz flip; pose command roll flips.
M_a is the same leg permutation and hip sign on the 16 actions.

Both maps are linear and their own inverse, so pi_sym(M_s s) = M_a pi_sym(s)
holds exactly for ANY inner policy: with a straight command and a symmetric
state the output is symmetric, so the policy cannot carry a built-in turn.
Stateless, 360 -> 16, scriptable: same deploy.yaml contract as the input.

Layout (deploy.yaml history_layout term_major_oldest_first): each term holds
its 6 frames contiguously; terms in order cmd 3, ang_vel 3, gravity 3,
joint_pos 16, joint_vel 16, last_action 16, pose_cmd 3 (60 per frame).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

H = 6
TERMS = [("cmd", 3), ("ang_vel", 3), ("grav", 3), ("jpos", 16), ("jvel", 16), ("act", 16), ("pose", 3)]

# 16-d leg vectors: FL(hip,thigh,calf,wheel), FR, RL, RR
LEG_PERM = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
LEG_SIGN = [-1, 1, 1, 1] * 4
TERM_MAP = {
    "cmd": ([0, 1, 2], [1, -1, -1]),       # vx, vy, wz
    "ang_vel": ([0, 1, 2], [-1, 1, -1]),   # roll, pitch, yaw rate
    "grav": ([0, 1, 2], [1, -1, 1]),
    "jpos": (LEG_PERM, LEG_SIGN),
    "jvel": (LEG_PERM, LEG_SIGN),
    "act": (LEG_PERM, LEG_SIGN),
    "pose": ([0, 1, 2], [1, 1, -1]),       # height, pitch, roll
}


def obs_mirror_index_sign() -> tuple[torch.Tensor, torch.Tensor]:
    """(index, sign) with mirrored_obs = obs[..., index] * sign."""
    idx, sgn, off = [], [], 0
    for name, d in TERMS:
        perm, sign = TERM_MAP[name]
        for f in range(H):
            base = off + f * d
            idx += [base + p for p in perm]
            sgn += sign
        off += H * d
    assert off == 360 and sorted(idx) == list(range(360))
    return torch.tensor(idx, dtype=torch.long), torch.tensor(sgn, dtype=torch.float32)


class MirrorSymmetric(nn.Module):
    def __init__(self, inner: torch.jit.ScriptModule):
        super().__init__()
        self.inner = inner
        oi, os_ = obs_mirror_index_sign()
        self.register_buffer("obs_idx", oi)
        self.register_buffer("obs_sgn", os_)
        self.register_buffer("act_idx", torch.tensor(LEG_PERM, dtype=torch.long))
        self.register_buffer("act_sgn", torch.tensor(LEG_SIGN, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs_m = obs.index_select(-1, self.obs_idx) * self.obs_sgn
        both = self.inner(torch.cat([obs, obs_m], dim=0))
        n = obs.shape[0]
        a, a_m = both[:n], both[n:]
        return 0.5 * (a + a_m.index_select(-1, self.act_idx) * self.act_sgn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="TorchScript policy (360 -> 16)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    inner = torch.jit.load(str(a.policy), map_location="cpu").eval()
    sym = MirrorSymmetric(inner).eval()
    ts = torch.jit.script(sym)

    oi, os_ = obs_mirror_index_sign()
    ai, as_ = torch.tensor(LEG_PERM), torch.tensor(LEG_SIGN, dtype=torch.float32)
    with torch.no_grad():
        x = torch.randn(256, 360)
        xm = x[:, oi] * os_
        # maps are involutions
        assert torch.equal(xm[:, oi] * os_, x)
        # equivariance of the wrapped policy: exact up to float rounding
        err_sym = (ts(xm) - ts(x)[:, ai] * as_).abs().max().item()
        # how far the INNER policy already is from symmetric (sanity of the map)
        p, pm = inner(x), inner(xm)
        err_inner = (pm - p[:, ai] * as_).abs().mean().item()
        scale = p.abs().mean().item()
    print(f"[mirror] wrapped policy equivariance error (max): {err_sym:.2e}")
    print(f"[mirror] inner policy asymmetry on random obs: mean |pi(Ms)-Ma pi(s)| = {err_inner:.3f} "
          f"(mean |action| {scale:.3f})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(str(a.out))
    print(f"[mirror] wrote {a.out}")


if __name__ == "__main__":
    main()
