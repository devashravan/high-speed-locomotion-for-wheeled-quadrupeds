"""Closed-form DHAV-1W leg kinematics (batched torch).

Frames: each leg works in its body-fixed hip frame (origin at the hip joint, axes parallel to
the base). Leg order FL, FR, RL, RR; joint order per leg (hip, thigh, calf).
Derivation and MuJoCo validation: research_notes/TG teacher design/dhav1w_leg_ik.md.
"""
from __future__ import annotations

import math

import torch

SIDE = torch.tensor([1.0, -1.0, 1.0, -1.0])
HIP_POS_B = torch.tensor([[0.2235, 0.0535, 0.0], [0.2235, -0.0535, 0.0],
                          [-0.2235, 0.0535, 0.0], [-0.2235, -0.0535, 0.0]])

L_Y = 0.09815 + 0.04596966  # effective lateral offset hip -> axle
L2 = 0.25                   # thigh length
L3 = 0.22088353             # calf length to axle

# Default (INIT_STATE) axle position in the hip frame
X_C_DEFAULT = torch.tensor([0.0056, 0.0056, -0.0842, -0.0842])
Y_C = SIDE * L_Y
Z_C = -0.3545

SOFT_LO = torch.tensor([-0.754, -1.502, -2.703])
SOFT_HI = torch.tensor([0.754, 2.361, -0.957])


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def leg_fk(q: torch.Tensor) -> torch.Tensor:
    """q [B,4,3] (hip, thigh, calf) -> axle position [B,4,3] in each leg's hip frame."""
    th1, th2, th3 = q[..., 0], q[..., 1], q[..., 2]
    xp = -L2 * torch.sin(th2) - L3 * torch.sin(th2 + th3)
    zp = -L2 * torch.cos(th2) - L3 * torch.cos(th2 + th3)
    yp = SIDE.to(q) * L_Y
    c, s = torch.cos(th1), torch.sin(th1)
    return torch.stack([xp, c * yp - s * zp, s * yp + c * zp], dim=-1)


def leg_ik(p: torch.Tensor) -> torch.Tensor:
    """Axle position [B,4,3] in the hip frame -> (hip, thigh, calf) [B,4,3]. Leg-down, knee-negative
    branch. Unreachable targets are clamped (never NaN); joint soft limits are NOT applied here."""
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    yp = SIDE.to(p) * L_Y
    zp = -torch.sqrt((py ** 2 + pz ** 2 - yp ** 2).clamp_min(1e-8))
    th1 = _wrap(torch.atan2(pz, py) - torch.atan2(zp, yp))
    c3 = ((px ** 2 + zp ** 2 - L2 ** 2 - L3 ** 2) / (2.0 * L2 * L3)).clamp(-1.0, 1.0)
    th3 = -torch.acos(c3)
    th2 = _wrap(torch.atan2(-px, -zp) - torch.atan2(L3 * torch.sin(th3), L2 + L3 * torch.cos(th3)))
    return torch.stack([th1, th2, th3], dim=-1)


def gravity_aligned_to_body(p_ga: torch.Tensor, gravity_b: torch.Tensor) -> torch.Tensor:
    """Rotate points [B,4,3] from the yaw-free gravity-aligned frame (z up, x = body x projected
    horizontally) into the body-fixed frame, using roll/pitch implied by ``gravity_b`` [B,3]
    (gravity direction in body frame; (0,0,-1) when level)."""
    z = -torch.nn.functional.normalize(gravity_b, dim=-1)            # world up, in body coords
    ex = torch.zeros_like(z)
    ex[..., 0] = 1.0
    x = torch.nn.functional.normalize(ex - (ex * z).sum(-1, keepdim=True) * z, dim=-1, eps=1e-6)
    y = torch.cross(z, x, dim=-1)
    R = torch.stack([x, y, z], dim=-1)                                # columns: ga axes in body
    return torch.einsum("bij,blj->bli", R, p_ga)
