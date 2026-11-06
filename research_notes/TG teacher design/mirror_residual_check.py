"""Throwaway: left/right mirror maps for the TG teacher's residual action space
and its clock-bearing observation, checked for involution and equivariance.

Residual action layout (block-major, 24-d):
    [ 0: 4]  phase shifts       d_phi   per leg (FL, FR, RL, RR)
    [ 4:16]  axle offsets       d_p     per leg xyz (FL xyz, FR xyz, RL xyz, RR xyz)
    [16:20]  wheel offsets      d_v     per leg
    [20:24]  frequency offsets  d_f     per leg

Teacher obs = actor 360 | base_lin_vel 3 | foot_contact 4 | gait_clock 10 | nominal axle 12
(the tag's TEACHER_TERMS plus one 12-d nominal-axle term as an example of extending it).

Run:  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/mirror_residual_check.py"
"""
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from xterra_loco.mjlab.rl.estimator import mirror_maps, ONE_STEP_WIDTH  # noqa: E402

LEG_PERM = (1, 0, 3, 2)          # FL<->FR, RL<->RR
XYZ_SIGN = (1.0, -1.0, 1.0)      # mirror about the x-z plane: y flips


def residual_action_mirror() -> tuple[torch.Tensor, torch.Tensor]:
    idx, sgn = [], []
    # phase shifts
    idx += [0 + p for p in LEG_PERM]; sgn += [1.0] * 4
    # axle offsets
    for p in LEG_PERM:
        idx += [4 + 3 * p + k for k in range(3)]
        sgn += list(XYZ_SIGN)
    # wheel offsets
    idx += [16 + p for p in LEG_PERM]; sgn += [1.0] * 4
    # frequency offsets
    idx += [20 + p for p in LEG_PERM]; sgn += [1.0] * 4
    return torch.tensor(idx), torch.tensor(sgn)


def teacher_obs_mirror(actor_dim: int = ONE_STEP_WIDTH * 6) -> tuple[torch.Tensor, torch.Tensor]:
    oi, osg, _, _ = mirror_maps(actor_dim)
    idx, sgn = oi.tolist(), osg.tolist()
    off = actor_dim
    # base_lin_vel (vx, vy, vz)
    idx += [off + i for i in range(3)]; sgn += [1.0, -1.0, 1.0]; off += 3
    # foot_contact
    idx += [off + p for p in LEG_PERM]; sgn += [1.0] * 4; off += 4
    # gait_clock: (sin, cos) x 4 legs, duty, f/4  -> swap the pairs, keep duty and f
    clock_perm = (2, 3, 0, 1, 6, 7, 4, 5, 8, 9)
    idx += [off + p for p in clock_perm]; sgn += [1.0] * 10; off += 10
    # nominal axle positions, per leg xyz in the body frame
    for p in LEG_PERM:
        idx += [off + 3 * p + k for k in range(3)]
        sgn += list(XYZ_SIGN)
    off += 12
    assert sorted(idx) == list(range(off)), "not a permutation"
    return torch.tensor(idx), torch.tensor(sgn)


def main() -> None:
    ai, asg = residual_action_mirror()
    assert sorted(ai.tolist()) == list(range(24))
    a = torch.randn(7, 24)
    am = a[:, ai] * asg
    assert torch.allclose(am[:, ai] * asg, a), "action map is not an involution"
    print("residual action mirror idx:", ai.tolist())
    print("residual action mirror sgn:", [int(s) for s in asg.tolist()])

    oi, osg = teacher_obs_mirror()
    x = torch.randn(5, oi.numel())
    xm = x[:, oi] * osg
    assert torch.allclose(xm[:, oi] * osg, x), "obs map is not an involution"
    print(f"teacher obs width {oi.numel()}; involution OK")

    # Equivariance of the averaging construction mu(s) = 0.5 [f(s) + M_a f(M_s s)]
    torch.manual_seed(0)
    f = torch.nn.Sequential(torch.nn.Linear(oi.numel(), 64), torch.nn.ELU(), torch.nn.Linear(64, 24))

    def mu(s):
        s_m = s[:, oi] * osg
        return 0.5 * (f(s) + f(s_m)[:, ai] * asg)

    lhs = mu(x[:, oi] * osg)
    rhs = mu(x)[:, ai] * asg
    assert torch.allclose(lhs, rhs, atol=1e-6), "mu is not equivariant"
    print("mu(M_s s) == M_a mu(s): OK")

    # A gallop row (0, 0.1, 0.6, 0.5) mirrors to the other-lead gallop (0.1, 0, 0.5, 0.6)
    import math
    def clock_row(offsets, phase=0.2, duty=0.65, f=3.5):
        phi = (phase + torch.tensor(offsets)) % 1.0
        row = torch.zeros(10)
        row[0:8:2] = torch.sin(2 * math.pi * phi)
        row[1:8:2] = torch.cos(2 * math.pi * phi)
        row[8] = duty; row[9] = f / 4.0
        return row
    clock_perm = torch.tensor((2, 3, 0, 1, 6, 7, 4, 5, 8, 9))
    lead_l = clock_row((0.0, 0.1, 0.6, 0.5))
    lead_r = clock_row((0.1, 0.0, 0.5, 0.6))
    assert torch.allclose(lead_l[clock_perm], lead_r, atol=1e-6)
    print("gallop (0,.1,.6,.5) mirrors to (.1,0,.5,.6): OK")
    # A bound (0,0,.5,.5) is mirror-invariant
    b = clock_row((0.0, 0.0, 0.5, 0.5))
    assert torch.allclose(b[clock_perm], b, atol=1e-6)
    print("bound (0,0,.5,.5) is mirror-invariant: OK")


if __name__ == "__main__":
    main()
