import math
from pathlib import Path

import mujoco
import numpy as np
import torch

from xterra_loco.mjlab.tg.kinematics import (
    SIDE, SOFT_HI, SOFT_LO, gravity_aligned_to_body, leg_fk, leg_ik,
)

XML = Path(__file__).resolve().parents[1] / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
LEGS = ("FL", "FR", "RL", "RR")
DEFAULT_Q = torch.tensor([[0.0, 0.65, -1.44]] * 2 + [[0.0, 0.87, -1.37528]] * 2)


def _random_q(n, gen):
    u = torch.rand(n, 4, 3, generator=gen, dtype=torch.float64)
    return (SOFT_LO + u * (SOFT_HI - SOFT_LO)).double()


def test_ik_round_trip():
    q = _random_q(1000, torch.Generator().manual_seed(0))
    p = leg_fk(q)
    q2 = leg_ik(p)
    assert (leg_fk(q2) - p).abs().max() < 1e-6


def test_fk_matches_mujoco():
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    qadr = {n: model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in (f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf"))}
    sid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{l}_axle") for l in LEGS]
    bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{l}_hip_link") for l in LEGS]
    q = _random_q(200, torch.Generator().manual_seed(1))
    ref = np.zeros((200, 4, 3))
    for i in range(200):
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        for k, l in enumerate(LEGS):
            for m, j in enumerate(("hip", "thigh", "calf")):
                data.qpos[qadr[f"{l}_{j}_joint"]] = q[i, k, m].item()
        mujoco.mj_kinematics(model, data)
        for k in range(4):
            ref[i, k] = data.site_xpos[sid[k]] - data.xpos[bid[k]]
    err = (leg_fk(q) - torch.from_numpy(ref)).abs().max()
    assert err < 1e-9


def test_default_pose():
    p = leg_fk(DEFAULT_Q[None])[0]
    assert torch.allclose(p[..., 0], torch.tensor([0.0056, 0.0056, -0.0842, -0.0842]), atol=1e-3)
    assert torch.allclose(p[..., 2], torch.full((4,), -0.3545), atol=1e-3)


def test_ik_never_nan():
    gen = torch.Generator().manual_seed(2)
    d = torch.randn(500, 4, 3, generator=gen)
    d = d / d.norm(dim=-1, keepdim=True)
    p_bad = torch.cat([d * 0.05, d * 0.8])
    p_bad = torch.cat([p_bad, torch.zeros(1, 4, 3)])
    assert torch.isfinite(leg_ik(p_bad)).all()


def test_gravity_aligned_identity_and_pitch():
    p = torch.tensor([[0.0, 0.14, -0.3545]]).repeat(1, 4, 1).reshape(1, 4, 3)
    g0 = torch.tensor([[0.0, 0.0, -1.0]])
    assert torch.allclose(gravity_aligned_to_body(p, g0), p, atol=1e-7)
    a = math.radians(10.0)
    g = torch.tensor([[-math.sin(a), 0.0, -math.cos(a)]])
    out = gravity_aligned_to_body(p, g)
    assert abs(abs(out[0, 0, 0].item()) - 0.3545 * math.sin(a)) < 1e-4  # ~6.2 cm
    assert abs(out[0, 0, 1].item() - 0.14) < 1e-6
    assert torch.allclose(out.norm(dim=-1), p.norm(dim=-1), atol=1e-6)
