"""D.5 step 0b (28 Nov): no-training test of a longer wheelbase in the dash. NOT a deployable policy.
The base policy + a constant thigh offset that moves the front wheels forward by <front_mm> and the rear wheels back by
<rear_mm> (mm at the axle, converted with the model's own d(wheel x)/d(thigh angle) at hip 0 / thigh 0.8 / calf -1.5,
printed). Same gate as hip_wrap.py: only above 3 m/s (policy's own estimate), straight command, |roll| small, 2 s after
the start; 100 ms low-pass, 0.6 rad/s slew. Hips, calves and wheels untouched. Thigh action scale 0.25.
Usage (Mars): thigh_wrap.py <in_jit> <out_jit> <front_mm> <rear_mm>"""
import math
import os
import sys
from typing import List

import mujoco
import torch

THIGH = [1, 5, 9, 13]               # FL, FR, RL, RR thigh action columns
SCALE = 0.25


class ThighShift(torch.nn.Module):
    def __init__(self, base, df: float, dr: float):
        super().__init__()
        self.base = base
        self.slices: List[List[int]] = [[int(a), int(b)] for a, b in base.slices]
        self.target = torch.tensor([df, df, dr, dr])
        self.col: List[int] = [1, 5, 9, 13]
        self.scale = SCALE
        self.dt, self.tau, self.rate = 0.02, 0.10, 0.6
        self.register_buffer("d", torch.zeros(4))
        self.register_buffer("t_on", torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        parts: List[torch.Tensor] = []
        for ab in self.slices:
            parts.append(x[:, ab[0]:ab[1]])
        v = self.base.estimator(torch.cat(parts, -1))[0, 0]
        cx, cy, cw = x[0, 15], x[0, 16], x[0, 17]
        if bool((cx > 0.1).item()):
            self.t_on.add_(self.dt)
        else:
            self.t_on.zero_()
        roll = torch.rad2deg(torch.asin(torch.clamp(torch.abs(x[0, 52]), 0.0, 1.0)))
        g = torch.clamp(v - 3.0, 0.0, 1.0) \
            * torch.clamp(1.0 - torch.abs(cy) / 0.2, 0.0, 1.0) * torch.clamp(1.0 - torch.abs(cw) / 0.3, 0.0, 1.0) \
            * torch.clamp((12.0 - roll) / 7.0, 0.0, 1.0) * torch.clamp((self.t_on[0] - 2.0) / 0.5, 0.0, 1.0)
        d_raw = g * self.target
        step = torch.clamp((d_raw - self.d) * self.dt / self.tau, -self.rate * self.dt, self.rate * self.dt)
        self.d.add_(step)
        out = a.clone()
        for n in range(4):
            out[0, self.col[n]] = a[0, self.col[n]] + self.d[n] / self.scale
        return out


def dx_dthigh():
    """d(wheel-centre x in the base frame) / d(thigh angle), front and rear, at a running posture (rad -> m)."""
    rith = os.path.expanduser("~/claude_stab/rith")
    m = mujoco.MjModel.from_xml_path(os.path.join(rith, "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"))
    d = mujoco.MjData(m)
    out = []
    for leg in ("FL", "RL"):
        adr = {p: m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{p}_joint")]
               for p in ("hip", "thigh", "calf")}
        wb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel")
        xs = []
        for th in (0.79, 0.81):
            d.qpos[:] = m.qpos0
            d.qpos[adr["thigh"]], d.qpos[adr["calf"]] = th, -1.5
            mujoco.mj_kinematics(m, d)
            R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
            xs.append(float((R.T @ (d.xpos[wb] - p))[0]))
        out.append((xs[1] - xs[0]) / 0.02)
    return out


if __name__ == "__main__":
    src, dst, f_mm, r_mm = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    kf, kr = dx_dthigh()
    df, dr = (f_mm / 1000.0) / kf, (-r_mm / 1000.0) / kr          # front forward (+x), rear backward (-x)
    assert abs(df) < 0.35 and abs(dr) < 0.35, (df, dr)
    base = torch.jit.load(src, map_location="cpu")
    m = torch.jit.script(ThighShift(base, df, dr))
    x = torch.zeros(1, 360)
    with torch.no_grad():
        same = bool(torch.allclose(base(x.clone()), m(x.clone())))
    torch.jit.save(m, dst)
    print(f"saved {dst}  dx/dthigh front {kf:+.3f} rear {kr:+.3f} m/rad | thigh offset front {math.degrees(df):+.1f} deg "
          f"rear {math.degrees(dr):+.1f} deg | standing input identical: {same}")
