"""Combined posture teacher (25 Nov): LaunchTeacher(both: front-forward + pitch feedback) around HipTeacher(rear /
front hip correction) around W2A. No-training diagnostic. Usage:
combo_teacher.py <in_jit> <out_jit> <kF> <dF> <kR> <dR> <kp> <cap_deg> <zcap>"""
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hip_wrap import HipTeacher            # noqa: E402
from launch_teacher import LaunchTeacher   # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
kf, df, kr, dr, kp, cap, zc = (float(v) for v in sys.argv[3:10])
base = torch.jit.load(src, map_location="cpu")
hip = torch.jit.script(HipTeacher(base, kf, df, kr, dr))
m = torch.jit.script(LaunchTeacher(hip, 4, 0.0, kp, cap, zc))
x = torch.zeros(1, 360)
with torch.no_grad():
    same = bool(torch.allclose(base(x.clone()), m(x.clone())))
torch.jit.save(m, dst)
print(f"saved {dst} hip F {kf}/{df} R {kr}/{dr} launch kp {kp} cap {cap} zcap {zc} | standing input identical: {same}")
