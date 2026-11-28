"""Mars checks for W2A (no GPU, no env): task builds; algorithm class set; f_inv / relabel behave (per-frame remap,
other columns untouched); teacher-on-relabelled-obs equals the exported calibration wrapper on the same input.
Run with PYTHONPATH=~/claude_stab XT_STAGE=5."""
import os

import torch
from tensordict import TensorDict

import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.rl.relabel_bc import f_inv, relabel

T = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A"
c = load_env_cfg(T)
r = load_rl_cfg(T)
print("task ok | cmd", type(c.commands["twist"]).__name__, "| algo", r.algorithm.class_name, "| save", r.save_interval,
      "| extra rewards", [k for k in c.rewards if k.startswith("a21_")])
print("f_inv", [f"{a:.2f}->{b:.2f}" for a, b in zip([-1, 0.3, 2.5, 4.0, 5.5, 6.5], f_inv(torch.tensor([-1, 0.3, 2.5, 4.0, 5.5, 6.5])).tolist())])
x = torch.randn(4, 360)
x[:, 0:18:3] = torch.tensor([3.0, 3.0, 3.0, 3.5, 3.5, 4.0])
y = relabel(TensorDict({"actor": x}, batch_size=[4]))["actor"]
print("frames", [round(v, 2) for v in y[0, 0:18:3].tolist()], "| other cols untouched:",
      bool(torch.equal(torch.cat([x[:, 1:18:3], x[:, 2:18:3], x[:, 18:]], 1), torch.cat([y[:, 1:18:3], y[:, 2:18:3], y[:, 18:]], 1))))
# exported-cal parity: cal wrapper (collab cal_wrap) vs plain jit on relabelled input
J = os.path.expanduser("~/claude_stab/ckpt/pkg_a20g_c55/model_395_jit.pt")
C = os.path.expanduser("~/claude_stab/ckpt/pkg_a20g_cal/model_395_jit.pt")
base, cal = torch.jit.load(J, map_location="cpu"), torch.jit.load(C, map_location="cpu")
x[:, 0:18:3] = torch.tensor([3.0, 3.2, 3.6, 4.1, 4.9, 5.6])
with torch.no_grad():
    d = (cal(x.clone()) - base(relabel(TensorDict({"actor": x.clone()}, batch_size=[4]))["actor"])).abs().max()
print("cal wrapper vs base(relabel(x)) max |diff|:", float(d))
