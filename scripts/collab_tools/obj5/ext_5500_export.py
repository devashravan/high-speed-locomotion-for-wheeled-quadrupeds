"""Export the team lead's model_5500.pt (raw rsl_rl checkpoint, same actor shapes as ours: mlp 363 -> 16, estimator 324 -> 3)
to an evaluator TorchScript by loading its actor weights into a copy of our m26 @6000 jit (same architecture).
Parity check of the method first: m26's own raw model_6000.pt loaded into the same jit must reproduce model_6000_jit.pt."""
import os
import shutil
import torch

R = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m26_6000"
X = r"D:\inter iit\collab\obj5\ext_5500\model_5500.pt"
OUT = r"D:\inter iit\collab\obj5\pk\x5500"


def load_into(jit_path, raw_path):
    j = torch.jit.load(jit_path, map_location="cpu")
    sd = torch.load(raw_path, map_location="cpu", weights_only=True)["actor_state_dict"]
    jsd = j.state_dict()
    missing = [k for k in jsd if k not in sd]
    shapes = [(k, tuple(jsd[k].shape), tuple(sd[k].shape)) for k in jsd if k in sd and jsd[k].shape != sd[k].shape]
    assert not shapes, shapes
    new = {k: (sd[k] if k in sd else v) for k, v in jsd.items()}
    j.load_state_dict(new)
    return j, missing, [k for k in sd if k not in jsd]


ref = torch.jit.load(os.path.join(R, "model_6000_jit.pt"), map_location="cpu")
print("jit keys:", list(ref.state_dict().keys()))
j6, miss, extra = load_into(os.path.join(R, "model_6000_jit.pt"), os.path.join(R, "model_6000.pt"))
print("jit keys not in raw:", miss, "| raw keys not in jit:", extra)
x = torch.randn(256, 360) * 0.5
with torch.no_grad():
    ref2 = torch.jit.load(os.path.join(R, "model_6000_jit.pt"), map_location="cpu")
    print("parity m26 raw -> jit vs packaged jit: max |diff|", float((j6(x) - ref2(x)).abs().max()))
jx, miss, extra = load_into(os.path.join(R, "model_6000_jit.pt"), X)
os.makedirs(OUT, exist_ok=True)
torch.jit.save(jx, os.path.join(OUT, "final.pt"))
shutil.copy(os.path.join(R, "deploy.yaml"), os.path.join(OUT, "deploy.yaml"))
with torch.no_grad():
    print("x5500 vs m26 @6000 on random inputs: mean |diff|", float((jx(x) - ref2(x)).abs().mean()))
print("saved", OUT)
