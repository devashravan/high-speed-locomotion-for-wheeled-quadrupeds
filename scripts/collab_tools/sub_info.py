"""Local (laptop venv with torch): facts about the submission files for the model card. Read-only.
usage: python sub_info.py <submission dir>"""
import hashlib
import sys
from pathlib import Path

import torch

d = Path(sys.argv[1])
for name in ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml"):
    p = d / name
    print(f"sha256 {name}: {hashlib.sha256(p.read_bytes()).hexdigest()}  ({p.stat().st_size} bytes)")
ts = torch.jit.load(str(d / "final.pt"), map_location="cpu").eval()
with torch.inference_mode():
    out = ts(torch.zeros(2, 360))
print("final.pt: TorchScript, obs 360 ->", tuple(out.shape), "finite", bool(torch.isfinite(out).all()))
ck = torch.load(str(d / "final_weights.pt"), map_location="cpu", weights_only=False)
print("final_weights.pt keys:", sorted(ck.keys()) if isinstance(ck, dict) else type(ck))
print("iteration:", ck.get("iter"))
for part in ("actor_state_dict", "critic_state_dict"):
    sd = ck.get(part)
    if sd is None:
        continue
    print(part)
    for k, v in sd.items():
        if hasattr(v, "shape") and (v.dim() == 2 or "std" in k or "mirror" in k):
            print(f"   {k:44s} {tuple(v.shape)}")
# the jit and the checkpoint must be the same network: compare the first actor layer if the jit exposes it
jsd = ts.state_dict()
hit = 0
for k, v in ck["actor_state_dict"].items():
    for jk, jv in jsd.items():
        if jv.shape == v.shape and v.dim() == 2 and torch.equal(jv.cpu(), v.cpu()):
            hit += 1
            break
n2 = sum(1 for v in ck["actor_state_dict"].values() if hasattr(v, "dim") and v.dim() == 2)
print(f"weight matrices of the checkpoint's actor found bit-identical inside final.pt: {hit} of {n2}")
