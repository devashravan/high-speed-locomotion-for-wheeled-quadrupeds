"""Parameter count of a deployed policy (TorchScript) and, if given, of the training checkpoint (actor / critic).
Usage: count_params.py <model_jit.pt> [<model.pt>]"""
import os
import sys

import torch

jit = torch.jit.load(sys.argv[1], map_location="cpu")
ps = list(jit.named_parameters())
bs = list(jit.named_buffers())
n = sum(p.numel() for _, p in ps)
print(f"deployed policy {os.path.basename(sys.argv[1])}: {n:,} parameters ({n * 4 / 1e6:.2f} MB as float32), "
      f"{sum(b.numel() for _, b in bs):,} buffer values, file {os.path.getsize(sys.argv[1]) / 1e6:.2f} MB")
groups = {}
for name, p in ps:
    top = ".".join(name.split(".")[:2])
    groups[top] = groups.get(top, 0) + p.numel()
for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
    print(f"   {k:40s} {v:>10,}")
for name, p in ps:
    if p.dim() == 2:
        print(f"   layer {name:45s} {tuple(p.shape)}")
if len(sys.argv) > 2:
    ck = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
    for key in ck:
        sd = ck[key]
        if isinstance(sd, dict) and sd and all(hasattr(v, "numel") for v in sd.values()):
            print(f"checkpoint '{key}': {sum(v.numel() for v in sd.values()):,} values in {len(sd)} tensors")
