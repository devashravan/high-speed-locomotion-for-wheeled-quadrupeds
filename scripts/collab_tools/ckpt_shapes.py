"""Print the tensor shapes stored in a training checkpoint (.pt) and the input / output widths of its exported
TorchScript policy, to state the network dimensions from the files themselves. Usage: ckpt_shapes.py <model.pt> [<jit.pt>]"""
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("top-level keys:", list(ck.keys()) if isinstance(ck, dict) else type(ck))
for name, sd in (ck.items() if isinstance(ck, dict) else []):
    if isinstance(sd, dict) and sd and all(hasattr(v, "shape") for v in sd.values()):
        n = sum(int(v.numel()) for v in sd.values())
        print(f"\n== {name}: {len(sd)} tensors, {n} parameters")
        for k, v in sd.items():
            print(f"   {k:60s} {tuple(v.shape)}")
    elif not isinstance(sd, dict):
        print(f"\n== {name}: {sd if not hasattr(sd, 'shape') else tuple(sd.shape)}")
if len(sys.argv) > 2:
    m = torch.jit.load(sys.argv[2], map_location="cpu")
    for w in (360, 60, 372, 432):
        try:
            y = m(torch.zeros(1, w))
            print(f"\njit: input (1, {w}) -> output {tuple(y.shape)}")
            break
        except Exception as e:                               # noqa: BLE001
            print(f"jit: input width {w} rejected ({type(e).__name__})")
