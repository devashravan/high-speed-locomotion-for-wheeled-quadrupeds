"""Actor parameter displacement from the parent (ChatGPT round 19 diagnostic). Usage: actor_drift.py <ckpt.pt> <parent.pt>"""
import sys

import torch

a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["actor_state_dict"]
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["actor_state_dict"]
keys = [k for k in a if k in b and a[k].shape == b[k].shape and a[k].is_floating_point()]
mx = max((a[k] - b[k]).abs().max().item() for k in keys)
num = sum(((a[k] - b[k]) ** 2).sum().item() for k in keys) ** 0.5
den = sum((b[k] ** 2).sum().item() for k in keys) ** 0.5
print(f"actor drift: max |dw| {mx:.2e}, relative L2 {num / den:.2e}")
