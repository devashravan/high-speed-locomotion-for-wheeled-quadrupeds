"""Inspect a TorchScript policy: submodules, methods, forward code. Usage: jit_inspect.py <jit>"""
import sys

import torch

m = torch.jit.load(sys.argv[1], map_location="cpu")
print("type:", m.original_name)
for name, sub in m.named_children():
    print("child:", name, sub.original_name)
    for n2, s2 in sub.named_children():
        print("   ", n2, s2.original_name)
print("methods:", [x for x in dir(m) if not x.startswith("_")][:40])
print("---- forward code ----")
print(m.code[:4000])
for name, sub in m.named_children():
    try:
        print(f"---- {name}.code ----")
        print(sub.code[:2500])
    except Exception as e:                                  # noqa: BLE001
        print(name, "no code", e)
