"""Where does a wrapped teacher equal its base exactly? (1 Dec, vector teacher X4 against m13.)
Random histories, command the same in all six frames. Prints the largest action difference per command family.
Usage: python teacher_eq.py <base_jit> <teacher_jit> """
import sys

import torch

m = torch.jit.load(sys.argv[1], map_location="cpu")
t = torch.jit.load(sys.argv[2], map_location="cpu")
torch.manual_seed(0)
N = 4096
with torch.no_grad():
    x = torch.randn(N, 360) * 0.5
    x[:, 0:18:3] = torch.rand(N, 1) * 7.0 - 1.0
    x[:, 1:18:3] = 0.0
    x[:, 2:18:3] = 0.0
    print(f"straight commands -1..6, no yaw / sideways:        max |teacher - base| = {float((t(x) - m(x)).abs().max()):.2e}")
    x[:, 2:18:3] = (torch.rand(N, 1) - 0.5) * 0.4
    x[:, 1:18:3] = (torch.rand(N, 1) - 0.5) * 0.2
    print(f"the same with |yaw| <= 0.2 and |vy| <= 0.1:         max |teacher - base| = {float((t(x) - m(x)).abs().max()):.2e}")
    x[:, 0:18:3] = 0.0
    x[:, 1:18:3] = (torch.rand(N, 1) - 0.5) * 2.0
    x[:, 2:18:3] = (torch.rand(N, 1) - 0.5) * 2.0
    print(f"on the spot, any yaw / sideways:                    max |teacher - base| = {float((t(x) - m(x)).abs().max()):.2e}")
    x[:, 0:18:3] = -(torch.rand(N, 1))
    print(f"reverse 0..-1, any yaw / sideways:                  max |teacher - base| = {float((t(x) - m(x)).abs().max()):.2e}")
    x[:, 0:18:3] = 6.5
    x[:, 1:18:3] = 0.0
    x[:, 2:18:3] = 0.0
    x7 = x.clone()
    x7[:, 0:18:3] = 7.0
    print(f"asked 6.5 against the base at 7 (straight):         max difference       = {float((t(x) - m(x7)).abs().max()):.2e}")
    x[:, 0:18:3] = 3.0
    x[:, 2:18:3] = 0.5
    print(f"(3, 0, 0.5), must differ:                           max |teacher - base| = {float((t(x) - m(x)).abs().max()):.2e}")
