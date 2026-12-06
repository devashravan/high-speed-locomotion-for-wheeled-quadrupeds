"""Probe wrapper (no training), plan 47: add `delta` to the forward command a policy JIT observes (all 6 history
frames), only when the newest forward command is at least `cx` and the lateral / yaw commands are near zero.
Question it answers: does the policy hold back below what it can do (more speed when it believes the command is higher)?
Usage: cmd_wrap.py <in_jit> <out_jit> <delta m/s> [cx]"""
import sys

import torch


class CmdShift(torch.nn.Module):
    def __init__(self, base, delta: float, cx: float):
        super().__init__()
        self.base = base
        self.cx = cx
        m = torch.zeros(1, 360)
        for f in range(6):
            m[0, 3 * f] = delta            # command x of frame f (term-major: command 0-17, oldest first)
        self.register_buffer("add", m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = ((x[:, 15] >= self.cx) & (x[:, 16].abs() < 0.05) & (x[:, 17].abs() < 0.1)).to(x.dtype).unsqueeze(1)
        return self.base(x + g * self.add)


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = torch.jit.script(CmdShift(base, float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 5.0))
    x = torch.zeros(2, 360)
    assert torch.allclose(m(x), base(x))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], "delta", sys.argv[3])
