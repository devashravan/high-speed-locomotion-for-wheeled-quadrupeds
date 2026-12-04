"""Objective 5 step 1 follow-up (4 Dec): delay-compensating wrapper (Smith-predictor style) around g1. The newest frame's
leg joint positions are extrapolated by joint velocity x DT (a guess of where the legs will be when the command arrives,
for a command delay of DT); everything else in the observation is unchanged. DT = 0 gives g1 exactly.
Usage: python pred.py <parent_jit> <out_jit> DT"""
import sys
import torch


class Pred(torch.nn.Module):
    def __init__(self, base, dt: float):
        super().__init__()
        self.base = base
        self.dt = dt
        self.register_buffer("legs", torch.tensor([i for i in range(16) if i % 4 != 3], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dt == 0.0:
            return self.base(x)
        x2 = x.clone()
        jp_new = x[:, 134:150].clone()
        jv_new = x[:, 230:246] / 0.05
        jp_new[:, self.legs] = jp_new[:, self.legs] + jv_new[:, self.legs] * self.dt
        x2[:, 134:150] = jp_new
        return self.base(x2)


if __name__ == "__main__":
    m = torch.jit.script(Pred(torch.jit.load(sys.argv[1], map_location="cpu"), float(sys.argv[3])))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
