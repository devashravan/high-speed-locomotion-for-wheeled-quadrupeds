"""Objective 5 (4 Dec): "wheel-speed remap" wrapper, stateless TorchScript around a parent policy.
The parent decides when to start running from the wheel speeds it observes. With the wheel's actual max lowered from 40
to 33-35 rad/s the wheels never reach the speed at which it starts. The wrapper shows the parent a wheel world stretched
back to the old one, and maps its wheel commands the other way:
    shown speed   = f(true speed)            (all 6 frames of wheel joint velocity)
    shown last a. = f(5 x true action) / 5   (wheel entries of last_action, so the parent's own history is consistent)
    true command  = f^-1(5 x parent action) / 5
f(u) = u for |u| <= u1; beyond, a straight line through (u1, u1) and (wa, 40): the assumed new max wa maps to the old 40.
u1 = 0 gives a plain scale 40 / wa. b (rad/s) adds a constant to the true wheel target while commanded vx > 4.5 (more
wheel torque in the sprint); the last-action repair removes it again.
Usage: python wscale.py <parent_jit> <out_jit> wa u1 [b]"""
import sys
import torch


class WScale(torch.nn.Module):
    def __init__(self, base, wa: float, u1: float, b: float):
        super().__init__()
        self.base = base
        self.u1 = u1
        self.k = (40.0 - u1) / (wa - u1)
        self.b = b
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))

    def f(self, u: torch.Tensor) -> torch.Tensor:
        a = u.abs()
        return torch.sign(u) * torch.where(a > self.u1, self.u1 + self.k * (a - self.u1), a)

    def finv(self, u: torch.Tensor) -> torch.Tensor:
        a = u.abs()
        return torch.sign(u) * torch.where(a > self.u1, self.u1 + (a - self.u1) / self.k, a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        g = (torch.clamp((x[:, 3 * (h - 1)] - 4.5) / 0.5, 0.0, 1.0) * self.b).unsqueeze(1)      # sprint bias, rad/s
        x2 = x.clone()
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        la = x[:, 41 * h:57 * h].reshape(n, h, 16).clone()
        jv[:, :, self.wh] = self.f(jv[:, :, self.wh] * 20.0) / 20.0
        la[:, :, self.wh] = self.f(la[:, :, self.wh] * 5.0 - g.unsqueeze(1)) / 5.0
        x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
        x2[:, 41 * h:57 * h] = la.reshape(n, -1)
        out = self.base(x2)
        out2 = out.clone()
        out2[:, self.wh] = (self.finv(out[:, self.wh] * 5.0) + g) / 5.0
        return out2


def build(parent, out, wa, u1, b=0.0):
    m = torch.jit.script(WScale(torch.jit.load(parent, map_location="cpu"), wa, u1, b))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    build(a[1], a[2], float(a[3]), float(a[4]), float(a[5]) if len(a) > 5 else 0.0)
    print("saved", a[2])
