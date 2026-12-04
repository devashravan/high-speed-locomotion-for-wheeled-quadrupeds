"""Objective 5 (4 Dec): "old wheel world" wrapper, stateless TorchScript around a parent policy trained with the 40 rad/s
wheel. Makes the new wheel (actual max 33-35 rad/s = higher joint damping) look and respond like the old one:
  1. shows the parent wheel speeds stretched by k (all 6 frames):            w_shown = k x w_true
  2. reads the wheel TORQUE the parent meant in its world (wheel loop gain 0.5):   tau = 0.5 x (target_shown - w_shown)
  3. asks the real wheel for that torque plus the extra loss of the new wheel:
         target_true = w_true + (tau + c x w_true) / 0.5,       c = added wheel damping (N.m per rad/s)
  4. repairs the wheel entries of last_action so the parent sees its own earlier outputs
         a_shown = a_true + (k - 1 - 2 c) x w_prev / 5          (w_prev = wheel speed of the previous frame).
k = 40 / W reproduces the old gait with every wheel speed scaled by W / 40; a smaller k lets the stance wheels run
closer to (or above) the new max, where they stop pushing and start to drag. gate: applied fully above u1 rad/s of shown
wheel speed, faded in from u0 (0 / 0 = everywhere).
Usage: python weq.py <parent_jit> <out_jit> k c [u0 u1]"""
import sys
import torch


class WEq(torch.nn.Module):
    def __init__(self, base, k: float, c: float, u0: float, u1: float, cap: float = 0.0):
        super().__init__()
        self.base = base
        self.k = k
        self.c = c
        self.u0 = u0
        self.u1 = u1
        self.cap = cap
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        la = x[:, 41 * h:57 * h].reshape(n, h, 16).clone()
        w = jv[:, :, self.wh] * 20.0                                             # true wheel speeds, rad/s, (n, h, 4)
        if self.u1 > 0:
            s = torch.clamp((w.abs().mean(2, keepdim=True) - self.u0) / (self.u1 - self.u0), 0.0, 1.0)   # per frame
        else:
            s = torch.ones_like(w[:, :, :1])
        ke = 1.0 + (self.k - 1.0) * s
        ce = self.c * s
        wprev = torch.cat([w[:, :1], w[:, :-1]], 1)
        sprev = torch.cat([s[:, :1], s[:, :-1]], 1)
        jv[:, :, self.wh] = ke * w / 20.0
        la[:, :, self.wh] = la[:, :, self.wh] + ((self.k - 1.0) * sprev - 2.0 * self.c * sprev) * wprev / 5.0
        x2 = x.clone()
        x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
        x2[:, 41 * h:57 * h] = la.reshape(n, -1)
        out = self.base(x2)
        wn = w[:, h - 1]
        tgt = 5.0 * out[:, self.wh] - (ke[:, h - 1] - 1.0 - 2.0 * ce[:, h - 1]) * wn
        if self.cap > 0:        # wheel request <= cap x DC limit at the observed speed (forward driving only)
            lim = self.cap * 14.0 * torch.clamp(1.0 - wn / 45.0, 0.0, 2.0)
            tgt = torch.where(wn > 5.0, torch.minimum(tgt, wn + lim / 0.5), tgt)
        out2 = out.clone()
        out2[:, self.wh] = torch.clamp(tgt, -45.0, 45.0) / 5.0
        return out2


def build(parent, out, k, c, u0=0.0, u1=0.0, cap=0.0):
    m = torch.jit.script(WEq(torch.jit.load(parent, map_location="cpu"), k, c, u0, u1, cap))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    build(a[1], a[2], float(a[3]), float(a[4]), float(a[5]) if len(a) > 5 else 0.0, float(a[6]) if len(a) > 6 else 0.0, float(a[7]) if len(a) > 7 else 0.0)
    print("saved", a[2])
