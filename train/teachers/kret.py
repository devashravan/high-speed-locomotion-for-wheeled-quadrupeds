"""Rear-knee "earlier return" trim (design review 249's lever, re-implemented here to verify it). Stateless wrapper around a jit.
During fast, late FLEXION of a rear knee, add extension to its position target so the swing turns around earlier and
spends less time driving at 11-12.2 rad/s (where the knee's >= 95 % samples are):
    target += A x clip((-q - q0) / qw, 0, 1) x clip((-dq - v0) / vw, 0, 1)        [rad]
q = observed signed calf angle (rad from joint zero; obs gives q - default), dq = observed calf speed (rad/s; flexion < 0).
design review 249 used A 0.10-0.20, q0 1.45, qw 0.20, v0 8, vw 2. Action units: a += delta / 0.25.
Usage: python kret.py <parent_jit> <out_jit> A [q0 qw v0 vw]"""
import sys
import torch

DEF_REAR = -1.37528


class KRet(torch.nn.Module):
    def __init__(self, base, A: float, q0: float, qw: float, v0: float, vw: float):
        super().__init__()
        self.base = base
        self.A, self.q0, self.qw, self.v0, self.vw = A, q0, qw, v0, vw
        self.qd = DEF_REAR
        self.register_buffer("kn", torch.tensor([10, 14], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        out = self.base(x)
        qr = x[:, 9 * h:25 * h].reshape(n, h, 16)[:, h - 1].index_select(1, self.kn)
        dq = x[:, 25 * h:41 * h].reshape(n, h, 16)[:, h - 1].index_select(1, self.kn) * 20.0
        q = qr + self.qd
        s = torch.clamp((-q - self.q0) / self.qw, 0.0, 1.0) * torch.clamp((-dq - self.v0) / self.vw, 0.0, 1.0)
        out2 = out.clone()
        out2[:, self.kn] = out.index_select(1, self.kn) + self.A * s / 0.25
        return out2


def build(parent, out, A, q0=1.45, qw=0.20, v0=8.0, vw=2.0):
    m = torch.jit.script(KRet(torch.jit.load(parent, map_location="cpu"), float(A), float(q0), float(qw), float(v0), float(vw)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv[3:]
    build(sys.argv[1], sys.argv[2], *a)
    print("saved", sys.argv[2], a)
