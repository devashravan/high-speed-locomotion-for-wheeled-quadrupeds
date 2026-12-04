"""Front-knee early-flexion trim (design review 253) around a policy jit (stateless). Per FRONT calf (action cols 2, 6), with the
observed absolute calf angle q (rad; obs q - default + default -1.44) and signed speed v (rad/s; + = extension):
    delta_q = -A x C((v - v0) / vw) x C((q + T v + q0) / qw),   C = clip(., 0, 1)
defaults A 0.12, v0 8, vw 2, T 0.08 (80 ms projection), q0 1.10, qw 0.24: as the projected angle approaches the -0.86
straight stop during fast extension, the target is moved toward flexion before the knee's braking authority is gone.
Action += delta_q / 0.25. Usage: python kfront.py <parent_jit> <out_jit> [A v0 vw T q0 qw]"""
import sys
import torch

DEF_FRONT = -1.44


class KFront(torch.nn.Module):
    def __init__(self, base, A: float, v0: float, vw: float, T: float, q0: float, qw: float):
        super().__init__()
        self.base = base
        self.A, self.v0, self.vw, self.T, self.q0, self.qw = A, v0, vw, T, q0, qw
        self.qd = DEF_FRONT
        self.register_buffer("kn", torch.tensor([2, 6], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        out = self.base(x)
        q = x[:, 9 * h:25 * h].reshape(n, h, 16)[:, h - 1].index_select(1, self.kn) + self.qd
        v = x[:, 25 * h:41 * h].reshape(n, h, 16)[:, h - 1].index_select(1, self.kn) * 20.0
        g = torch.clamp((v - self.v0) / self.vw, 0.0, 1.0) * torch.clamp((q + self.T * v + self.q0) / self.qw, 0.0, 1.0)
        out2 = out.clone()
        out2[:, self.kn] = out.index_select(1, self.kn) - self.A * g / 0.25
        return out2


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[3:]]
    defaults = [0.12, 8.0, 2.0, 0.08, 1.10, 0.24]
    p = a + defaults[len(a):]
    m = torch.jit.script(KFront(torch.jit.load(sys.argv[1], map_location="cpu"), *p))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], p)
