"""W-aware teachers on m22 (4 Dec, m28 plan step A). The wheel limit W is privileged: a constant buffer here (one
package per W for the evaluator); in training the same maths runs in the label pipeline with W per transition
(see patch_m28.py, which imports teach_core from this file's logic).

Wheel speeds in the policy input: joint_vel block (terms 3 3 3 16 16 16 3, history h frames, term-major), x 0.05.

modes
  0  T0: view x 40/W on every frame (the friend's teacher, ww1)
  1  T1: ramped view, per frame and wheel  f(w) = 1 + (40/W - 1) * ramp(w / W; r0, r1)
  2  T2: T1 + wheel effort mapped to the real wheel. m22's request as a fraction of the DC limit at the speed it was
         shown, rho = 0.5 (t - w_seen) / L(w_seen), L(w) = 14 (1 - w / 45), is re-issued on the real wheel:
         t_real = w + 2 rho L(w); rho capped at rho_max (<= 0 = no cap); only forward drive (rho > 0) is remapped
  3  T3: T1 + plain cap: t <= w + alpha L(w) / 0.5 (forward drive, w > 5 rad/s)
Usage: python wteach.py <parent_jit> <out_jit> W mode [r0 r1 rho_max_or_alpha]"""
import sys
import torch


def ramp(x, lo: float, hi: float):
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


def dc_lim(w):
    return 14.0 * torch.clamp(1.0 - w / 45.0, 0.05, 1.0)


class WTeach(torch.nn.Module):
    def __init__(self, base, W: float, mode: int, r0: float, r1: float, k: float):
        super().__init__()
        self.base = base
        self.W, self.mode, self.r0, self.r1, self.k = W, mode, r0, r1, k
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        w = jv[:, :, self.wh] * 20.0                                  # rad/s, (n, h, 4)
        g = 40.0 / self.W
        if self.mode == 0:
            f = torch.full_like(w, g)
        else:
            f = 1.0 + (g - 1.0) * ramp(w.abs() / self.W, self.r0, self.r1)
        ws = w * f
        jv[:, :, self.wh] = ws / 20.0
        x2 = x.clone()
        x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
        out = self.base(x2)
        if self.mode < 2:
            return out
        t = 5.0 * out.index_select(1, self.wh)
        wn = w[:, h - 1]
        if self.mode == 2:
            wsn = ws[:, h - 1]
            rho = 0.5 * (t - wsn) / dc_lim(wsn)
            if self.k > 0.0:
                rho = torch.clamp(rho, max=self.k)
            t2 = torch.where(rho > 0.0, wn + 2.0 * rho * dc_lim(wn), t)
        else:
            t2 = torch.where(wn > 5.0, torch.minimum(t, wn + self.k * dc_lim(wn) / 0.5), t)
        out2 = out.clone()
        out2[:, self.wh] = torch.clamp(t2, -45.0, 45.0) / 5.0
        return out2


def build(parent, out, W, mode, r0=0.80, r1=0.95, k=0.0):
    m = torch.jit.script(WTeach(torch.jit.load(parent, map_location="cpu"), float(W), int(mode), float(r0), float(r1), float(k)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv[3:]
    build(sys.argv[1], sys.argv[2], float(a[0]), int(float(a[1])), *[float(v) for v in a[2:]])
    print("saved", sys.argv[2], a)
