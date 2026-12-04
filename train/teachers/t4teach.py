"""T4 teacher (4 Dec): decide WHEN to show m22 "wheels flat out" from a SPEED DEFICIT (command minus estimated body
speed), not from the wheel speed. Screen facts that motivate it (wteach_screen.log, wteach_screen2.log):
  - any view that depends only on wheel speed (T0 x40/W, T1 ramps 0.60-0.95) gives cmd 3 = 2.48 at W 33 and 2.10 at
    W 28: once the wheel is at its limit, wheel speed carries no body-speed information;
  - the wheel-rim speed proxy (g1's def) saturates at ~2.6-2.8 m/s; m22's own estimator v_hat follows true speed up to
    ~4.3 m/s (vhat_calib.py: bins 0-4.5 m/s, std 0.10-0.34) and is calibrated here with those bins.
The deficit d = cmd_vx - calib(v_hat), v_hat = m22's estimator on the TRUE observation (columns 18:342).

mode 0 (T4a, g1 structure, W not needed):
  s_sat = ramp(rho; r0, r0 + 0.15) x ramp(d; d0, d0 + 0.5) x (1 - ramp(acc; a0, a0 + 10))
  s_str = ramp(swing; q0, q0 + 0.1) x ramp(cmd; 2.5, 3.0) x ramp(d; d0 - 0.5, d0)        (stride held while not ahead)
  s = max(s_sat, s_str);  shown wheel speed = w + s x max(w_eng - window-mean wheel speed, 0)
mode 1 (T4b, W-proportional view like the friend's teacher, W privileged): same s;  shown = w x (1 + (40/W - 1) s)
mode 2 (T5, speed-consistent view): shown level = max(min(calib(v_hat) / 0.086, 40) x ramp(cmd; 2.5, 3), s x w_eng),
  applied as an offset over the window (only when the level is > 0); W not needed
Wheel targets pass through; optional cap: forward drive request <= cap x DC limit (cap 0 = none).
Usage: python t4teach.py <m22_wrapper_jit (pk/id)> <out_jit> mode W d0 [cap]"""
import sys
import torch

KNOTS = [(0.0, 0.0), (0.216, 0.267), (0.766, 0.842), (1.247, 1.319), (1.827, 2.063), (2.196, 2.574), (2.756, 2.97),
         (3.26, 3.501), (3.761, 4.08), (4.261, 4.741), (4.845, 6.016), (5.254, 6.284), (5.616, 6.387)]


def ramp(x, lo: float, hi: float):
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


class T4(torch.nn.Module):
    def __init__(self, base, mode: int, W: float, d0: float, cap: float, kfb: float = 0.0):
        super().__init__()
        self.base = base
        self.mode, self.W, self.d0, self.cap, self.kfb = mode, W, d0, cap, kfb
        self.w_eng, self.r0, self.a0, self.q0 = 37.0, 0.6, 5.0, 0.20
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("th", torch.tensor([1, 5, 9, 13], dtype=torch.long))
        self.register_buffer("kx", torch.tensor([k[0] for k in KNOTS]))
        self.register_buffer("ky", torch.tensor([k[1] for k in KNOTS]))

    def calib(self, v):
        out = v + (self.ky[-1] - self.kx[-1])                      # above the last knot: constant offset
        for i in range(int(self.kx.shape[0]) - 1, 0, -1):
            x0, x1, y0, y1 = self.kx[i - 1], self.kx[i], self.ky[i - 1], self.ky[i]
            seg = y0 + (v - x0) * (y1 - y0) / (x1 - x0)
            out = torch.where(v <= x1, seg, out)
        return torch.where(v <= self.kx[0], v, out)

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        w = x[:, 25 * h:41 * h].reshape(n, h, 16).index_select(2, self.wh) * 20.0
        la = x[:, 41 * h:57 * h].reshape(n, h, 16).index_select(2, self.wh) * 5.0
        jp = x[:, 9 * h:25 * h].reshape(n, h, 16).index_select(2, self.th)
        cmd = x[:, 3 * (h - 1)]
        wn = w[:, h - 1]
        req = 0.5 * (la[:, h - 1] - wn)
        lim = 14.0 * torch.clamp(1.0 - wn.abs() / 45.0, 0.05, 1.0)
        rho = (req / lim).mean(1)
        acc = (w[:, h - 1].mean(1) - w[:, 0].mean(1)) / (0.02 * (h - 1))
        vh = self.base.base.estimator(x[:, 18:342])[:, 0]
        d = cmd - self.calib(vh)
        swing = (jp.max(1)[0] - jp.min(1)[0]).mean(1)
        s_sat = ramp(rho, self.r0, self.r0 + 0.15) * ramp(d, self.d0, self.d0 + 0.5) * (1.0 - ramp(acc, self.a0, self.a0 + 10.0))
        s_str = ramp(swing, self.q0, self.q0 + 0.1) * ramp(cmd, 2.5, 3.0) * ramp(d, self.d0 - 0.5, self.d0)
        return torch.maximum(s_sat, s_str)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        s = self.gate(x).view(n, 1, 1)
        if self.kfb > 0.0:
            # T6 (no command threshold): continuous speed feedback on the COMMAND m22 is shown,
            # c' = clamp(c + kfb (c - calib(v_hat)), 0, 7), on every history frame; gate and view use the true command.
            vfb = self.calib(self.base.base.estimator(x[:, 18:342])[:, 0])
            c = x[:, 3 * (h - 1)]
            cs = torch.clamp(c + self.kfb * (c - vfb), 0.0, 7.0)
            cs = torch.where(c > 0.0, cs, c)
            xc = x.clone()
            for f in range(h):
                xc[:, 3 * f] = cs
            x_view = xc
        else:
            x_view = x
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        w = jv[:, :, self.wh] * 20.0
        if self.mode == 0:
            add = (s.view(n) * torch.clamp(self.w_eng - w.mean(dim=(1, 2)), min=0.0)).view(n, 1, 1).expand(n, h, 4)
            ws = w + add
        elif self.mode == 2:
            # T5 (speed-consistent view): show m22 the wheel speed it would see on its own 40 rad/s wheel at the
            # current (estimated) body speed, min(v / 0.086, 40), for commands > 2.5-3 m/s; the deficit gate's
            # "flat out" level s x w_eng only where that is higher (launch, rolling plateau below 3.1 m/s).
            vh = self.base.base.estimator(x[:, 18:342])[:, 0]
            cmd = x[:, 3 * (h - 1)]
            wv = torch.clamp(self.calib(vh) / 0.086, 0.0, 40.0) * ramp(cmd, 2.5, 3.0)
            lvl = torch.maximum(wv, s.view(n) * self.w_eng)
            add = (torch.clamp(lvl - w.mean(dim=(1, 2)), min=0.0) * (lvl > 0.0).to(w.dtype)).view(n, 1, 1).expand(n, h, 4)
            ws = w + add
        else:
            ws = w * (1.0 + (40.0 / self.W - 1.0) * s)
        jv[:, :, self.wh] = ws / 20.0
        x2 = x_view.clone()
        x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
        out = self.base(x2)
        if self.cap > 0.0:
            wn = w[:, h - 1]
            tgt = 5.0 * out.index_select(1, self.wh)
            lim = self.cap * 14.0 * torch.clamp(1.0 - wn / 45.0, 0.0, 2.0)
            tgt = torch.where(wn > 5.0, torch.minimum(tgt, wn + lim / 0.5), tgt)
            out = out.clone()
            out[:, self.wh] = torch.clamp(tgt, -45.0, 45.0) / 5.0
        return out


def build(parent, out, mode, W, d0, cap=0.0, kfb=0.0):
    m = torch.jit.script(T4(torch.jit.load(parent, map_location="cpu"), int(mode), float(W), float(d0), float(cap), float(kfb)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv[3:]
    build(sys.argv[1], sys.argv[2], int(float(a[0])), *[float(v) for v in a[1:]])
    print("saved", sys.argv[2], a)
