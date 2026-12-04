"""Launch gate on top of g1 (4 Dec, team lead: "if the command is 7 it has to stride ASAP").
g1 (gsat.py) fires its stride gate only after the wheels plateau (rho >= 0.6, deficit >= 2 m/s, wheel speed no longer
rising), which costs ~0.4-0.5 s of rolling at 2.2-2.7 m/s after a 0 -> 7 command step. This adds a third gate term:

  s_cmd = ramp(cmd vx; c0, c0 + 1) x ramp(def; 2.5, 3.0) x ramp(mean wheel speed now; wmin, wmin + 5)
  s     = max(s_sat, s_str, s_cmd)

so with a high command and a large speed deficit the parent is shown the engaged wheel speed (w_eng) as soon as the real
wheels pass wmin, without waiting for the plateau. wmin = 0 fires at the command step. Everything else as g1 (shown wheel
speed only; wheel targets pass through; cap on the wheel request).
Usage: python glaunch.py <parent_jit> <out_jit> w_eng r0 d0 a0 q0 cap c0 wmin"""
import sys
import torch


def ramp(x, lo: float, hi: float):
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


class GLaunch(torch.nn.Module):
    def __init__(self, base, w_eng: float, r0: float, d0: float, a0: float, q0: float, cap: float, c0: float, wmin: float):
        super().__init__()
        self.base = base
        self.w_eng, self.r0, self.d0, self.a0, self.q0, self.cap = w_eng, r0, d0, a0, q0, cap
        self.c0, self.wmin = c0, wmin
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("th", torch.tensor([1, 5, 9, 13], dtype=torch.long))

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
        dfc = cmd - 0.086 * wn.mean(1)
        swing = (jp.max(1)[0] - jp.min(1)[0]).mean(1)
        s_sat = ramp(rho, self.r0, self.r0 + 0.15) * ramp(dfc, self.d0, self.d0 + 0.5) * (1.0 - ramp(acc, self.a0, self.a0 + 10.0))
        s_str = ramp(swing, self.q0, self.q0 + 0.1) * ramp(cmd, 2.5, 3.0)
        s_cmd = ramp(cmd, self.c0, self.c0 + 1.0) * ramp(dfc, 2.5, 3.0) * ramp(wn.mean(1), self.wmin, self.wmin + 5.0)
        return torch.maximum(torch.maximum(s_sat, s_str), s_cmd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        s = self.gate(x).view(n, 1, 1)
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        w = jv[:, :, self.wh] * 20.0
        add = (s.view(n) * torch.clamp(self.w_eng - w.mean(dim=(1, 2)), min=0.0)).view(n, 1, 1).expand(n, h, 4)
        jv[:, :, self.wh] = (w + add) / 20.0
        x2 = x.clone()
        x2[:, 25 * h:41 * h] = jv.reshape(n, -1)
        out = self.base(x2)
        tgt = 5.0 * out[:, self.wh]
        if self.cap > 0:
            wn = w[:, h - 1]
            lim = self.cap * 14.0 * torch.clamp(1.0 - wn / 45.0, 0.0, 2.0)
            tgt = torch.where(wn > 5.0, torch.minimum(tgt, wn + lim / 0.5), tgt)
        out2 = out.clone()
        out2[:, self.wh] = torch.clamp(tgt, -45.0, 45.0) / 5.0
        return out2


def build(parent, out, w_eng, r0, d0, a0, q0, cap, c0, wmin):
    m = torch.jit.script(GLaunch(torch.jit.load(parent, map_location="cpu"), w_eng, r0, d0, a0, q0, cap, c0, wmin))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[3:]]
    build(sys.argv[1], sys.argv[2], *a)
    print("saved", sys.argv[2], a)
