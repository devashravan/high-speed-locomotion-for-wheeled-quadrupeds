"""Objective 5 step 3 (4 Dec): "legs fill what the wheels cannot give" teacher (team lead's idea, Codex 238 B).
Stateless TorchScript wrapper around a parent trained with the old wheel (m22). The parent starts its stride when the
wheel speed it observes reaches ~33-35 rad/s; with the new wheel (actual max 33-35) a loaded wheel never gets there.
Instead of a fixed scale, this wrapper raises the wheel speed it SHOWS the parent only when the wheels are visibly maxed
out and the command is not met, so the trigger is relative to what the wheels can give, whatever the wheel's limit:

  rho   = wheel torque request / DC limit at the observed speed (newest frame, mean of 4 wheels), request = 0.5 (target - w)
  acc   = wheel speed gain over the 6-frame window (rad/s per s)
  def   = command vx - wheel rim speed 0.086 x mean wheel speed (m/s)
  swing = thigh position range over the window (rad, mean of 4 legs): stride already running (keeps it on while unloading)
  s_sat = ramp(rho; r0, r0 + 0.15) x ramp(def; d0, d0 + 0.5) x (1 - ramp(acc; a0, a0 + 10))   (wheels stopped gaining)
  s     = max(s_sat, ramp(swing; q0, q0 + 0.1) x ramp(cmd vx; 2.5, 3.0))
  shown wheel speed = w + s x max(w_eng - mean wheel speed over the window and the 4 wheels, 0): an OFFSET relative to the
  plateau the wheels reached, so the parent still sees the wheels' own variation and the boost adapts to any wheel limit
  v2 (4 Dec, after probe 1): ONLY the shown wheel speed changes; the parent's wheel targets and last_action pass through
  unchanged (v1 also shifted the wheel target by the same offset and ran away: wheels fell to 14-25 rad/s).
  Optional cap: wheel request <= cap x DC limit at the observed speed (forward driving only). g1 = 37 0.6 2.0 5 0.20 0.95.
s = 0 gives the parent exactly. Usage: python gsat.py <parent_jit> <out_jit> w_eng r0 d0 a0 q0 [cap]"""
import sys
import torch


def ramp(x, lo: float, hi: float):
    return torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)


class GSat(torch.nn.Module):
    def __init__(self, base, w_eng: float, r0: float, d0: float, a0: float, q0: float, cap: float):
        super().__init__()
        self.base = base
        self.w_eng, self.r0, self.d0, self.a0, self.q0, self.cap = w_eng, r0, d0, a0, q0, cap
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("th", torch.tensor([1, 5, 9, 13], dtype=torch.long))

    def gate(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        w = x[:, 25 * h:41 * h].reshape(n, h, 16).index_select(2, self.wh) * 20.0          # rad/s
        la = x[:, 41 * h:57 * h].reshape(n, h, 16).index_select(2, self.wh) * 5.0          # wheel targets, rad/s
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
        return torch.maximum(s_sat, s_str)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        s = self.gate(x).view(n, 1, 1)
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16).clone()
        la = x[:, 41 * h:57 * h].reshape(n, h, 16).clone()
        w = jv[:, :, self.wh] * 20.0
        # offset relative to the plateau the wheels reached (mean over window and wheels), same for all frames and wheels
        add = (s.view(n) * torch.clamp(self.w_eng - w.mean(dim=(1, 2)), min=0.0)).view(n, 1, 1).expand(n, h, 4)
        jv[:, :, self.wh] = (w + add) / 20.0
        # 4 Dec probe 1: shifting the wheel target down by the same offset made a runaway (slower wheels -> bigger
        # offset -> lower true target -> slower wheels: 14-25 rad/s). Like the pure input scale (p112), the wheel
        # target and last action now pass through unchanged; only the shown wheel speed moves.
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


def build(parent, out, w_eng, r0, d0, a0, q0, cap=0.0):
    m = torch.jit.script(GSat(torch.jit.load(parent, map_location="cpu"), w_eng, r0, d0, a0, q0, cap))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = [float(v) for v in sys.argv[3:]]
    build(sys.argv[1], sys.argv[2], *a)
    print("saved", sys.argv[2], a)
