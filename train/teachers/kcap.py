"""Knee drive cap around a policy jit (4 Dec night, objective 5 motor rule: every joint >= 95 % of its limit for < 35 % of
the dash; rear knees sit at 36-38 % in every model, 97 % of it in swing, 95-96 % of it DRIVING at |dq| ~11.4 rad/s, where
the measured curve leaves only ~9 N.m; knee_split.py). Stateless TorchScript wrapper; everything else passes through.

Verified against the evaluator logs (knee_law_check.py, obs_layout_check.py):
  knee torque request  tau = 40 (default + 0.25 a - q) - 1 dq        (a = this step's action)
  knee limit (both directions under mirrored braking)  L(dq) = 2 clamp(53.34 - 0.9759 wm - 0.04997 wm^2, 0, 38.71),
                                                       wm = 2 |dq|
  policy input: q - default = x[:, 9h:25h] newest frame; dq = 20 x[:, 25h:41h] newest frame.
Cap: on the chosen knees, when the request DRIVES the motion (tau dq > 0) and |tau| > c L(|dq| + km), the action is
replaced so that tau = sign(tau) c L(|dq| + km). km (rad/s) anticipates the speed rise inside the 20 ms policy step.
Braking requests are untouched (the knee needs every N.m against a fold).
von (rad/s): the cap acts only while the observed |dq| > von (0 = always; the saturated time sits at 11-12.2 rad/s).
Usage: python kcap.py <parent_jit> <out_jit> c km [knees: rear|all] [wheel alpha] [wheel wthr] [von]
   (wheel alpha > 0 also applies wcap.py's wheel drive cap: target <= w + alpha L_w(w) / 0.5 while w > wthr)"""
import sys
import torch


class KCap(torch.nn.Module):
    def __init__(self, base, c: float, km: float, rear_only: bool, walpha: float, wthr: float, von: float = 0.0):
        super().__init__()
        self.base = base
        self.c, self.km, self.walpha, self.wthr, self.von = c, km, walpha, wthr, von
        kn = [10, 14] if rear_only else [2, 6, 10, 14]
        self.register_buffer("kn", torch.tensor(kn, dtype=torch.long))
        self.register_buffer("wh", torch.tensor([3, 7, 11, 15], dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        out = self.base(x)
        qr = x[:, 9 * h:25 * h].reshape(n, h, 16)[:, h - 1]
        dqa = x[:, 25 * h:41 * h].reshape(n, h, 16)[:, h - 1] * 20.0
        out2 = out.clone()
        a = out.index_select(1, self.kn)
        q = qr.index_select(1, self.kn)
        dq = dqa.index_select(1, self.kn)
        tau = 40.0 * (0.25 * a - q) - dq
        wm = 2.0 * (dq.abs() + self.km)
        lim = 2.0 * torch.clamp(53.34 - 0.9759 * wm - 0.04997 * wm * wm, min=0.0, max=38.71)
        drive = (tau * dq) > 0.0
        capv = self.c * lim
        over = drive & (tau.abs() > capv) & (dq.abs() > self.von)
        tc = torch.where(over, torch.sign(tau) * capv, tau)
        a2 = (tc + dq) / 10.0 + 4.0 * q
        out2[:, self.kn] = torch.where(over, a2, a)
        if self.walpha > 0.0:
            wn = dqa.index_select(1, self.wh)
            tgt = 5.0 * out.index_select(1, self.wh)
            wl = self.walpha * 14.0 * torch.clamp(1.0 - wn / 45.0, 0.0, 2.0)
            tgt = torch.where(wn > self.wthr, torch.minimum(tgt, wn + wl / 0.5), tgt)
            out2[:, self.wh] = torch.clamp(tgt, -45.0, 45.0) / 5.0
        return out2


def build(parent, out, c, km, knees="rear", walpha=0.0, wthr=5.0, von=0.0):
    m = torch.jit.script(KCap(torch.jit.load(parent, map_location="cpu"), float(c), float(km), knees == "rear",
                              float(walpha), float(wthr), float(von)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv[3:]
    build(sys.argv[1], sys.argv[2], *a)
    print("saved", sys.argv[2], a)
