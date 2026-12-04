"""Objective 5 step 1: rear late-swing retraction wrapper around g1 (stateless TorchScript).
Reads only the policy input, passes it UNCHANGED to the parent (g1), and adds an offset to the rear thigh and knee
outputs only (actions 9, 10 = RL, 13, 14 = RR); hips, front legs and all four wheel outputs pass through bit-for-bit.
Per rear leg, from the 6-frame history:
  load cue      e_c(f) = q_rel_knee(f) - 0.25 a_knee(f)  (PD tracking error); unloaded if e_c < E_LOAD (calibrated on
                g1 traces 4 Dec: swing frames -0.2..-0.9, stance +0.35..+0.8)
  late swing    the newest frame is unloaded and the leg has been unloaded for >= U consecutive frames (>= (U-1) x 20 ms
                into the swing); k_late = count - U + 1
  offset        rearward hub shift dx = -min(dw x L x 0.020 x k_late, DX_MAX), L = hip-axle length from planar FK
                (dw = extra backward hip-axle rate, rad/s)
  after load    the shift reached just before load is removed linearly over N_OUT ticks
  mapping       [dthigh, dknee] = J(q)^-1 [dx, 0] (hub height held), each capped at |dq| <= DQ_MAX, action += dq / 0.25
  command gate  ramp(command vx; 2.5, 3.0) as in gsat.py
dw = 0 gives the parent exactly. Usage: python rtr.py <parent_jit> <out_jit> dw [dx_max e_load U n_out dq_max]"""
import sys
import torch

L1, L2 = 0.250, 0.2209
H = 6


class RTR(torch.nn.Module):
    def __init__(self, base, dw: float, dx_max: float, e_load: float, u: int, n_out: int, dq_max: float):
        super().__init__()
        self.base = base
        self.dw, self.dx_max, self.e_load, self.u, self.n_out, self.dq_max = dw, dx_max, e_load, u, n_out, dq_max
        self.register_buffer("defq", torch.tensor([0.87, -1.37528]))

    def leg(self, x: torch.Tensor, ti: int, ki: int):
        n = x.shape[0]
        jp = x[:, 54:150].reshape(n, 6, 16)
        la = x[:, 246:342].reshape(n, 6, 16)
        qk_rel = jp[:, :, ki]
        unl = (qk_rel - 0.25 * la[:, :, ki]) < self.e_load                       # (n, H) oldest first
        # consecutive unloaded frames ending at the newest frame, and loaded run ending at the newest frame
        cnt = torch.zeros(n, device=x.device)
        run = torch.ones(n, device=x.device)
        for f in range(5, -1, -1):
            run = run * unl[:, f].float()
            cnt = cnt + run
        # newest -> oldest: lcnt = loaded frames ending at the newest frame; prev = unloaded frames just before them
        lcnt = torch.zeros(n, device=x.device)
        prev = torch.zeros(n, device=x.device)
        ph = torch.zeros(n, device=x.device)                                        # 0 loaded run, 1 unloaded run, 2 done
        for f in range(5, -1, -1):
            uf = unl[:, f]
            lcnt = lcnt + ((ph == 0) & (~uf)).float()
            ph = torch.where((ph == 0) & uf, torch.ones_like(ph), ph)
            prev = prev + ((ph == 1) & uf).float()
            ph = torch.where((ph == 1) & (~uf), torch.full_like(ph, 2.0), ph)
        th = jp[:, 5, ti] + self.defq[0]
        kn = jp[:, 5, ki] + self.defq[1]
        xh = -0.250 * torch.sin(th) - 0.2209 * torch.sin(th + kn)
        zh = -0.250 * torch.cos(th) - 0.2209 * torch.cos(th + kn)
        ln = torch.sqrt(xh * xh + zh * zh)
        step = self.dw * ln * 0.020
        k_late = torch.clamp(cnt - self.u + 1.0, min=0.0)
        dx_now = -torch.minimum(step * k_late, torch.full_like(step, self.dx_max))
        k_prev = torch.clamp(prev - self.u + 1.0, min=0.0)
        dx_reached = -torch.minimum(step * k_prev, torch.full_like(step, self.dx_max))
        fade = torch.clamp(1.0 - lcnt / float(self.n_out), min=0.0)
        dx = torch.where(lcnt > 0, dx_reached * fade, dx_now)
        # J = d(x, z)/d(th, kn); solve J [dth, dkn] = [dx, 0]
        a11 = -0.250 * torch.cos(th) - 0.2209 * torch.cos(th + kn)
        a12 = -0.2209 * torch.cos(th + kn)
        a21 = 0.250 * torch.sin(th) + 0.2209 * torch.sin(th + kn)
        a22 = 0.2209 * torch.sin(th + kn)
        det = a11 * a22 - a12 * a21
        det = torch.where(det.abs() < 1e-6, torch.full_like(det, 1e-6), det)
        dth = a22 * dx / det
        dkn = -a21 * dx / det
        dth = torch.clamp(dth, -self.dq_max, self.dq_max)
        dkn = torch.clamp(dkn, -self.dq_max, self.dq_max)
        return dth, dkn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.dw == 0.0:
            return out
        g = torch.clamp((x[:, 15] - 2.5) / 0.5, 0.0, 1.0)
        out2 = out.clone()
        for ti, ki in ((9, 10), (13, 14)):
            dth, dkn = self.leg(x, ti, ki)
            out2[:, ti] = out[:, ti] + g * dth / 0.25
            out2[:, ki] = out[:, ki] + g * dkn / 0.25
        return out2


def build(parent, out, dw, dx_max=0.020, e_load=-0.10, u=4, n_out=3, dq_max=0.05):
    m = torch.jit.script(RTR(torch.jit.load(parent, map_location="cpu"), float(dw), float(dx_max), float(e_load), int(u),
                             int(n_out), float(dq_max)))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    kw = [float(v) for v in a[4:]]
    build(a[1], a[2], float(a[3]), *([kw[0]] if len(kw) > 0 else []), *([kw[1]] if len(kw) > 1 else []),
          *([int(kw[2])] if len(kw) > 2 else []), *([int(kw[3])] if len(kw) > 3 else []), *([kw[4]] if len(kw) > 4 else []))
    print("saved", a[2])
