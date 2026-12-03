"""Objective 3 (autopilot, 3 Dec): stance operators on a parent policy (stateless TorchScript wrapper, identity at 0).
Leg targets: hip = default + 0.125 a, thigh / calf = default + 0.25 a. Joints FL FR RL RR x (hip thigh calf wheel).
Gate g = speed gate x straight gate, from the policy's own command input (newest frame: vx, vy, wz at 3 (h-1)):
  speed:    1 when |vx cmd| <= v_off, 0 when |vx cmd| >= v_off + 0.5 (so the sprint is the parent's by construction)
  straight: 1 when |wz cmd| <= 0.1 and |vy cmd| <= 0.1, 0 when |wz cmd| >= 0.3 or |vy cmd| >= 0.2
Operators:
  H  hip centring: hip target -> target - kappa g clip(target - s h_ref, +-cap); s = +1 left legs, -1 right legs
     (h_ref > 0 = outward); knobs kappa (0-1), h_ref (rad), cap (rad)
  X  fore-aft wheel shift at constant height, from the default-pose leg Jacobian (geom.py):
     front wheel +10 mm forward = thigh -0.0287, calf +0.0010 rad; rear: thigh -0.0197, calf -0.0155 rad
     knobs dx_f, dx_r (mm, + = forward); offsets x g added to the thigh / calf targets
Wheel gate (autopilot 3 Dec, after braking pitch got worse): with w_on > 0 the gate is also multiplied by
  clamp((w_on + 2 - mean |wheel speed|) / 2, 0, 1), wheel speed (rad/s) from the policy's own joint-velocity input
  (term at 25 h, newest frame, scale 0.05), so the rule only acts once the wheels have nearly stopped. 0 = off.
Usage: python stance.py <in_jit> <out_jit> kappa h_ref cap dx_f dx_r v_off [w_on]"""
import sys
import torch


class Stance(torch.nn.Module):
    def __init__(self, base, kappa: float, h_ref: float, cap: float, dx_f: float, dx_r: float, v_off: float, w_on: float = 0.0):
        super().__init__()
        self.base = base
        self.kappa = kappa
        self.cap = cap
        self.v_off = v_off
        self.w_on = w_on
        self.register_buffer("hip", torch.tensor([0, 4, 8, 12], dtype=torch.long))
        self.register_buffer("href", torch.tensor([h_ref, -h_ref, h_ref, -h_ref], dtype=torch.float32))
        off = torch.zeros(16)
        f, r = dx_f / 10.0, dx_r / 10.0
        for leg, (dt, dc) in enumerate(((-0.0287 * f, 0.0010 * f), (-0.0287 * f, 0.0010 * f),
                                        (-0.0197 * r, -0.0155 * r), (-0.0197 * r, -0.0155 * r))):
            off[4 * leg + 1] = dt / 0.25
            off[4 * leg + 2] = dc / 0.25
        self.register_buffer("off", off)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        out = self.base(x)
        c = x[:, 3 * (h - 1):3 * (h - 1) + 3]
        gv = torch.clamp((self.v_off + 0.5 - c[:, 0:1].abs()) / 0.5, 0.0, 1.0)
        gs = torch.clamp((0.3 - c[:, 2:3].abs()) / 0.2, 0.0, 1.0) * torch.clamp((0.2 - c[:, 1:2].abs()) / 0.1, 0.0, 1.0)
        g = gv * gs
        if self.w_on > 0.0:
            wv = x[:, 25 * h + 16 * (h - 1):25 * h + 16 * h][:, 3::4].abs().mean(1, keepdim=True) / 0.05
            g = g * torch.clamp((self.w_on + 2.0 - wv) / 2.0, 0.0, 1.0)
        out = out.clone()
        if self.kappa > 0.0:
            t = out.index_select(1, self.hip) * 0.125
            corr = self.kappa * g * torch.clamp(t - self.href, -self.cap, self.cap)
            out[:, self.hip] = (t - corr) / 0.125
        out = out + g * self.off
        return out


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    k = [float(v) for v in sys.argv[3:10]]
    m = torch.jit.script(Stance(base, *k))
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2], dict(zip("kappa h_ref cap dx_f dx_r v_off w_on".split(), k)))
