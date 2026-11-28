"""Objective C replan step 1 (27 Nov, Codex 134): move the wheel footprint under a shifted COM WITHOUT training, by
re-referencing a frozen JIT policy to a shifted leg pose.

Contract (deploy.yaml of the package): 360 = 6 frames x 60, term-major, oldest frame first; per frame
  velocity_commands 3 | base_ang_vel 3 | projected_gravity 3 | joint_pos_rel 16 (q - default, wheels 0) |
  joint_vel_rel 16 | last_action 16 | pose_commands 3;
leg target = default + scale * action (hip 0.125, thigh 0.25, calf 0.25); wheels are velocity actions (untouched).

Wrapper, with a leg offset D (rad, 16 values in deploy joint order, wheels 0) and a ramp r(n) = clamp(n / N, 0, 1) over
the first N policy calls:
  observation: joint_pos_rel of the frame taken at call m  -= D r(m);  its last_action -= D r(m - 1) / scale
  action:      out = base(obs') + D r(n) / scale
so the policy sees itself in its usual pose while the real joints sit at (usual pose + D).

D presets = joint changes from tools/recentre_check.py (standing pose, all four wheel centres moved in the base frame,
height kept): X7 = +7 cm forward; XY7 = +7 cm forward and +7 cm left; Y7 = +7 cm left. `gain` scales D.
Usage: offset_wrap.py <in_jit> <out_jit> <X7|XY7|Y7> <gain> [ramp_calls=50]"""
import sys

import torch

# hip, thigh, calf, wheel per leg (FL FR RL RR), from recentre_check.py on b1d_1076's standing pose
PRESETS = {
    "X7": [0.000, -0.245, 0.109, 0.0, 0.000, -0.245, 0.109, 0.0, 0.000, -0.156, -0.070, 0.0, 0.000, -0.156, -0.070, 0.0],
    "XY7": [0.199, -0.319, 0.344, 0.0, 0.218, -0.208, -0.031, 0.0, 0.182, -0.272, 0.178, 0.0, 0.197, -0.087, -0.216, 0.0],
    # X7 on the front legs only / the rear legs only (separates front-leg geometry from the whole-footprint shift)
    "FX7": [0.000, -0.245, 0.109, 0.0, 0.000, -0.245, 0.109, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "RX7": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.000, -0.156, -0.070, 0.0, 0.000, -0.156, -0.070, 0.0],
    "Y7": [0.199, -0.088, 0.230, 0.0, 0.218, 0.049, -0.139, 0.0, 0.182, -0.135, 0.254, 0.0, 0.197, 0.081, -0.148, 0.0],
}
SCALE = [0.125, 0.25, 0.25, 1.0] * 4          # wheel entries unused (their offset is 0)
H, F, JP0, LA0 = 6, 60, 54, 246               # frames, frame width, joint_pos block start, last_action block start


class OffsetFrame(torch.nn.Module):
    def __init__(self, base, delta, ramp: int):
        super().__init__()
        self.base = base
        self.ramp = float(max(ramp, 1))
        self.jp0: int = JP0
        self.la0: int = LA0
        self.register_buffer("dq", torch.tensor(delta, dtype=torch.float32))
        self.register_buffer("da", torch.tensor(delta, dtype=torch.float32) / torch.tensor(SCALE, dtype=torch.float32))
        self.register_buffer("n", torch.zeros(1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = float(self.n.item())
        y = x.clone()
        for j in range(6):
            m = max(n - float(5 - j), 0.0)                          # call index at which frame j was taken
            rq = min(m / self.ramp, 1.0)
            ra = min(max(m - 1.0, 0.0) / self.ramp, 1.0)
            p, q = self.jp0 + 16 * j, self.la0 + 16 * j
            y[:, p:p + 16] = x[:, p:p + 16] - self.dq * rq
            y[:, q:q + 16] = x[:, q:q + 16] - self.da * ra
        a = self.base(y)
        out = a + self.da * min(n / self.ramp, 1.0)
        self.n += 1.0
        return out


if __name__ == "__main__":
    src, dst, preset, gain = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    ramp = int(sys.argv[5]) if len(sys.argv) > 5 else 50
    delta = [gain * v for v in PRESETS[preset]]
    base = torch.jit.load(src, map_location="cpu")
    mod = torch.jit.script(OffsetFrame(base, delta, ramp))
    # self-checks. (1) layout sizes; (2) once fully ramped, an observation shifted by the offset gives base action + offset
    assert JP0 == 3 * 3 * H and LA0 == 41 * H and H * F == 360
    torch.manual_seed(0)
    for _ in range(ramp + 8):
        mod(torch.zeros(1, 360))                                   # advance the call counter past the ramp
    x = torch.randn(3, 360)
    ref = base(x)
    xs = x.clone()
    dq, da = torch.tensor(delta), torch.tensor(delta) / torch.tensor(SCALE)
    for j in range(6):
        xs[:, JP0 + 16 * j:JP0 + 16 * (j + 1)] += dq
        xs[:, LA0 + 16 * j:LA0 + 16 * (j + 1)] += da
    err = float((mod(xs) - (ref + da)).abs().max())
    assert err < 1e-4, f"re-reference self-check failed: {err}"
    # (3) zero gain is the base policy from the first call
    z = torch.jit.script(OffsetFrame(base, [0.0] * 16, ramp))
    assert float((z(x) - ref).abs().max()) < 1e-6
    fresh = torch.jit.script(OffsetFrame(base, delta, ramp))       # saved with the counter at 0
    torch.jit.save(fresh, dst)
    print(f"saved {dst}  preset {preset} gain {gain} ramp {ramp}  max |dq| {max(abs(v) for v in delta):.3f} rad  self-check err {err:.2e}")
