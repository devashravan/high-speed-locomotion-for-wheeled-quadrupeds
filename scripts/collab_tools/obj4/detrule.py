"""Detector rule (4 Dec, drift fix): stateless TorchScript wrapper around a parent policy.
A small MLP (det_model.pt, trained by det_train.py) reads the policy's own 6-frame history of leg joint positions,
joint velocities and last actions and outputs the probability that the actuator delay just ROSE. When it fires during a
straight sprint, the wrapper shifts the stance: front wheels dx_f mm forward, rear wheels dx_r mm (negative = back),
using the default-pose leg Jacobian (as obj3/stance.py), scaled by g = clamp((p - thr) / width, 0, 1) x sprint gate
(command vx ramp 4.5 -> 5.0, |vy| < 0.2, |wz| < 0.3). With dx_f = dx_r = 0 the wrapper equals the parent.
Usage: python detrule.py <parent_jit> <det_model.pt> <out_jit> dx_f dx_r thr width"""
import sys
import torch


class DetRule(torch.nn.Module):
    def __init__(self, base, det: torch.nn.Module, mu: torch.Tensor, sd: torch.Tensor, dx_f: float, dx_r: float, thr: float, width: float):
        super().__init__()
        self.base = base
        self.det = det
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.register_buffer("legs", torch.tensor([i for i in range(16) if i % 4 != 3], dtype=torch.long))
        self.thr = thr
        self.width = width
        off = torch.zeros(16)
        f, r = dx_f / 10.0, dx_r / 10.0
        for leg, (dt, dc) in enumerate(((-0.0287 * f, 0.0010 * f), (-0.0287 * f, 0.0010 * f),
                                        (-0.0197 * r, -0.0155 * r), (-0.0197 * r, -0.0155 * r))):
            off[4 * leg + 1] = dt / 0.25
            off[4 * leg + 2] = dc / 0.25
        self.register_buffer("off", off)

    def prob(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        n = x.shape[0]
        jp = x[:, 9 * h:25 * h].reshape(n, h, 16).index_select(2, self.legs)
        jv = x[:, 25 * h:41 * h].reshape(n, h, 16)
        la = x[:, 41 * h:57 * h].reshape(n, h, 16)
        f = torch.cat([jp, jv, la], 2)[:, h - 6:, :].reshape(n, -1)          # newest 6 frames, oldest first
        return torch.sigmoid(self.det((f - self.mu) / self.sd)).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        out = self.base(x)
        c = x[:, 3 * (h - 1):3 * (h - 1) + 3]
        gate = torch.clamp((c[:, 0] - 4.5) / 0.5, 0.0, 1.0) * (c[:, 1].abs() < 0.2).float() * (c[:, 2].abs() < 0.3).float()
        g = torch.clamp((self.prob(x) - self.thr) / self.width, 0.0, 1.0) * gate
        return out + g.unsqueeze(1) * self.off


def build(parent, det_path, out, dx_f, dx_r, thr, width):
    ck = torch.load(det_path, map_location="cpu", weights_only=False)
    inp = len(ck["mu"])
    det = torch.nn.Sequential(torch.nn.Linear(inp, 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(), torch.nn.Linear(64, 1))
    det.load_state_dict(ck["state"])
    base = torch.jit.load(parent, map_location="cpu")
    m = torch.jit.script(DetRule(base, det, torch.tensor(ck["mu"], dtype=torch.float32), torch.tensor(ck["sd"], dtype=torch.float32),
                                 dx_f, dx_r, thr, width))
    torch.jit.save(m, out)
    return m


if __name__ == "__main__":
    a = sys.argv
    build(a[1], a[2], a[3], float(a[4]), float(a[5]), float(a[6]), float(a[7]))
    print("saved", a[3], dict(zip("dx_f dx_r thr width".split(), a[4:8])))
