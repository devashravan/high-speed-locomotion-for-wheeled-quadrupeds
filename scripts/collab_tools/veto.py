"""Veto around the vector teacher (1 Dec). TEACHER / measurement tool, stateless.

Teacher X5 failed the obstacle group (47 / 108, mostly self-contacts): on the courses the line driver asks for more
than 0.2 rad/s of yaw 47 % of the time and the turn rule switched on there. Those corrections change all the time
(median range over the 6 frames 0.04 rad/s, p90 0.12) and come with a shaking trunk; a remote-control command is steady.
    action = BASE(x) + s x (TEACHER(x) - BASE(x))
    s = clamp((Q1 - shake) / (Q1 - Q0)) x clamp((D1 - range) / (D1 - D0))
    shake = largest |roll rate| + |pitch rate| over the 6 frames (gyro inputs / 0.25), range = largest change of the yaw
    or lateral command over the 6 frames
BASE = topmap(m13) so the top-command map is kept when the veto is on.
Usage: veto.py <base_jit> <teacher_jit> <out_jit> "q=1.8:2.6,d=0.03:0.08" """
import sys

import torch


class Veto(torch.nn.Module):
    def __init__(self, base, teacher):
        super().__init__()
        self.base, self.teacher = base, teacher
        self.q0, self.q1 = 1.8, 2.6
        self.d0, self.d1 = 0.03, 0.08

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        h = x.shape[-1] // 60
        cmd = x[:, 0:3 * h].reshape(n, h, 3)
        gy = x[:, 3 * h:6 * h].reshape(n, h, 3) / 0.25
        shake = (gy[:, :, 0].abs() + gy[:, :, 1].abs()).max(dim=1).values
        rw = cmd[:, :, 2].max(dim=1).values - cmd[:, :, 2].min(dim=1).values
        ry = cmd[:, :, 1].max(dim=1).values - cmd[:, :, 1].min(dim=1).values
        rg = torch.maximum(rw, ry)
        s = ((self.q1 - shake) / (self.q1 - self.q0)).clamp(0.0, 1.0) * ((self.d1 - rg) / (self.d1 - self.d0)).clamp(0.0, 1.0)
        a = self.base(x)
        return a + s.unsqueeze(1) * (self.teacher(x) - a)


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    m = Veto(torch.jit.load(sys.argv[1], map_location="cpu"), torch.jit.load(sys.argv[2], map_location="cpu"))
    m.q0, m.q1 = (float(v) for v in kv.get("q", "1.8:2.6").split(":"))
    m.d0, m.d1 = (float(v) for v in kv.get("d", "0.03:0.08").split(":"))
    sm = torch.jit.script(m)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
