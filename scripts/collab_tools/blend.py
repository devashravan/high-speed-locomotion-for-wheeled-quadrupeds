"""Two policies blended by the trunk speed (30 Nov evening). TEACHER / measurement tool, stateless.

Why: on xTerra's list (collab/XTERRA_FEEDBACK_30NOV.md, tools/xt_list.py) the calm launch of the m3 / m5 / m8 line
(the policy is shown at most "rolling speed + 1 m/s" until the wheels are fast) costs three items: the peak inside
their 5 s window, the 10 kg payload run, and the 15 deg slope, where the wheels never get fast and the robot stays at
2.5 m/s (s3d 3.4). The sprint of that line, however, is the only one that stays clear of self-contact with 30 ms of
action delay (raw sprint rules on s3d: 13 self-contacts in 36 delayed dashes, all late in the sprint).
So: below V0 the LOW policy acts (s3d with a wider calm margin), above V1 the HIGH policy (m5 and its sprint rules),
linear in between:
    action = (1 - b) x LOW(x) + b x HIGH(x),   b = clamp((vhat - V0) / (V1 - V0), 0, 1)
vhat = the policy's own frozen forward-speed estimator (HIGH's), averaged over the input and its left-right mirror
(reads within 0.15 m/s below 5 m/s). Both policies see the same input, so the stored last actions are the blended ones.
p=P0:P1 (deg), added after T2 lost our obstacle courses (52 of 96 vs m8's 74: it meets the first obstacle, 4 m after the
start, faster): the switch is made on the SLOPE instead of the speed. LOW acts only while the trunk is pitched nose-up
by more than P0..P1 deg (mean of the observed gravity over the stored frames), i.e. on an incline; on level ground
the HIGH policy, with its calm launch, acts at every speed:
    b = 1 - clamp((pitch_up - P0) / (P1 - P0), 0, 1)
Usage: blend.py <low_jit> <high_jit> <out_jit> "v=3.8:4.6"   or   "p=8:12" """
import sys

import torch


class Blend(torch.nn.Module):
    def __init__(self, low, high, est, sl, midx, msgn, v0: float, v1: float):
        super().__init__()
        self.low, self.high, self.est = low, high, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.v0, self.v1 = v0, v1
        self.p0, self.p1 = 0.0, 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p1 > self.p0:
            h = x.shape[-1] // 60
            gx = x[:, 6 * h:9 * h:3].mean(dim=1)                       # observed gravity, body x, mean over the frames
            up = torch.rad2deg(torch.asin((-gx).clamp(-1.0, 1.0)))     # nose-up pitch in deg
            bp = (1.0 - ((up - self.p0) / (self.p1 - self.p0)).clamp(0.0, 1.0)).unsqueeze(1)
            return (1.0 - bp) * self.low(x) + bp * self.high(x)
        xm = x.index_select(1, self.ev_midx) * self.ev_msgn
        vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
        b = ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0).unsqueeze(1)
        return (1.0 - b) * self.low(x) + b * self.high(x)


def policy_of(m):
    for _ in range(6):
        if hasattr(m, "estimator"):
            return m
        m = m.base
    raise SystemExit("no estimator found under the high policy")


if __name__ == "__main__":
    kv = dict(p.split("=", 1) for p in sys.argv[4].split(",") if p)
    v0, v1 = (float(v) for v in kv.get("v", "3.8:4.6").split(":"))
    assert 1.0 <= v0 < v1 <= 6.0
    low = torch.jit.load(sys.argv[1], map_location="cpu")
    high = torch.jit.load(sys.argv[2], map_location="cpu")
    eb = policy_of(high)
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    m = Blend(low, high, eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long), eb.mirror_obs_sgn.clone().to(torch.float32), v0, v1)
    if "p" in kv:
        m.p0, m.p1 = (float(v) for v in kv["p"].split(":"))
        assert 3.0 <= m.p0 < m.p1 <= 30.0
    sm = torch.jit.script(m)
    x = torch.randn(4, 360) * 0.1
    assert torch.allclose(sm(x), m(x), atol=1e-5)
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], kv)
