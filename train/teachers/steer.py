"""SSD Steer: rule wrapper around a parent policy jit (stateless; TorchScript, loads like final.pt in every simulator).

    python steer.py <parent_jit> <deploy.yaml> <out_jit> "cf=-2.3,cr=-2.1,rf=0.6,rr=0.6,bd=1.0,bv=4.5:5.0"

Knobs (absent = off; all off returns the parent's action bit for bit):
  cf / cr   knee-fold floor, front / rear calves: the calf TARGET may not go below this angle (rad; calf range -2.80..-0.86,
            more negative = more folded). Clean dash folds to about -2.19 front / -1.98 rear; failures go to -2.4..-2.9.
  rf / rr   calf rate limit, front / rear: the calf target moves at most this much (rad) per 20 ms step from the previous
            action (last_action, newest frame of the observation).
  rt        thigh rate limit (rad per step), all thighs.
  bd, bv    braking ramp (bramp.py, m15 work): when the forward command is below the policy's own speed estimate by more
            than bd (m/s) and the estimate is above bv = v0:v1 (fading in), the policy sees estimate - bd instead.
Observation layout (deploy.yaml): term-major, oldest first, 6 frames: cmd 0-17, ang_vel 18-35, gravity 36-53,
joint_pos_rel 54-149, joint_vel_rel 150-245, last_action 246-341 (newest frame 326-341), pose 342-359.
"""
import sys

import torch
import yaml

INF = 1.0e6


class Steer(torch.nn.Module):
    def __init__(self, base, est, sl, midx, msgn, lo_a, rate_a):
        super().__init__()
        self.base, self.est = base, est
        self.register_buffer("ev_slice", sl)
        self.register_buffer("ev_midx", midx)
        self.register_buffer("ev_msgn", msgn)
        self.register_buffer("lo_a", lo_a)          # per-action lower bound (action units); -INF = off
        self.register_buffer("rate_a", rate_a)      # per-action max change per step (action units); INF = off
        self.bd = 0.0                                # braking ramp off when 0
        self.v0, self.v1 = 4.5, 5.0
        self.use_rate = False
        self.use_lo = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = x
        if self.bd > 0.0:
            h = x.shape[-1] // 60
            xm = x.index_select(1, self.ev_midx) * self.ev_msgn
            vh = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0] + self.est(xm.index_select(1, self.ev_slice))[:, 0])
            s = ((vh - self.v0) / (self.v1 - self.v0)).clamp(0.0, 1.0).unsqueeze(1)
            c = x[:, 0:3 * h:3]
            floor = (vh - self.bd).unsqueeze(1)
            cn = c + s * (floor - c).clamp(min=0.0)
            xin = torch.cat([torch.stack([cn, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h),
                             x[:, 3 * h:]], dim=1)
        a = self.base(xin)
        if self.use_rate:
            last = x[:, 326:342]
            a = last + torch.max(torch.min(a - last, self.rate_a), -self.rate_a)
        if self.use_lo:
            a = torch.max(a, self.lo_a)
        return a


def build(parent_jit, deploy, knobs):
    d = yaml.safe_load(open(deploy))
    jn = d["joint_names"]
    assert d.get("action_joint_order", jn) == jn, "action order differs from joint order"
    assert d["history_size"] == 6 and d["history_layout"] == "term_major_oldest_first" and d["num_one_step_obs"] == 60
    names = [o["name"] for o in d["observations"]]
    assert names == ["velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel",
                     "last_action", "pose_commands"], names
    scale = {}
    for b in d["actions"].values():
        for j, s in zip(b["joint_names"], b["scale"]):
            scale[j] = float(s)
    default = dict(zip(jn, d["default_joint_pos"]))
    base = torch.jit.load(parent_jit, map_location="cpu")
    eb = base
    for _ in range(8):
        if hasattr(eb, "estimator"):
            break
        eb = eb.base
    sl = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
    lo = torch.full((16,), -INF)
    rate = torch.full((16,), INF)
    for i, j in enumerate(jn):
        front = j.startswith("F")
        if "calf" in j:
            f = knobs.get("cf" if front else "cr")
            if f is not None:
                lo[i] = (f - default[j]) / scale[j]
            r = knobs.get("rf" if front else "rr")
            if r is not None:
                rate[i] = r / scale[j]
        if "thigh" in j and knobs.get("rt") is not None:
            rate[i] = knobs["rt"] / scale[j]
    m = Steer(base, eb.estimator, sl, eb.mirror_obs_idx.clone().to(torch.long), eb.mirror_obs_sgn.clone().to(torch.float32),
              lo, rate)
    m.use_lo = bool((lo > -INF / 2).any())
    m.use_rate = bool((rate < INF / 2).any())
    if knobs.get("bd"):
        m.bd = float(knobs["bd"])
        m.v0, m.v1 = knobs.get("bv", (4.5, 5.0))
    return m, base


def parse(s):
    k = {}
    for p in [p for p in s.split(",") if p]:
        n, v = p.split("=", 1)
        k[n] = tuple(float(x) for x in v.split(":")) if n == "bv" else float(v)
    return k


if __name__ == "__main__":
    knobs = parse(sys.argv[4] if len(sys.argv) > 4 else "")
    m, base = build(sys.argv[1], sys.argv[2], knobs)
    sm = torch.jit.script(m)
    torch.manual_seed(0)
    x = torch.randn(64, 360) * 0.3
    assert torch.allclose(sm(x), m(x), atol=1e-6)
    if not knobs:
        assert torch.equal(sm(x), base(x)), "all-off wrapper differs from the parent"
    torch.jit.save(sm, sys.argv[3])
    print("saved", sys.argv[3], knobs, "use_lo", m.use_lo, "use_rate", m.use_rate, "bd", m.bd)
