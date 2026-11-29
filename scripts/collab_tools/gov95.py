"""95 %-of-limit torque governor wrapper (26 Nov, the team lead: "the torque for a particular omega should only go up to 95 % of
limit ... wheels too"). A MEASUREMENT tool, not yet a deliverable: it tells us how much speed / stability the rule costs.

From the newest observation frame (joint_pos_rel, joint_vel_rel / 0.05) it predicts each joint's PD torque request
  position joints: tau = kp (s a - q_rel) - kd dq        wheels (velocity): tau = kd (s a - dq)
and clamps the action so tau stays inside the DC-motor torque-speed limits (deploy.yaml actuator block, mjlab law)
shrunk by MARGIN: hi' = hi - m |hi|, lo' = lo + m |lo|. Works for any history length (obs width / 60).
Legs use the judge's measured dyno curve by default (26 Nov, the team lead "Yes, use measured"); "linear" = the deploy.yaml line.
Usage: gov95.py <in_jit> <out_jit> [margin=0.05] [measured|linear]"""
import sys
from typing import List

import torch

DIMS = (3, 3, 3, 16, 16, 16, 3)
KP = [40.0, 40.0, 40.0, 0.0] * 4
KD = [1.0, 1.0, 1.0, 0.5] * 4
SCALE = [0.125, 0.25, 0.25, 5.0] * 4
SAT = [40.0, 40.0, 80.0, 14.0] * 4
EFF = [40.0, 40.0, 80.0, 14.0] * 4
VNL = [19.0315, 19.0315, 9.51575, 45.0] * 4
POS = [1.0, 1.0, 1.0, 0.0] * 4
GEAR = [1.0, 1.0, 2.0, 1.0] * 4        # knee 2:1 after the motor (measured curve: torque x2, speed / 2)
JVEL_SCALE = 0.05
CALF_DEFAULT = [-1.440000057220459, -1.440000057220459, -1.3752800226211548, -1.3752800226211548]  # FL FR RL RR


class Gov95(torch.nn.Module):
    def __init__(self, base, margin: float, measured: bool = True):
        super().__init__()
        self.base = base
        self.margin = margin
        self.measured = measured
        self.wheels_only = False
        self.wheels_knees = False
        self.free_w = 0.0
        self.no_proj = False
        self.fade_f0 = 0.0
        self.fade_f1 = 39.8
        self.calf_on = False
        self.register_buffer("acap", torch.full((1, 16), 1e9))
        self.guard_on = False
        self.guard_m0 = 0.05
        self.guard_m1 = 0.15
        self.guard_m2 = 0.30
        self.guard_b = 0.0
        self.guard_tp = 0.02
        self.guard_t0 = 77.42                                   # knee plateau torque (N m)
        gm, gs = torch.zeros(1, 16), torch.zeros(1, 16)
        for k, j in enumerate((2, 6, 10, 14)):
            gm[0, j] = 1.0
            gs[0, j] = -0.86 - CALF_DEFAULT[k]                  # straight stop relative to the default pose
        self.register_buffer("roff", torch.zeros(1, 16))
        self.gate_lo = 0.0
        self.gate_hi = 0.0
        self.gate_all = False
        self.register_buffer("gmask", gm)
        self.register_buffer("gstop", gs)
        self.jvs = JVEL_SCALE
        for name, v in (("kp", KP), ("kd", KD), ("s", SCALE), ("sat", SAT), ("eff", EFF), ("vnl", VNL), ("pos", POS),
                        ("gear", GEAR)):
            self.register_buffer(name, torch.tensor(v).unsqueeze(0))
        self.offs: List[int] = [0]
        for d in DIMS:
            self.offs.append(self.offs[-1] + d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.base(x)
        h = x.shape[-1] // 60
        jp0 = h * self.offs[3] + 16 * (h - 1)
        jv0 = h * self.offs[4] + 16 * (h - 1)
        q = x[:, jp0:jp0 + 16]
        dq = x[:, jv0:jv0 + 16] / self.jvs
        vc = self.vnl * (1.0 + self.eff / self.sat)
        v = torch.max(torch.min(dq, vc), -vc)
        hi = torch.min(self.sat * (1.0 - v / self.vnl), self.eff)
        lo = torch.max(self.sat * (-1.0 - v / self.vnl), -self.eff)
        if self.measured:
            # judge's dyno P50 curve on hip / thigh / calf (motoring side), braking at the plateau; wheels keep the line
            wm = dq.abs() * self.gear
            t = torch.min(torch.full_like(wm, 38.71), 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clamp(min=0.0)
            t = torch.where(wm >= 24.33, torch.zeros_like(t), t)
            drive = self.gear * t
            brake = 38.71 * self.gear
            mhi = torch.where(dq >= 0.0, drive, brake)
            mlo = torch.where(dq >= 0.0, -brake, -drive)
            hi = self.pos * mhi + (1.0 - self.pos) * hi
            lo = self.pos * mlo + (1.0 - self.pos) * lo
        # Codex review 105: shrink toward the feasible torque nearest zero, so a one-sided interval stays valid
        # (identical to hi - m|hi|, lo + m|lo| whenever lo <= 0 <= hi, i.e. in the whole operating range)
        anchor = torch.minimum(torch.maximum(torch.zeros_like(lo), lo), hi)
        hi = anchor + (1.0 - self.margin) * (hi - anchor)
        lo = anchor + (1.0 - self.margin) * (lo - anchor)
        kp = torch.clamp(self.kp, min=1e-6)
        a_hi_p = ((hi + self.kd * dq) / kp + q) / self.s
        a_lo_p = ((lo + self.kd * dq) / kp + q) / self.s
        a_hi_w = (hi / self.kd + dq) / self.s
        a_lo_w = (lo / self.kd + dq) / self.s
        a_hi = self.pos * a_hi_p + (1.0 - self.pos) * a_hi_w
        a_lo = self.pos * a_lo_p + (1.0 - self.pos) * a_lo_w
        res = torch.max(torch.min(a, a_hi), a_lo)
        if self.wheels_only:                   # TQW0 (ChatGPT Round 102): project the wheel targets only
            res = self.pos * a + (1.0 - self.pos) * res
        if self.wheels_knees:                  # 28 Nov: project the wheel and the KNEE targets, hips / thighs raw
            keep = (1.0 - self.pos) + self.gmask
            res = keep * res + (1.0 - keep) * a
        if self.no_proj:                       # Y4 step 1: no torque projection at all (calf cap only)
            res = a
        # Y4 step 1 (ChatGPT Round 104): wheel actual-speed fade. Motoring torque that increases |w| is multiplied by
        # G = clip((f1 - |w|) / (f1 - f0), 0, 1); braking is untouched. Implemented as a bound on the wheel target:
        # w* <= w + G hi / kd for w >= 0 (and w* >= w + G lo / kd for w < 0).
        if self.fade_f0 > 0.0:
            g = ((self.fade_f1 - dq.abs()) / (self.fade_f1 - self.fade_f0)).clamp(0.0, 1.0)
            whi = (hi.clamp(min=0.0) * g / self.kd + dq) / self.s
            wlo = (lo.clamp(max=0.0) * g / self.kd + dq) / self.s
            wheel = 1.0 - self.pos
            fwd = (dq >= 0.0).to(res.dtype)
            capped = fwd * torch.min(res, whi) + (1.0 - fwd) * torch.max(res, wlo)
            res = wheel * capped + (1.0 - wheel) * res
        # 28 Nov: speed-gated wheel bound. The wheel bound (projection + fade) is released while the wheel turns slower
        # than free_w (a loaded wheel in stance is slowed by the ground to ~33-37 rad/s; in the air it runs up to ~40),
        # blended over 2 rad/s below free_w. Idea: the team lead's rule allows >= 95 % for 35 % of the time - spend that
        # budget in stance, where the wheel torque moves the robot, and cap the airborne 65 %.
        if self.free_w > 0.0:
            rel = ((self.free_w - dq.abs()) / 2.0).clamp(0.0, 1.0)
            wheel = 1.0 - self.pos
            res = wheel * (rel * a + (1.0 - rel) * res) + (1.0 - wheel) * res
        # Objective A probe (27 Nov): constant target offsets on the REAR thigh / calf (moves the operating point of the
        # rear leg away from the straight stop instead of shortening its stroke). Zero unless argv[9] is given.
        # The offsets fade in with the forward command (newest command frame): 0 below gate_lo, full above gate_hi,
        # so standing, turning in place and slow driving keep the calibrated posture. gate_hi <= 0 = always on.
        og = torch.ones_like(res[:, :1])
        if self.gate_hi > 0.0:
            cx = x[:, 3 * (h - 1)]
            og = ((cx - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0).unsqueeze(1)
        res = res + og * self.roff
        # Y4 step 1: calf straight-stop cap. Calf target = default + 0.25 a <= qmax (stop at -0.86; qmax more negative).
        if self.calf_on:
            res = torch.min(res, self.acap)
        # Objective A soft knee guard (27 Nov): instead of capping the calf TARGET (which removes the knee's extension
        # torque over the whole end of stance), cap the knee's EXTENSION TORQUE as a function of the predicted distance
        # to the straight stop: tau_ext <= T0 * clip((m - m0) / (m1 - m0), 0, 1), m = q_stop - (q + dq * Tp).
        # Far from the stop the policy's target passes through; inside m0 no extension torque is requested (damping
        # and flexion stay). Implemented as an upper bound on the calf target: q* <= q + (tau_max + kd dq) / kp.
        if self.guard_on:
            # v2 (27 Nov): the rear knees reach the stop in SWING, whipped straight by the wheel's inertia while the
            # motor already pulls back (~-15 N m of 77). So the bound also goes NEGATIVE near the stop (a braking
            # demand): bound = T0 * clip((m - m1) / (m2 - m1), 0, 1) - B * clip((m1 - m) / (m1 - m0), 0, 1).
            m = self.gstop - (q + dq * self.guard_tp)          # q, gstop relative to the default pose
            up = ((m - self.guard_m1) / (self.guard_m2 - self.guard_m1)).clamp(0.0, 1.0)
            dn = ((self.guard_m1 - m) / (self.guard_m1 - self.guard_m0)).clamp(0.0, 1.0)
            a_g = (q + (self.guard_t0 * up - self.guard_b * dn + self.kd * dq) / kp) / self.s
            # the guard follows the same forward-command gate as the offsets when gate_all is set (27 Nov: an
            # always-on brake cost 0.1-0.5 m/s of tracking between 2.5 and 5 m/s)
            gd = torch.min(res, a_g)
            if self.gate_all:
                gd = og * gd + (1.0 - og) * res
            res = self.gmask * gd + (1.0 - self.gmask) * res
        return res


if __name__ == "__main__":
    base = torch.jit.load(sys.argv[1], map_location="cpu")
    m = Gov95(base, float(sys.argv[3]) if len(sys.argv) > 3 else 0.05,
              (sys.argv[4] if len(sys.argv) > 4 else "measured") == "measured")
    m.wheels_only = len(sys.argv) > 5 and sys.argv[5] == "wheels"
    m.no_proj = len(sys.argv) > 5 and sys.argv[5] == "none"
    m.wheels_knees = len(sys.argv) > 5 and sys.argv[5] == "wk"
    # Y4 step 1: argv[6] = wheel speed-fade start f0 in rad/s (0 = off; fade ends at 39.8);
    #            argv[7] = calf target cap qmax in rad (0 = off), e.g. -0.94
    import math
    f0 = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
    qm = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    assert math.isfinite(f0) and (f0 == 0.0 or 0.0 < f0 < 39.8), f"fade start {f0} must be 0 or in (0, 39.8)"
    assert math.isfinite(qm) and (qm == 0.0 or -2.80 <= qm < -0.86), f"calf qmax {qm} must be 0 or in [-2.80, -0.86)"
    if f0 > 0.0:
        m.fade_f0 = f0
    if qm != 0.0:
        qmax = qm
        cap = torch.full((1, 16), 1e9)
        for j, d in ((2, CALF_DEFAULT[0]), (6, CALF_DEFAULT[1]), (10, CALF_DEFAULT[2]), (14, CALF_DEFAULT[3])):
            cap[0, j] = (qmax - d) / SCALE[j]
        m.acap = cap
        m.calf_on = True
    # Objective A knee guard: argv[8] = "m0,m1,m2,tp,B" (rad, rad, rad, s, N m), e.g. 0.05,0.15,0.30,0.04,40
    # ("0" or missing = off). B = 0 gives the pure extension-torque fade.
    if len(sys.argv) > 8 and sys.argv[8] not in ("0", ""):
        g0, g1, g2, gt, gb = (float(v) for v in sys.argv[8].split(","))
        assert 0.0 <= g0 < g1 < g2 <= 1.5 and 0.0 <= gt <= 0.1 and 0.0 <= gb <= 77.42, f"bad guard spec {sys.argv[8]}"
        m.guard_m0, m.guard_m1, m.guard_m2, m.guard_tp, m.guard_b, m.guard_on = g0, g1, g2, gt, gb, True
    # Objective A probe: argv[9] = "dth,dc" = rear thigh / rear calf target offsets in rad ("0" or missing = off)
    if len(sys.argv) > 9 and sys.argv[9] not in ("0", ""):
        # "dth,dc" (rear thigh, rear calf) or "dth,dc,fth,fc" (+ front thigh, front calf), rad
        vals = [float(v) for v in sys.argv[9].split(",")] + [0.0, 0.0]
        dth, dc, fth, fc = vals[:4]
        assert max(abs(v) for v in (dth, dc, fth, fc)) <= 0.3, f"bad offsets {sys.argv[9]}"
        ro = torch.zeros(1, 16)
        ro[0, 9] = ro[0, 13] = dth / SCALE[9]
        ro[0, 10] = ro[0, 14] = dc / SCALE[10]
        ro[0, 1] = ro[0, 5] = fth / SCALE[1]
        ro[0, 2] = ro[0, 6] = fc / SCALE[2]
        m.roff = ro
    # argv[10] = "lo,hi": forward-command gate of the offsets in m/s ("0" or missing = always on)
    if len(sys.argv) > 10 and sys.argv[10] not in ("0", ""):
        gv = sys.argv[10].split(",")                         # "lo,hi" or "lo,hi,all" (all = gate the knee guard too)
        glo, ghi = float(gv[0]), float(gv[1])
        assert 0.0 <= glo < ghi <= 10.0, f"bad offset gate {sys.argv[10]}"
        m.gate_lo, m.gate_hi = glo, ghi
        m.gate_all = len(gv) > 2 and gv[2] == "all"
    # argv[11] = free_w in rad/s: the wheel bound is released below this wheel speed ("0" or missing = off)
    if len(sys.argv) > 11 and sys.argv[11] not in ("0", ""):
        m.free_w = float(sys.argv[11])
        assert 20.0 <= m.free_w <= 45.0, f"bad free_w {sys.argv[11]}"
    m = torch.jit.script(m)
    torch.jit.save(m, sys.argv[2])
    print("saved", sys.argv[2])
