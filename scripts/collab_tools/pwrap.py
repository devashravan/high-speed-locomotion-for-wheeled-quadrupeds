"""Posture wrapper (28 Nov, the team lead: posture on e6 first). A MEASUREMENT / teacher tool around any policy jit: no
training, stateless. Everything except the wheel speed cap fades in with the forward command (newest command frame):
0 below gate lo, full above gate hi.
  fh ft fc / rh rt rc   constant target offsets, rad, front / rear hip (+ = outward on both sides), thigh, calf
  fw rw                 wheel speed target offsets, rad/s
  wcap0,wcap1           wheel motoring torque faded to zero between these wheel speeds (rad/s): the wheel cannot be
                        driven above wcap1 (the team lead: up to 40, not above). 0 = off. Not gated.
  kpf, dead             pitch feedback on leg LENGTH from the projected gravity (mean of the history frames, x
                        component = sin(pitch), + = nose down): nose-up beyond `dead` extends the rear legs
                        (calf += kpf e, thigh -= kpf e / 2), nose-down beyond `dead` extends the front legs.
  ph, pp                offsets added to the policy's pose command (height m, pitch rad) in every history frame
Obs layout (deploy.yaml): term-major, oldest first: command 3, ang vel 3, gravity 3, joint pos 16, joint vel 16,
last action 16, pose command 3. Actions per leg hip thigh calf wheel, FL FR RL RR.
Usage: pwrap.py <in_jit> <out_jit> "k=v,k=v,..."      e.g. "gate=5:6,rt=-0.04,rc=0.05,wcap=39.2:40" """
import sys
from typing import List

import torch

SCALE = [0.125, 0.25, 0.25, 5.0] * 4
POS = [1.0, 1.0, 1.0, 0.0] * 4


def _side_gap(q: torch.Tensor) -> torch.Tensor:
    """Same-side front-rear axle distance [N, 2] (left, right) from absolute joint angles [N, 16] (legs FL FR RL RR,
    hip / thigh / calf / wheel), sagittal plane, hip abduction ignored. Hips at x = +-0.2235 m, thigh 0.25 m, calf to
    axle 0.2209 m (xmls/dhav1w.xml); at the default pose the front axle is +6 mm and the rear -84 mm from its hip."""
    t = torch.stack([q[:, 1], q[:, 5], q[:, 9], q[:, 13]], dim=1)          # thigh angles FL FR RL RR
    k = torch.stack([q[:, 2], q[:, 6], q[:, 10], q[:, 14]], dim=1)         # calf angles
    lx = -0.25 * torch.sin(t) - 0.2209 * torch.sin(t + k)                  # axle x from its hip
    lz = -0.25 * torch.cos(t) - 0.2209 * torch.cos(t + k)
    dx = 0.447 + lx[:, 0:2] - lx[:, 2:4]                                   # front minus rear, left and right
    dz = lz[:, 0:2] - lz[:, 2:4]
    return torch.sqrt(dx * dx + dz * dz)


class PWrap(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("off", torch.zeros(1, 16))        # constant offsets, action units
        self.register_buffer("ext_r", torch.zeros(1, 16))      # rear leg extension pattern per unit e, action units
        self.register_buffer("ext_f", torch.zeros(1, 16))
        self.register_buffer("s", torch.tensor(SCALE).unsqueeze(0))
        self.register_buffer("pos", torch.tensor(POS).unsqueeze(0))
        mh, mp = torch.zeros(1, 360), torch.zeros(1, 360)      # pose-command block of a 6-frame observation (342..359)
        mh[0, 342:360:3] = 1.0
        mp[0, 343:360:3] = 1.0
        cm, cd, t0 = torch.zeros(1, 16), torch.zeros(1, 16), torch.zeros(1, 16)
        for j, dflt in ((2, -1.44), (6, -1.44), (10, -1.3752800226211548), (14, -1.3752800226211548)):
            cm[0, j], cd[0, j], t0[0, j] = 1.0, dflt, -1.25
        self.register_buffer("cmask", cm)
        self.register_buffer("cdef", cd)
        self.register_buffer("th0", t0)
        self.kv = 0.0
        self.s1_on = False
        self.s1_ua, self.s1_rl, self.s1_yt = 0.0, 0.0, 0.0
        self.s1_kf, self.s1_rq = 0.0, 0.0
        self.s1_x2 = 0.0
        self.ld = 0.0
        self.register_buffer("ld_mask", torch.zeros(1, 16))
        self.ld_k = 1
        self.le = 0.0
        self.register_buffer("le_mask", torch.zeros(1, 16))
        self.smw0 = 0.1
        self.smw1 = 0.0
        self.ag_back = False
        self.ag_k = 0.0
        self.register_buffer("ag_kmask", torch.zeros(1, 16))
        self.vg0 = 0.0
        self.vg1 = 0.0
        # estimator veto (ev / evo, 30 Nov, design review 194): dummies so that TorchScript compiles when it is off
        self.ev_on = False
        self.ev_o = False
        self.ev0 = 4.8
        self.ev1 = 5.5
        self.est = torch.nn.Identity()
        self.register_buffer("ev_slice", torch.arange(1))
        self.register_buffer("ev_midx", torch.arange(360))
        self.register_buffer("ev_msgn", torch.ones(360))
        self.ag_on = False
        self.register_buffer("ag_gain", torch.zeros(1, 16))
        self.register_buffer("ag_cen", torch.zeros(1, 16))
        self.qg = 0.0
        self.register_buffer("s1_rear4", torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
        self.register_buffer("s1_kf4", torch.zeros(1, 4))      # knee fold per leg (FL FR RL RR), rad
        rm, wl, wr = torch.zeros(1, 16), torch.zeros(1, 16), torch.zeros(1, 16)
        rm[0, 9] = rm[0, 10] = rm[0, 13] = rm[0, 14] = 1.0    # rear thigh / calf channels
        wl[0, 3] = wl[0, 11] = 1.0                            # left wheels (FL, RL)
        wr[0, 7] = wr[0, 15] = 1.0                            # right wheels (FR, RR)
        self.register_buffer("s1_rmask", rm)
        self.register_buffer("s1_wl", wl)
        self.register_buffer("s1_wr", wr)
        self.pg_on = False
        self.pg_d, self.pg_w, self.pg_t, self.pg_v = 0.50, 0.15, 0.05, 2.0
        self.pg_k = 0.0
        self.cq_l = 0.0
        self.cq_c = 0.0
        self.cq_roll = 1.0
        self.cq_c0 = 0.0
        self.cq_ll = 0.0
        self.ga_d = 0.0
        self.ga_w0 = 30.0
        self.ga_w1 = 36.0
        self.ga_c0 = 4.0
        self.yc_y = 0.0
        self.yc_c0 = 5.5
        self.cm_q0 = 0.0
        self.cm_q1 = 0.0
        self.cm_c = 5.3
        self.gl_lo = 0.0
        self.gl_hi = 0.0
        self.gq_lo = 0.0
        self.gq_hi = 0.0
        self.gq_cf = 2.5
        self.gq_dd = 0.3
        self.pg_tf = 0.0
        self.pg_tr = 0.0
        self.register_buffer("pg_t4", torch.zeros(1, 4))      # thigh shift per leg at full guard, rad (front -, rear +)
        jd, pl, pr = torch.zeros(1, 16), torch.zeros(1, 16), torch.zeros(1, 16)
        for j, v in ((1, 0.65), (5, 0.65), (9, 0.87), (13, 0.87), (2, -1.44), (6, -1.44),
                     (10, -1.3752800226211548), (14, -1.3752800226211548)):
            jd[0, j] = v
        pl[0, 2] = pl[0, 10] = 1.0                            # left side calf channels (FL, RL)
        pr[0, 6] = pr[0, 14] = 1.0                            # right side (FR, RR)
        self.register_buffer("jdef", jd)
        self.register_buffer("pg_left", pl)
        self.register_buffer("pg_right", pr)
        self.register_buffer("pg_cap", torch.zeros(1, 16))
        self.register_buffer("pg_mask", torch.zeros(1, 16))
        self.kc_on = False
        self.register_buffer("kcap", torch.zeros(1, 16))
        self.register_buffer("kcmask", torch.zeros(1, 16))
        self.cmap_on = False
        self.cm_gate = False
        self.register_buffer("cm_x0", torch.zeros(1, 1, 1))
        self.register_buffer("cm_dx", torch.ones(1, 1, 1))
        self.register_buffer("cm_sl", torch.zeros(1, 1, 1))
        self.drive_on = False
        self.register_buffer("tgain", torch.zeros(1, 16))
        self.register_buffer("kgain", torch.zeros(1, 16))
        self.emax = 0.2
        self.go_lo = 0.0
        self.go_hi = 0.0
        self.wg_lo = 0.0
        self.wg_hi = 0.0
        self.register_buffer("mask_h", mh)
        self.register_buffer("mask_p", mp)
        self.gate_lo = 0.0
        self.gate_hi = 0.0
        self.wcap0 = 0.0
        self.wcap1 = 40.0
        self.kpf = 0.0
        self.wo_lo = 0.0
        self.wo_hi = 0.0
        self.dead = 0.035
        self.ph = 0.0
        self.pp = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        c_orig = x[:, 0:3 * h:3]                     # the commands as given, before any rule below changes them
        if self.ev_on:
            # ESTIMATOR VETO ev=V0:V1 (30 Nov, design review). The sprint rules switched on from wheel speed and a
            # leg-odometry estimate; on obstacle courses, where the robot rolls at ~3.2 m/s with the wheels near
            # 34 rad/s, single fast leg samples let them through (55 of 502 slow rows on recorded runs). The base
            # policy carries its own frozen forward-speed estimator; its output on the input as given and on the
            # left-right mirror, averaged, is vhat (reads 0.4-0.6 m/s low in the sprint, within 0.15 m/s below
            # 5 m/s). Factor = clamp((vhat - V0) / (V1 - V0), 0, 1); it multiplies the sprint mask of the stage 1
            # rules (ld, le, ag ...), and with evo=1 also the gate of the constant offsets (fc, rt, rc ...).
            xm0 = x.index_select(1, self.ev_midx) * self.ev_msgn
            vh0 = 0.5 * (self.est(x.index_select(1, self.ev_slice))[:, 0]
                         + self.est(xm0.index_select(1, self.ev_slice))[:, 0])
            evf = ((vh0 - self.ev0) / (self.ev1 - self.ev0)).clamp(0.0, 1.0)
        else:
            evf = torch.ones_like(x[:, 0])
        if self.yc_y > 0.0:
            # YAW COMMAND LIMIT AT SPRINT COMMANDS (30 Nov, push recovery of the 6.5 m/s line). After a 250 N side
            # push at top speed the line hold asks for up to 0.9 rad/s of yaw for ~3 s; m4 answers by leaving its
            # sprint (6.15 -> 4.3 m/s) and is not back within the 4 s the battery allows (m3 holds 5.5). Rule: for a
            # given forward command above yc_c0 (full from yc_c0 + 1) the yaw command the policy SEES is clipped to
            # +-yc_y rad/s: it steers back more slowly but keeps its speed.
            wy0 = x[:, 2:3 * h:3]
            hy = ((c_orig - self.yc_c0) / 1.0).clamp(0.0, 1.0)
            wy1 = wy0 + hy * (wy0.clamp(-self.yc_y, self.yc_y) - wy0)
            x = torch.cat([torch.stack([x[:, 0:3 * h:3], x[:, 1:3 * h:3], wy1], dim=2).reshape(x.shape[0], 3 * h),
                           x[:, 3 * h:]], dim=1)
        if self.cm_q1 > 0.0:
            # MODERATE SHAKE -> HAND-OVER GAIT (30 Nov, for the 6.5 m/s line). m2a's clean sprint has Q <= 2.9 (3.9 with
            # 10 ms delay); with 30 ms delay Q reaches 4.7 (p90) / 6.7 (p99) and the wheels touch in 12 of 12 dashes,
            # and after a side push it does not get back to speed. In the half-way gait it shows at command ~5.3
            # (5.07 m/s) the delayed contacts were 1 of 12. Rule: as Q goes cm_q0 -> cm_q1 the forward command it
            # sees goes from the given one down to cm_c (only for given commands above cq_c0, full from + 1).
            wbm = 3 * h
            avm = x[:, wbm:wbm + 3 * h] / 0.25
            qm = torch.amax(avm[:, 0::3].abs() + avm[:, 1::3].abs(), dim=1)
            sm = ((qm - self.cm_q0) / (self.cm_q1 - self.cm_q0)).clamp(0.0, 1.0).unsqueeze(1)
            sm = sm * ((c_orig - self.cq_c0) / 1.0).clamp(0.0, 1.0)
            cm0 = x[:, 0:3 * h:3]
            cm1 = cm0 - sm * (cm0 - self.cm_c).clamp(min=0.0)
            x = torch.cat([torch.stack([cm1, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h),
                           x[:, 3 * h:]], dim=1)
        if self.cq_l > 0.0:
            # SHAKE -> SLOWER COMMAND (30 Nov; the team lead: "whenever it detects an obstacle switch back"). On 10 cm
            # obstacles the policy keeps pushing with full sprint effort at command 7 while the trunk is down to
            # 2.6 m/s, and under the flipped braking law that thrash ends in a self-collision. Q = largest
            # |roll rate| + |pitch rate| (rad/s) over the stored frames. From Q = cq_l to 1.25 cq_l the forward
            # command the policy SEES (every history frame) is pulled down to cq_c: on rough ground it behaves as it
            # does at that calm command, on a quiet flat sprint nothing changes. Stateless (6 frames = 0.12 s).
            wbs = 3 * h
            avs = x[:, wbs:wbs + 3 * h] / 0.25
            # cq_roll = weight of the roll rate in Q (1 = both, 0 = pitch rate only: a side push rolls the trunk,
            # a wheel strike pitches it)
            qs = torch.amax(self.cq_roll * avs[:, 0::3].abs() + avs[:, 1::3].abs(), dim=1)
            lq = torch.full_like(qs, self.cq_l)
            if self.cq_ll > 0.0:
                # cq_ll = the threshold while the wheels are still slow (calm gait): measured Q (tools/mars_qstat.py,
                # s3d, flipped law): calm gait on flat <= 0.9 incl. its launch, calm gait on 4-10 cm obstacles median
                # 1.1-2.0; sprint on flat 2.5-3.1, up to 6.1 with 30 ms delay. So the calm gait may only speed up into
                # the sprint over quiet ground (Q < cq_ll), and the sprint is dropped only by a real hit (Q >= cq_l).
                # The threshold moves from cq_ll to cq_l over the same wheel-speed window as the gentle rule.
                jq0 = h * 25 + 16 * (h - 1)
                wq = (x[:, jq0 + 3] + x[:, jq0 + 7] + x[:, jq0 + 11] + x[:, jq0 + 15]) / (4.0 * 0.05)
                lq = self.cq_ll + (self.cq_l - self.cq_ll) * ((wq - self.ga_w0) / (self.ga_w1 - self.ga_w0)).clamp(0.0, 1.0)
            ss = ((qs - lq) / (0.25 * lq)).clamp(0.0, 1.0).unsqueeze(1)
            c0 = x[:, 0:3 * h:3]
            if self.cq_c0 > 0.0:                     # only commands above cq_c0 are touched (full from cq_c0 + 1)
                ss = ss * ((c_orig - self.cq_c0) / 1.0).clamp(0.0, 1.0)      # gate on the GIVEN command
            c1 = c0 - ss * (c0 - self.cq_c).clamp(min=0.0)
            x = torch.cat([torch.stack([c1, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h),
                           x[:, 3 * h:]], dim=1)
        if self.ga_d > 0.0:
            # GENTLE WHENEVER SLOW (30 Nov). Every test track starts 3 m of flat ground before the first obstacle,
            # and bars come every 2 m: at command 7 the policy launches flat out, meets the first bar at ~3.5 m/s and
            # then re-launches flat out after every hit. Rule: while the wheels are slow the policy sees at most
            # (wheel rolling speed + ga_d) m/s as its forward command, so it accelerates in its calm gait; from mean
            # wheel speed ga_w0 to ga_w1 rad/s the real command comes back (the sprint then starts from a roll).
            # Only commands above ga_c0 are touched (full effect from ga_c0 + 1). Stateless; reverse and low
            # commands unchanged. The wheels stay near their ceiling in the sprint, so this never closes again on
            # its own; the shake rule above is what brings the wheels back down after a hit.
            jg0 = h * 25 + 16 * (h - 1)
            wmg = (x[:, jg0 + 3] + x[:, jg0 + 7] + x[:, jg0 + 11] + x[:, jg0 + 15]) / (4.0 * 0.05)
            vwg = wmg.clamp(min=0.0) * 0.086
            limr = vwg + self.ga_d
            if self.gq_hi > 0.0:
                # gq = QLO:QHI:CF:DD (30 Nov). Command limit 3.0 is safe on every obstacle under the flipped law
                # (36 of 36), 3.5 / 4.5 are not quite (17 / 16 of 18), and the calm gait is quiet on flat ground
                # (Q <= 0.9) but not on obstacles (median 1.1-2.0). So the calm gait may only SPEED UP over quiet
                # ground: as the shake Q of the last 6 steps goes QLO -> QHI the command it sees goes from
                # (rolling speed + ga_d) down to max(CF, rolling speed - DD). On rough ground it settles near CF.
                wbg = 3 * h
                avg = x[:, wbg:wbg + 3 * h] / 0.25
                qg2 = torch.amax(avg[:, 0::3].abs() + avg[:, 1::3].abs(), dim=1)
                sg = ((qg2 - self.gq_lo) / (self.gq_hi - self.gq_lo)).clamp(0.0, 1.0)
                limr = (1.0 - sg) * limr + sg * (vwg - self.gq_dd).clamp(min=self.gq_cf)
            lim = limr.unsqueeze(1)
            opn1 = ((wmg - self.ga_w0) / (self.ga_w1 - self.ga_w0)).clamp(0.0, 1.0)
            if self.gl_hi > 0.0:
                # LEG LATCH gl=B0:B1 (30 Nov, for the 6.5 m/s line). In m2a's sprint the wheels turn SLOWER than in
                # the calm gait (mean 14-23 rad/s against 29-36: tools/mars_lstat.py), so the wheel-speed switch
                # closes again as soon as the legs take over and the policy sticks at 5.07 m/s. Second way to be
                # "open": B = the quietest leg's own largest |thigh speed| over the stored frames. All four thighs
                # swing in a trot (m2a sprint B 5.7-8.4, hand-over at command 5: 2.6-5.3), the calm gait on flat has
                # B <= 0.3 and a bump kicks one axle at a time (calm gait on 10 cm obstacles: median 1, p95 2.4-4.6).
                jl0 = h * 25
                b0 = (x[:, jl0 + 1:jl0 + 16 * h:16].abs() / 0.05).amax(dim=1)
                b1 = (x[:, jl0 + 5:jl0 + 16 * h:16].abs() / 0.05).amax(dim=1)
                b2 = (x[:, jl0 + 9:jl0 + 16 * h:16].abs() / 0.05).amax(dim=1)
                b3 = (x[:, jl0 + 13:jl0 + 16 * h:16].abs() / 0.05).amax(dim=1)
                bq = torch.minimum(torch.minimum(b0, b1), torch.minimum(b2, b3))
                opn1 = torch.maximum(opn1, ((bq - self.gl_lo) / (self.gl_hi - self.gl_lo)).clamp(0.0, 1.0))
            opn = opn1.unsqueeze(1)
            cg0 = x[:, 0:3 * h:3]
            hi = ((c_orig - self.ga_c0) / 1.0).clamp(0.0, 1.0)      # gate on the GIVEN command (the shake rule may
            #                                                           already have lowered the seen one below ga_c0)
            cut = (1.0 - opn) * hi * (cg0 - lim).clamp(min=0.0)
            x = torch.cat([torch.stack([cg0 - cut, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h),
                           x[:, 3 * h:]], dim=1)
        cx = x[:, 3 * (h - 1)]
        og = torch.ones_like(cx)
        if self.gate_hi > 0.0:
            og = ((cx - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0)
        if self.go_hi > 0.0:                         # fade OUT with the command (a mid-speed band: gate in, gout out)
            og = og * (1.0 - ((cx - self.go_lo) / (self.go_hi - self.go_lo)).clamp(0.0, 1.0))
        if self.wg_hi > 0.0:
            # second gate on the mean wheel speed (rad/s), so the corrections are off at the very start of a launch
            # from standing even when the command is already at maximum. NOTE (design review 167): the wheel radius is
            # 0.086 m and in the sprint the wheels spin near their ceiling whatever the body speed, so this is a
            # "wheels have spun up" gate, not a body-speed gate.
            jvw = h * 25 + 16 * (h - 1)
            wm = (x[:, jvw + 3] + x[:, jvw + 7] + x[:, jvw + 11] + x[:, jvw + 15]) / (4.0 * 0.05)
            og = og * ((wm - self.wg_lo) / (self.wg_hi - self.wg_lo)).clamp(0.0, 1.0)
        if self.ev_o:
            og = og * evf                            # evo=1: the estimator veto also gates the constant offsets
        og = og.unsqueeze(1)
        if self.cmap_on:
            # command calibration (28 Nov evening, tracking; the W2A idea, design review 170): the base under-tracks mid
            # commands (4 -> 3.32), so it is fed command + bump(command), a piecewise-linear table, in EVERY history
            # frame (each frame's own command is remapped, so the history stays consistent).
            c = x[:, 0:3 * h:3]
            seg = (c.unsqueeze(2) - self.cm_x0).clamp(min=0.0)
            seg = torch.minimum(seg, self.cm_dx)
            bump = (seg * self.cm_sl).sum(dim=2)
            if self.cm_gate:
                bump = bump * og                     # cmg=1 (2 Dec): boost only where the offsets' gate is on
            first = torch.stack([c + bump, x[:, 1:3 * h:3], x[:, 2:3 * h:3]], dim=2).reshape(x.shape[0], 3 * h)
            x = torch.cat([first, x[:, 3 * h:]], dim=1)
        if self.ph != 0.0 or self.pp != 0.0:
            x = x + og * (self.ph * self.mask_h + self.pp * self.mask_p)
        a = self.base(x)
        res = a + og * self.off
        if self.kpf > 0.0:
            g = x[:, 6 * h:9 * h:3].mean(dim=1, keepdim=True)   # mean x component of the projected gravity
            # emax caps the authority (28 Nov: on 10 cm bars an uncapped feedback extended the rear knees by up to
            # 0.6 rad when the nose was thrown up and tipped the robot)
            up = (-g - self.dead).clamp(min=0.0, max=self.emax)
            dn = (g - self.dead).clamp(min=0.0, max=self.emax)
            fb = og * self.kpf * (up * self.ext_r + dn * self.ext_f)
            if self.wo_hi > 0.0:
                # wo=lo:hi (29 Nov, launch dip of m1): the pitch feedback fades OUT as the mean wheel speed rises
                # from lo to hi rad/s, so it acts in the first push from rest only and not in the sprint
                jvo = h * 25 + 16 * (h - 1)
                wmo = (x[:, jvo + 3] + x[:, jvo + 7] + x[:, jvo + 11] + x[:, jvo + 15]) / (4.0 * 0.05)
                fb = fb * (1.0 - ((wmo - self.wo_lo) / (self.wo_hi - self.wo_lo)).clamp(0.0, 1.0)).unsqueeze(1)
            res = res + fb
        if self.kv > 0.0:
            # knee "flick" damping (28 Nov, s1_stride: after lift-off the knee whips straight by inertia, calf -1.42 ->
            # -1.05 rear, and throws the wheel ~70 mm back). Extra braking torque kv * (extension speed) once the knee
            # is straighter than th0, as a shift of the calf target: -kv dq / kp. Stance push-off (knee more bent
            # than th0) is untouched.
            jp0 = h * 9 + 16 * (h - 1)
            jv1 = h * 25 + 16 * (h - 1)
            qa = x[:, jp0:jp0 + 16] + self.cdef
            dqk = (x[:, jv1:jv1 + 16] / 0.05).clamp(min=0.0)
            ramp = ((qa - self.th0) / 0.1).clamp(0.0, 1.0)
            shift = (self.kv * dqk * ramp / 40.0).clamp(max=0.6)
            res = res - og * self.cmask * shift / self.s
        if self.drive_on:
            # 28 Nov evening (speed): make the THIGH an engine and add knee push. s2_power.py: in the sprint the thighs
            # absorb 50-76 W each and give only 8-12 W. "Drive" = extra torque along the motion (negative damping):
            #   thigh: tk * (backward sweep speed), any time the leg sweeps back (tkf front, tkr rear), N m per rad/s
            #   knee:  kk * (extension speed) while the knee is more bent than th0 (stance push-off; the flick region
            #          straighter than th0 is left to the damper above)
            jp2 = h * 9 + 16 * (h - 1)
            jv2 = h * 25 + 16 * (h - 1)
            dqa = (x[:, jv2:jv2 + 16] / 0.05).clamp(min=0.0, max=12.0)
            qa2 = x[:, jp2:jp2 + 16] + self.cdef
            bent = ((self.th0 - qa2) / 0.1).clamp(0.0, 1.0)
            res = res + og * (self.tgain * dqa + self.kgain * dqa * bent) / 40.0 / self.s
        if self.s1_on:
            # SPEED PLAN STAGE 1 probes (29 Nov, rules from design review 180). They act only on a straight sprint: newest
            # command cx >= 5.5, |cy| < 0.05, |cw| < 0.1, mean wheel speed >= 34 rad/s; otherwise the base is untouched.
            jv4 = h * 25 + 16 * (h - 1)
            jp4 = h * 9 + 16 * (h - 1)
            cy4 = x[:, 3 * (h - 1) + 1]
            cw4 = x[:, 3 * (h - 1) + 2]
            wm4 = (x[:, jv4 + 3] + x[:, jv4 + 7] + x[:, jv4 + 11] + x[:, jv4 + 15]) / (4.0 * 0.05)
            sm = ((cx >= 5.5) & (cy4.abs() < 0.05) & (cw4.abs() < 0.1) & (wm4 >= 34.0)).to(res.dtype).unsqueeze(1)
            if self.vg1 > 0.0:
                # vg=V0:V1 (30 Nov): the sprint rules switch on at wheel speed 34 rad/s, which the calm start reaches
                # at 2.6 m/s, 0.24 s before the largest nose dip of the launch. Leg odometry: for a leg in stance the
                # trunk moves at about rim speed + thigh sweep, 0.086 x wheel speed + 0.40 x thigh rate (backward +);
                # the largest value over the four legs and the six stored frames is about the trunk speed (6.3 in the
                # sprint, about 4 in the early launch). The rules fade in from V0 to V1 m/s of that estimate.
                jv9 = h * 25
                vv = x[:, jv9:jv9 + 16 * h] / 0.05
                est = torch.amax(0.086 * vv[:, 3::4] + 0.40 * vv[:, 1::4], dim=1)
                vgate = ((est - self.vg0) / (self.vg1 - self.vg0)).clamp(0.0, 1.0).unsqueeze(1)
            else:
                vgate = torch.ones_like(sm)
            if self.smw1 > 0.0:
                # smw=W0:W1 (30 Nov): soft yaw gate instead of the hard |yaw command| < 0.1: full strength up to W0,
                # zero from W1 (rad/s). After a push the line hold asks for yaw for some seconds; with the hard gate
                # the rule is off all that time and the speed comes back only to the base policy's.
                yg4 = ((self.smw1 - cw4.abs()) / (self.smw1 - self.smw0)).clamp(0.0, 1.0)
                sm = ((cx >= 5.5) & (cy4.abs() < 0.05) & (wm4 >= 34.0)).to(res.dtype).unsqueeze(1) * yg4.unsqueeze(1)
            sm = sm * vgate
            sm = sm * evf.unsqueeze(1)               # estimator veto (ones when ev is off)
            if self.s1_ua > 0.0:
                # 1a thigh swing un-braking: where the wheel is spinning up (unloaded), the knee is driving and the
                # thigh is braking, move the thigh target s1_ua of the way toward zero PD torque (at most 0.03 rad)
                u4 = x[:, jp4:jp4 + 16]
                v4 = x[:, jv4:jv4 + 16] / 0.05
                vp4 = x[:, jv4 - 16:jv4] / 0.05
                tq4 = 40.0 * (res * self.s - u4) - v4
                tt, vt = tq4[:, 1::4], v4[:, 1::4]
                tk, vk = tq4[:, 2::4], v4[:, 2::4]
                dw = v4[:, 3::4] - vp4[:, 3::4]
                cond = ((dw > 0.5) & (tk * vk > 0.0) & (tt * vt < 0.0)).to(res.dtype)
                d4 = (-self.s1_ua * tt / 40.0).clamp(-0.03, 0.03) * cond * sm
                z4 = torch.zeros_like(d4)
                res = res + torch.stack([z4, d4 / 0.25, z4, z4], dim=2).reshape(res.shape[0], 16)
            if self.s1_rl > 0.0:
                # 1b rear-leg timing: rear thigh / knee outputs = (1 - s1_rl) new + s1_rl previous action (~5 ms lag)
                la4 = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * (h - 1) + 16]
                res = res + self.s1_rmask * (self.s1_rl * sm) * (la4 - res)
            if self.ld != 0.0:
                # LEAD (30 Nov, speed on the calm gait). Physics-rate audit of m3 (tools/s3_gait.txt, stance profile):
                # the REAR leg is still speeding up its backward sweep when its wheel lands (sweep 0.5 -> 1.6 m/s in
                # the last 15 ms of swing, 1.94 at touchdown, 2.81 at lift-off; the front leg holds 2.64-2.75 all
                # through), so the rear tyre lands sliding forward and brakes with up to 60 N for the first fifth of
                # the stance. The 29 Nov probe that LAGGED the rear leg lost 0.12 / 0.22 m/s for 20 / 40 %. This is
                # the opposite: the chosen outputs are extrapolated, out = new + ld * (new - previous action), about
                # ld x 20 ms of phase lead, so the leg starts its backward sweep earlier. Sprint rows only (sm).
                # ldk = 2: the difference is taken over two control steps and halved (same lead at the stride
                # frequency, gain 1 instead of (1 + ld) / (1 - ld) at 25 Hz, so sensor noise is not amplified).
                if self.ld_k == 2:
                    la5 = x[:, 41 * h + 16 * (h - 2):41 * h + 16 * (h - 2) + 16]
                    res = res + self.ld_mask * (0.5 * self.ld * sm) * (res - la5)
                else:
                    la5 = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * (h - 1) + 16]
                    res = res + self.ld_mask * (self.ld * sm) * (res - la5)
            if self.le != 0.0:
                # second lead channel (le / lem), e.g. a LAG on the front thighs together with the rear-thigh lead
                la7 = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * (h - 1) + 16]
                res = res + self.le_mask * (self.le * sm) * (res - la7)
            if self.ag_on:
                # STRIDE GAIN (30 Nov): the chosen thigh / knee outputs swing ag more about their sprint mean (centre
                # in action units, measured on m3's dash: front thigh 0.92, rear thigh 1.0, front knee -0.24, rear
                # knee 0.0): out = new + ag * (new - centre). Same rhythm, longer (or shorter, ag < 0) stroke.
                if self.ag_back:
                    # agb=1: only the part of the swing BEHIND the centre grows (output above the centre = thigh
                    # further back), so the forward end of the rear stroke, where the same-side wheels are closest,
                    # stays where it was
                    ext = sm * self.ag_gain * (res - self.ag_cen).clamp(min=0.0)
                    res = res + ext
                    if self.ag_k != 0.0:
                        # agk=K: the same leg's KNEE extends by K x the extra thigh angle, so the leg gets longer as
                        # it reaches further back and the rear hip is not lowered (rear thigh back alone = nose-up:
                        # 31 mm lower rear hips for 42 mm more reach; +0.15 rad of knee holds the height)
                        res = res + self.ag_k * torch.roll(ext, shifts=1, dims=1) * self.ag_kmask
                else:
                    res = res + sm * self.ag_gain * (res - self.ag_cen)
            if self.s1_yt > 0.0:
                # 1c wheel trim against weaving: mean yaw rate of the last three frames; slow the wheels on the side
                # that is running ahead by up to 0.5 rad/s
                wb4 = 3 * h
                z3 = (x[:, wb4 + 3 * (h - 3) + 2] + x[:, wb4 + 3 * (h - 2) + 2] + x[:, wb4 + 3 * (h - 1) + 2]) / (3.0 * 0.25)
                amt = (((z3.abs() - 0.05).clamp(min=0.0) * self.s1_yt).clamp(max=0.5) / 5.0).unsqueeze(1)
                rgt = (z3 > 0.0).to(res.dtype).unsqueeze(1)
                res = res - sm * amt * (rgt * self.s1_wr + (1.0 - rgt) * self.s1_wl)
            if self.s1_kf > 0.0:
                # 1f deeper knee fold in swing: while the thigh swings forward faster than 2 rad/s, the calf target
                # is s1_kf rad more folded; it is released as the thigh slows before touchdown
                v5 = x[:, jv4:jv4 + 16] / 0.05
                sw5 = (v5[:, 1::4] < -2.0).to(res.dtype) * sm
                z5 = torch.zeros_like(sw5)
                res = res - torch.stack([z5, z5, sw5 * self.s1_kf4 / 0.25, z5], dim=2).reshape(res.shape[0], 16)
            if self.s1_rq > 0.0:
                # 1e rear calf rotation before touchdown: rear leg unloaded (wheel not slowing) and its knee extending
                # faster than 4 rad/s = the reach just before landing; knee target + s1_rq rad, thigh - 0.48 s1_rq
                # (sagittal Jacobian at thigh 0.85, knee -1.65: the axle's fore-aft position is unchanged)
                v6 = x[:, jv4:jv4 + 16] / 0.05
                vp6 = x[:, jv4 - 16:jv4] / 0.05
                lt6 = ((v6[:, 2::4] > 4.0) & ((v6[:, 3::4] - vp6[:, 3::4]) > 0.0)).to(res.dtype) * sm * self.s1_rear4
                z6 = torch.zeros_like(lt6)
                res = res + torch.stack([z6, lt6 * (-0.48 * self.s1_rq / 0.25), lt6 * (self.s1_rq / 0.25), z6],
                                        dim=2).reshape(res.shape[0], 16)
            if self.s1_x2 > 0.0:
                # x2 thigh track (29 Nov, design review 181): in the forward swing of a REAR leg the knee does positive work
                # (20-24 W) while the same leg's thigh absorbs. Where the thigh swings forward faster than 2 rad/s,
                # the wheel is spinning up (unloaded: + 0.5 rad/s in one 20 ms step) and the knee makes more than
                # 10 W: thigh target - min(0.03, 3 / (40 |v_thigh|)) rad (up to 3 W more thigh power), knee target
                # - min(0.15, 3 / P_knee) * T_knee / 40 rad (up to 3 W less knee power). s1_x2 multiplies both.
                u7 = x[:, jp4:jp4 + 16]
                v7 = x[:, jv4:jv4 + 16] / 0.05
                vp7 = x[:, jv4 - 16:jv4] / 0.05
                tq7 = 40.0 * (res * self.s - u7) - v7
                vt7, tk7, vk7 = v7[:, 1::4], tq7[:, 2::4], v7[:, 2::4]
                pk7 = tk7 * vk7
                on7 = ((vt7 < -2.0) & ((v7[:, 3::4] - vp7[:, 3::4]) > 0.5) & (pk7 > 10.0)).to(res.dtype)
                on7 = on7 * sm * self.s1_rear4
                dt7 = -(3.0 * self.s1_x2 / (40.0 * vt7.abs().clamp(min=2.0))).clamp(max=0.03 * self.s1_x2) * on7
                dk7 = -(3.0 * self.s1_x2 / pk7.clamp(min=10.0)).clamp(max=0.15 * self.s1_x2) * tk7 / 40.0 * on7
                z7 = torch.zeros_like(dt7)
                res = res + torch.stack([z7, dt7 / 0.25, dk7 / 0.25, z7], dim=2).reshape(res.shape[0], 16)
        if self.kc_on:
            # knee target LEAD cap (28 Nov night, flipped braking curve; design review 175). With kp 40 a stance knee
            # torque of 35-39 N m means the calf target sits ~0.9 rad beyond the knee; at lift-off the load goes and
            # the motor itself launches the knee. Cap: the calf target never leads the observed knee angle by more
            # than kcap rad in the EXTENDING direction (fkc front, rkc rear). Feed-forward, needs no braking torque.
            jp3 = h * 9 + 16 * (h - 1)
            lead_max = (x[:, jp3:jp3 + 16] + self.kcap) / self.s
            res = torch.where(self.kcmask > 0.5, torch.minimum(res, lead_max), res)
        if self.pg_on:
            # PREDICTIVE same-side wheel guard (28 Nov night, design review 176). Forensics (tools/s4_p2m.txt): under mirrored
            # braking + 30 ms delay the FRONT knee whips straight (16.5 rad/s, no torque available past 12.2) and
            # throws the front wheel into the same-side rear wheel. Guard: axle distance d of each side by forward
            # kinematics from the observed joint angles, its rate from the last two frames; when the distance
            # predicted pg_t s ahead is under pg_d and the wheels are closing, the calf target lead of that side is
            # capped (front pgf, rear pgr rad). Opening strides keep their full stance target.
            jpa = h * 9 + 16 * (h - 1)
            jpb = h * 9 + 16 * (h - 2)
            da = _side_gap(x[:, jpa:jpa + 16] + self.jdef)
            db = _side_gap(x[:, jpb:jpb + 16] + self.jdef)
            dd = (da - db) / 0.02
            d50 = da + self.pg_t * dd.clamp(max=0.0)
            g = ((self.pg_d - d50) / self.pg_w).clamp(0.0, 1.0) * (-dd / self.pg_v).clamp(0.0, 1.0)
            gfull = g[:, 0:1] * self.pg_left + g[:, 1:2] * self.pg_right
            lead = res * self.s - x[:, jpa:jpa + 16]
            # pg_k (rad per rad/s): the cap shrinks with the knee's observed EXTENSION speed, so the drive is cut while
            # the knee is still below its no-load speed and braking torque still exists (forensics: the front knee
            # extends at 6-8 rad/s for ~40 ms of stance before it passes 12.2 rad/s)
            jvg = h * 25 + 16 * (h - 1)
            dqe = (x[:, jvg:jvg + 16] / 0.05).clamp(min=0.0, max=20.0)
            exc = (lead - (self.pg_cap - self.pg_k * dqe).clamp(min=-0.3)).clamp(min=0.0) * self.pg_mask
            res = res - gfull * exc / self.s
            if self.pg_tf != 0.0 or self.pg_tr != 0.0:
                # THIGH actuation of the guard (30 Nov). Under the flipped braking law the knee has no torque left
                # past 12.2 rad/s, so a guard that acts on the calf target cannot stop the over-travel; the thigh
                # motors sweep at <= 7 rad/s, where the flipped curve still gives the full 38.7 N m. While the guard
                # of a side is on: front thigh target pg_tf rad FORWARD (axle forward), rear thigh target pg_tr rad
                # BACK (axle back). Sagittal Jacobian ~0.35 m/rad. Gated by the forward command like the offsets.
                gs = torch.stack([g[:, 0], g[:, 1], g[:, 0], g[:, 1]], dim=1)          # FL FR RL RR
                tsh = gs * self.pg_t4 * og
                zt = torch.zeros_like(tsh)
                res = res + torch.stack([zt, tsh / 0.25, zt, zt], dim=2).reshape(res.shape[0], 16)
        if self.wcap0 > 0.0:
            jv0 = h * 25 + 16 * (h - 1)
            dq = x[:, jv0:jv0 + 16] / 0.05
            hi = torch.clamp(14.0 * (1.0 - dq / 45.0), min=0.0, max=14.0)
            gg = ((self.wcap1 - dq.abs()) / (self.wcap1 - self.wcap0)).clamp(0.0, 1.0)
            whi = (hi * gg / 0.5 + dq) / self.s
            wheel = 1.0 - self.pos
            res = wheel * torch.min(res, whi) + (1.0 - wheel) * res
        if self.qg > 0.0:
            # SHAKE GATE (29 Nov, design review 183; stage 3 students and teachers lose 10 cm blocks: the front wheel reaches
            # the same-side rear wheel). Q = largest |roll rate| + |pitch rate| (rad/s) over the stored frames. The
            # WHOLE correction (every offset above) fades out from Q = qg to Q = 1.25 qg, so on a quiet flat sprint
            # the wrapper acts and after a hit the output is the base policy's own for at least the history length.
            wbq = 3 * h
            av = x[:, wbq:wbq + 3 * h] / 0.25
            qq = torch.amax(av[:, 0::3].abs() + av[:, 1::3].abs(), dim=1)
            gq = ((1.25 * self.qg - qq) / (0.25 * self.qg)).clamp(0.0, 1.0).unsqueeze(1)
            res = a + gq * (res - a)
        return res


if __name__ == "__main__":
    m = PWrap(torch.jit.load(sys.argv[1], map_location="cpu"))
    kv = dict(p.split("=", 1) for p in sys.argv[3].split(",") if "=" in p) if len(sys.argv) > 3 else {}
    f = lambda k: float(kv.get(k, 0.0))                      # noqa: E731
    off = torch.zeros(1, 16)
    HIPS = (1.0, -1.0, 1.0, -1.0)                              # + hip joint = outward on the left legs
    for leg in range(4):
        pre = "f" if leg < 2 else "r"
        off[0, 4 * leg + 0] = HIPS[leg] * f(pre + "h") / SCALE[0]
        off[0, 4 * leg + 1] = f(pre + "t") / SCALE[1]
        off[0, 4 * leg + 2] = f(pre + "c") / SCALE[2]
        off[0, 4 * leg + 3] = f(pre + "w") / SCALE[3]
    assert float(off[0, [1, 2, 5, 6, 9, 10, 13, 14]].abs().max()) * 0.25 <= 0.3 + 1e-6, "leg offset too large"
    assert float(off[0, [0, 4, 8, 12]].abs().max()) * 0.125 <= 0.25 + 1e-6, "hip offset too large"   # 30 Nov: lanes
    assert abs(f("fw")) <= 5.0 and abs(f("rw")) <= 5.0, "wheel offset too large"
    m.off = off
    er, ef = torch.zeros(1, 16), torch.zeros(1, 16)
    for leg in (2, 3):
        er[0, 4 * leg + 2] = 1.0 / SCALE[2]
        er[0, 4 * leg + 1] = -0.5 / SCALE[1]
    for leg in (0, 1):
        ef[0, 4 * leg + 2] = 1.0 / SCALE[2]
        ef[0, 4 * leg + 1] = -0.5 / SCALE[1]
    m.ext_r, m.ext_f = er, ef
    if "gate" in kv:
        lo, hi = (float(v) for v in kv["gate"].split(":"))
        assert 0.0 <= lo < hi <= 10.0
        m.gate_lo, m.gate_hi = lo, hi
    if "wcap" in kv:
        w0, w1 = (float(v) for v in kv["wcap"].split(":"))
        assert 30.0 <= w0 < w1 <= 40.0, "wheel cap must end at or below 40 rad/s"
        m.wcap0, m.wcap1 = w0, w1
    m.kpf, m.ph, m.pp = f("kpf"), f("ph"), f("pp")
    assert 0.0 <= m.kpf <= 5.0 and abs(m.ph) <= 0.1 and abs(m.pp) <= 0.3
    if "dead" in kv:
        m.dead = float(kv["dead"])
    # cmap = "c0:b0;c1:b1;..." = bump added to the forward command at the knots (linear between, 0 outside; the first
    # and last bump must be 0), e.g. "2:0;3:0.5;4:0.45;5:0.2;6:0"
    if "cmap" in kv:
        pts = [tuple(float(v) for v in p.split(":")) for p in kv["cmap"].replace(";", "/").split("/")]   # "/" on the CLI
        assert len(pts) >= 2 and pts[0][1] == 0.0 and pts[-1][1] == 0.0 and all(b[0] > a[0] for a, b in zip(pts, pts[1:]))
        assert max(abs(p[1]) for p in pts) <= 1.0, "command bump too large"
        m.cm_x0 = torch.tensor([p[0] for p in pts[:-1]]).reshape(1, 1, -1)
        m.cm_dx = torch.tensor([b[0] - a[0] for a, b in zip(pts, pts[1:])]).reshape(1, 1, -1)
        m.cm_sl = torch.tensor([(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(pts, pts[1:])]).reshape(1, 1, -1)
        m.cmap_on = True
        m.cm_gate = f("cmg") == 1.0
    # tkf / tkr = thigh drive, kkf / kkr = knee drive in stance (N m per rad/s of backward sweep / extension)
    tg, kg = torch.zeros(1, 16), torch.zeros(1, 16)
    for leg in range(4):
        pre = "f" if leg < 2 else "r"
        tg[0, 4 * leg + 1] = f("tk" + pre)
        kg[0, 4 * leg + 2] = f("kk" + pre)
    assert float(tg.abs().max()) <= 3.0 and float(kg.abs().max()) <= 6.0, "drive gain too large"
    m.tgain, m.kgain = tg, kg
    m.drive_on = bool(float(tg.abs().max() + kg.abs().max()) > 0.0)
    if "gout" in kv:                                           # gout=lo:hi, forward command where everything fades OUT
        o0, o1 = (float(v) for v in kv["gout"].split(":"))
        assert 0.0 <= o0 < o1 <= 10.0
        m.go_lo, m.go_hi = o0, o1
    if "emax" in kv:                                           # cap of the pitch-feedback error (units of g, ~rad)
        m.emax = float(kv["emax"])
        assert 0.0 < m.emax <= 0.2
    if "wo" in kv:                                             # wo=lo:hi, pitch feedback fades out with the wheel speed
        o0, o1 = (float(v) for v in kv["wo"].split(":"))
        assert 0.0 <= o0 < o1 <= 40.0
        m.wo_lo, m.wo_hi = o0, o1
    if "wg" in kv:                                             # wg=lo:hi, mean wheel speed gate in rad/s
        g0, g1 = (float(v) for v in kv["wg"].split(":"))
        assert 5.0 <= g0 < g1 <= 40.0
        m.wg_lo, m.wg_hi = g0, g1
    # kv = knee flick damping, N m per rad/s (0 = off); thf / thr = calf angle (rad) from which it acts, front / rear
    m.kv = f("kv")
    assert 0.0 <= m.kv <= 6.0
    t0 = m.th0.clone()
    t0[0, 2] = t0[0, 6] = float(kv.get("thf", -1.20))
    t0[0, 10] = t0[0, 14] = float(kv.get("thr", -1.35))
    m.th0 = t0
    # speed plan stage 1: ua = thigh swing un-braking fraction (0.1 = 10 % toward zero torque), rl = rear-leg lag
    # fraction (0.2 ~ 5 ms), yt = wheel trim gain against yaw rate (2 = design review rule)
    m.s1_ua, m.s1_rl, m.s1_yt = f("ua"), f("rl"), f("yt")
    assert 0.0 <= m.s1_ua <= 0.5 and 0.0 <= m.s1_rl <= 0.6 and 0.0 <= m.s1_yt <= 10.0
    # kf = deeper knee fold in swing (rad), rq = rear knee target shift before touchdown (rad; thigh compensated)
    # kff / kfr = the fold for the front / rear legs only (default: kf on all four)
    kff, kfr = float(kv.get("kff", f("kf"))), float(kv.get("kfr", f("kf")))
    assert 0.0 <= kff <= 0.25 and 0.0 <= kfr <= 0.25
    m.s1_kf4 = torch.tensor([[kff, kff, kfr, kfr]])
    m.s1_kf, m.s1_rq = max(kff, kfr), f("rq")
    assert 0.0 <= m.s1_rq <= 0.1
    if "cq" in kv:                       # cq=L:C (30 Nov): shake Q >= L rad/s pulls the seen forward command down to C
        ql, qc = (float(v) for v in kv["cq"].split(":"))
        assert 1.0 <= ql <= 20.0 and 0.0 <= qc <= 6.0
        m.cq_l, m.cq_c = ql, qc
        m.cq_roll = float(kv.get("cqr", 1.0))        # cqr = weight of the roll rate in the shake measure (0 = pitch only)
        assert 0.0 <= m.cq_roll <= 1.0
        m.cq_c0 = float(kv.get("cqc", 0.0))          # cqc = the shake rule acts only above this forward command
        assert 0.0 <= m.cq_c0 <= 6.0
        m.cq_ll = float(kv.get("cql", 0.0))          # cql = shake threshold while the wheels are slow (0 = same as L)
        assert 0.0 <= m.cq_ll <= m.cq_l
    if "ga" in kv:                       # ga=D:W0:W1[:C0] (30 Nov): gentle whenever slow, see forward()
        gp = [float(v) for v in kv["ga"].split(":")]
        assert len(gp) in (3, 4) and 0.2 <= gp[0] <= 3.0 and 5.0 <= gp[1] < gp[2] <= 40.0
        m.ga_d, m.ga_w0, m.ga_w1 = gp[0], gp[1], gp[2]
        m.ga_c0 = gp[3] if len(gp) == 4 else 4.0
        assert 1.0 <= m.ga_c0 <= 6.0
    if "yc" in kv:                       # yc=Y[:C0] yaw command clip (rad/s) above forward command C0, see forward()
        yp = [float(v) for v in kv["yc"].split(":")]
        assert len(yp) in (1, 2) and 0.05 <= yp[0] <= 1.0
        m.yc_y = yp[0]
        m.yc_c0 = yp[1] if len(yp) == 2 else 5.5
        assert 3.0 <= m.yc_c0 <= 6.5
    if "cm" in kv:                       # cm=Q0:Q1:C moderate shake -> hand-over command C, see forward()
        mp = [float(v) for v in kv["cm"].split(":")]
        assert len(mp) == 3 and 1.0 <= mp[0] < mp[1] <= 15.0 and 3.0 <= mp[2] <= 6.5
        m.cm_q0, m.cm_q1, m.cm_c = mp[0], mp[1], mp[2]
    if "gl" in kv:                       # gl=B0:B1 leg latch (rad/s), see forward(); needs ga
        lp = [float(v) for v in kv["gl"].split(":")]
        assert len(lp) == 2 and 0.5 <= lp[0] < lp[1] <= 15.0 and "ga" in kv
        m.gl_lo, m.gl_hi = lp[0], lp[1]
    if "gq" in kv:                       # gq=QLO:QHI:CF:DD, see forward(); needs ga
        qp = [float(v) for v in kv["gq"].split(":")]
        assert len(qp) == 4 and 0.3 <= qp[0] < qp[1] <= 10.0 and 1.0 <= qp[2] <= 4.5 and 0.0 <= qp[3] <= 1.5 and "ga" in kv
        m.gq_lo, m.gq_hi, m.gq_cf, m.gq_dd = qp[0], qp[1], qp[2], qp[3]
    m.qg = f("qg")                     # qg = shake gate threshold (rad/s, |roll rate| + |pitch rate|; 0 = off)
    assert 0.0 <= m.qg <= 20.0
    m.s1_x2 = f("x2")                    # x2 = rear thigh / knee power shift in forward swing (1 = design review rule)
    assert 0.0 <= m.s1_x2 <= 4.0
    # ld = phase lead fraction (see forward); ldm = which outputs: rt rear thighs, rk rear knees, rtk both,
    # ft / fk / ftk the same for the front legs, all = all thighs and knees
    m.ld = f("ld")
    assert -0.6 <= m.ld <= 1.0
    lm = torch.zeros(1, 16)
    for name, cols in (("rt", (9, 13)), ("rk", (10, 14)), ("ft", (1, 5)), ("fk", (2, 6))):
        sel = kv.get("ldm", "rtk")
        on = (sel == "all") or (sel == name) or (sel == "rtk" and name in ("rt", "rk")) or (sel == "ftk" and name in ("ft", "fk"))
        if on:
            for j in cols:
                lm[0, j] = 1.0
    m.ld_mask = lm
    m.ld_k = 2 if f("ldk") == 2.0 else 1
    m.ag_back = f("agb") == 1.0
    m.ag_k = f("agk")
    assert -1.5 <= m.ag_k <= 2.0
    km2 = torch.zeros(1, 16)
    for j in (2, 6, 10, 14):
        km2[0, j] = 1.0
    m.ag_kmask = km2
    if "vg" in kv:
        v0, v1 = [float(v) for v in kv["vg"].split(":")]
        assert 2.0 <= v0 < v1 <= 7.0
        m.vg0, m.vg1 = v0, v1
    # ev=V0:V1 = estimator veto on the sprint mask (see forward); evo=1 = the veto also gates the constant offsets
    m.ev_on = "ev" in kv
    m.ev_o = f("evo") == 1.0
    assert m.ev_on or not m.ev_o, "evo needs ev"
    if m.ev_on:
        e0, e1 = [float(v) for v in kv["ev"].split(":")]
        assert 2.0 <= e0 < e1 <= 7.0
        m.ev0, m.ev1 = e0, e1
        eb = m.base if hasattr(m.base, "estimator") else m.base.base      # a wrapped base keeps the policy one level down
        m.est = eb.estimator
        m.ev_slice = torch.cat([torch.arange(int(i), int(j)) for i, j in eb.slices])
        m.ev_midx = eb.mirror_obs_idx.clone().to(torch.long)
        m.ev_msgn = eb.mirror_obs_sgn.clone().to(torch.float32)
    if "smw" in kv:
        w0, w1 = [float(v) for v in kv["smw"].split(":")]
        assert 0.05 <= w0 < w1 <= 1.2
        m.smw0, m.smw1 = w0, w1
    m.le = f("le")                     # le / lem = a second lead channel (same names as ldm; negative = lag)
    assert -0.6 <= m.le <= 1.0
    em = torch.zeros(1, 16)
    for name, cols in (("rt", (9, 13)), ("rk", (10, 14)), ("ft", (1, 5)), ("fk", (2, 6))):
        sel = kv.get("lem", "ft")
        on = (sel == "all") or (sel == name) or (sel == "rtk" and name in ("rt", "rk")) or (sel == "ftk" and name in ("ft", "fk"))
        if on:
            for j in cols:
                em[0, j] = 1.0
    m.le_mask = em
    # agrt / agft / agrk / agfk = stride gain on the rear thigh / front thigh / rear knee / front knee outputs
    # (fraction, -0.5 .. 1.0); centres agc_rt / agc_ft / agc_rk / agc_fk in action units (defaults from m3's dash)
    gg, gc = torch.zeros(1, 16), torch.zeros(1, 16)
    for key, cols, cdef0 in (("agrt", (9, 13), 1.0), ("agft", (1, 5), 0.92), ("agrk", (10, 14), 0.0), ("agfk", (2, 6), -0.24)):
        g0 = f(key)
        assert -0.5 <= g0 <= 1.0
        if g0 != 0.0:
            for j in cols:
                gg[0, j] = g0
                gc[0, j] = float(kv.get("agc_" + key[2:], cdef0))
            m.ag_on = True
    m.ag_gain, m.ag_cen = gg, gc
    m.s1_on = ((m.s1_ua > 0.0) or (m.s1_rl > 0.0) or (m.s1_yt > 0.0) or (m.s1_kf > 0.0) or (m.s1_rq > 0.0)
               or (m.s1_x2 > 0.0) or (m.ld != 0.0) or (m.le != 0.0) or m.ag_on)
    # fkc / rkc = cap (rad) on how far the calf target may lead the observed knee angle, front / rear (0 = off)
    if f("fkc") > 0.0 or f("rkc") > 0.0:
        kc, km = torch.zeros(1, 16), torch.zeros(1, 16)
        for j, key in ((2, "fkc"), (6, "fkc"), (10, "rkc"), (14, "rkc")):
            if f(key) > 0.0:
                assert 0.2 <= f(key) <= 1.5
                kc[0, j], km[0, j] = f(key), 1.0
        m.kcap, m.kcmask, m.kc_on = kc, km, True
    # predictive same-side wheel guard: pgf / pgr = calf target lead cap (rad) while the guard is on, front / rear
    # (0 = that axle untouched); pgd = predicted axle distance (m) where it starts, pgw = ramp width (m),
    # pgt = look-ahead (s), pgv = closing speed (m/s) for full strength
    # pgtf / pgtr (30 Nov) = THIGH shift of the same guard, rad at full strength: front thigh forward, rear thigh back
    if f("pgf") > 0.0 or f("pgr") > 0.0 or f("pgtf") > 0.0 or f("pgtr") > 0.0:
        assert 0.0 <= f("pgtf") <= 0.8 and 0.0 <= f("pgtr") <= 0.8
        m.pg_tf, m.pg_tr = f("pgtf"), f("pgtr")
        m.pg_t4 = torch.tensor([[-f("pgtf"), -f("pgtf"), f("pgtr"), f("pgtr")]])
        pc, pm = torch.zeros(1, 16), torch.zeros(1, 16)
        for j, key in ((2, "pgf"), (6, "pgf"), (10, "pgr"), (14, "pgr")):
            if f(key) > 0.0:
                assert 0.1 <= f(key) <= 1.5
                pc[0, j], pm[0, j] = f(key), 1.0
        m.pg_cap, m.pg_mask, m.pg_on = pc, pm, True
        m.pg_d, m.pg_w = float(kv.get("pgd", 0.50)), float(kv.get("pgw", 0.15))
        m.pg_t, m.pg_v = float(kv.get("pgt", 0.05)), float(kv.get("pgv", 2.0))
        m.pg_k = f("pgk")
        assert 0.0 <= m.pg_k <= 0.2
        assert 0.2 <= m.pg_d <= 0.8 and 0.02 <= m.pg_w <= 0.4 and 0.0 <= m.pg_t <= 0.1 and 0.2 <= m.pg_v <= 10.0
        zq = torch.zeros(1, 16) + m.jdef
        print("default-pose side gap (m):", [round(float(v), 4) for v in _side_gap(zq)[0]])
    xs: List[torch.Tensor] = [torch.zeros(1, 360), torch.randn(3, 360)]
    for xx in xs:                                              # identity check when nothing is switched on
        if not kv:
            assert torch.allclose(m(xx), m.base(xx))
    torch.jit.save(torch.jit.script(m), sys.argv[2])
    print("saved", sys.argv[2], kv)
