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
        self.dead = 0.035
        self.ph = 0.0
        self.pp = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 60
        cx = x[:, 3 * (h - 1)]
        og = torch.ones_like(cx)
        if self.gate_hi > 0.0:
            og = ((cx - self.gate_lo) / (self.gate_hi - self.gate_lo)).clamp(0.0, 1.0)
        if self.go_hi > 0.0:                         # fade OUT with the command (a mid-speed band: gate in, gout out)
            og = og * (1.0 - ((cx - self.go_lo) / (self.go_hi - self.go_lo)).clamp(0.0, 1.0))
        if self.wg_hi > 0.0:
            # second gate on the mean wheel speed (rad/s), so the corrections are off at the very start of a launch
            # from standing even when the command is already at maximum. NOTE (Codex 167): the wheel radius is
            # 0.086 m and in the sprint the wheels spin near their ceiling whatever the body speed, so this is a
            # "wheels have spun up" gate, not a body-speed gate.
            jvw = h * 25 + 16 * (h - 1)
            wm = (x[:, jvw + 3] + x[:, jvw + 7] + x[:, jvw + 11] + x[:, jvw + 15]) / (4.0 * 0.05)
            og = og * ((wm - self.wg_lo) / (self.wg_hi - self.wg_lo)).clamp(0.0, 1.0)
        og = og.unsqueeze(1)
        if self.cmap_on:
            # command calibration (28 Nov evening, tracking; the W2A idea, Codex 170): the base under-tracks mid
            # commands (4 -> 3.32), so it is fed command + bump(command), a piecewise-linear table, in EVERY history
            # frame (each frame's own command is remapped, so the history stays consistent).
            c = x[:, 0:3 * h:3]
            seg = (c.unsqueeze(2) - self.cm_x0).clamp(min=0.0)
            seg = torch.minimum(seg, self.cm_dx)
            bump = (seg * self.cm_sl).sum(dim=2)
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
            res = res + og * self.kpf * (up * self.ext_r + dn * self.ext_f)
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
            # SPEED PLAN STAGE 1 probes (29 Nov, rules from Codex 180). They act only on a straight sprint: newest
            # command cx >= 5.5, |cy| < 0.05, |cw| < 0.1, mean wheel speed >= 34 rad/s; otherwise the base is untouched.
            jv4 = h * 25 + 16 * (h - 1)
            jp4 = h * 9 + 16 * (h - 1)
            cy4 = x[:, 3 * (h - 1) + 1]
            cw4 = x[:, 3 * (h - 1) + 2]
            wm4 = (x[:, jv4 + 3] + x[:, jv4 + 7] + x[:, jv4 + 11] + x[:, jv4 + 15]) / (4.0 * 0.05)
            sm = ((cx >= 5.5) & (cy4.abs() < 0.05) & (cw4.abs() < 0.1) & (wm4 >= 34.0)).to(res.dtype).unsqueeze(1)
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
                # x2 thigh track (29 Nov, Codex 181): in the forward swing of a REAR leg the knee does positive work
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
            # knee target LEAD cap (28 Nov night, flipped braking curve; Claude / Codex 175). With kp 40 a stance knee
            # torque of 35-39 N m means the calf target sits ~0.9 rad beyond the knee; at lift-off the load goes and
            # the motor itself launches the knee. Cap: the calf target never leads the observed knee angle by more
            # than kcap rad in the EXTENDING direction (fkc front, rkc rear). Feed-forward, needs no braking torque.
            jp3 = h * 9 + 16 * (h - 1)
            lead_max = (x[:, jp3:jp3 + 16] + self.kcap) / self.s
            res = torch.where(self.kcmask > 0.5, torch.minimum(res, lead_max), res)
        if self.pg_on:
            # PREDICTIVE same-side wheel guard (28 Nov night, Codex 176). Forensics (tools/s4_p2m.txt): under mirrored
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
        if self.wcap0 > 0.0:
            jv0 = h * 25 + 16 * (h - 1)
            dq = x[:, jv0:jv0 + 16] / 0.05
            hi = torch.clamp(14.0 * (1.0 - dq / 45.0), min=0.0, max=14.0)
            gg = ((self.wcap1 - dq.abs()) / (self.wcap1 - self.wcap0)).clamp(0.0, 1.0)
            whi = (hi * gg / 0.5 + dq) / self.s
            wheel = 1.0 - self.pos
            res = wheel * torch.min(res, whi) + (1.0 - wheel) * res
        if self.qg > 0.0:
            # SHAKE GATE (29 Nov, Codex 183; stage 3 students and teachers lose 10 cm blocks: the front wheel reaches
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
    assert float(off[0, [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]].abs().max()) * 0.25 <= 0.3, "leg offset too large"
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
    # fraction (0.2 ~ 5 ms), yt = wheel trim gain against yaw rate (2 = Codex's rule)
    m.s1_ua, m.s1_rl, m.s1_yt = f("ua"), f("rl"), f("yt")
    assert 0.0 <= m.s1_ua <= 0.5 and 0.0 <= m.s1_rl <= 0.6 and 0.0 <= m.s1_yt <= 10.0
    # kf = deeper knee fold in swing (rad), rq = rear knee target shift before touchdown (rad; thigh compensated)
    # kff / kfr = the fold for the front / rear legs only (default: kf on all four)
    kff, kfr = float(kv.get("kff", f("kf"))), float(kv.get("kfr", f("kf")))
    assert 0.0 <= kff <= 0.25 and 0.0 <= kfr <= 0.25
    m.s1_kf4 = torch.tensor([[kff, kff, kfr, kfr]])
    m.s1_kf, m.s1_rq = max(kff, kfr), f("rq")
    assert 0.0 <= m.s1_rq <= 0.1
    m.qg = f("qg")                       # qg = shake gate threshold (rad/s, |roll rate| + |pitch rate|; 0 = off)
    assert 0.0 <= m.qg <= 20.0
    m.s1_x2 = f("x2")                    # x2 = rear thigh / knee power shift in forward swing (1 = Codex's rule)
    assert 0.0 <= m.s1_x2 <= 4.0
    m.s1_on = ((m.s1_ua > 0.0) or (m.s1_rl > 0.0) or (m.s1_yt > 0.0) or (m.s1_kf > 0.0) or (m.s1_rq > 0.0)
               or (m.s1_x2 > 0.0))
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
    if f("pgf") > 0.0 or f("pgr") > 0.0:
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
