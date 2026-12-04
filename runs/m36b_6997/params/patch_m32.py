"""m32 (4 Dec night, objective 5; Codex 251). Make the HELD straight rows carry the same motor-rule / gap corrections as
the teacher rows. Applied on top of patch_m29.py's joint_bc output (after the final m29 patch). One switch, off by default:

XT_M32_HOLDFIX="walpha,wthr,trimA,thigh_off,ramp,cmin[,frontA]"   (frontA: kfront.py front-knee trim, default 0)
    Why: the teacher (rt03 = X6 k3 + wheel cap + rear-knee earlier-return trim + rear thighs +0.03) labels only the straight
    flat unloaded / climbing rows; the other rows are held to the parent (m26), whose wheel use and rear-leg posture lack
    those corrections. The actor does not observe "flat, unloaded" (joint_bc s3c comment, 29 Nov), so it blends: m31 @6100
    wheel duty 31-37 % (teacher 24-27 %), median dash gap 286.5 vs rt03 295.9 mm.
    Rows (Codex 251): STRAIGHT (|cy| < 0.05, |cw| < XT_D2_P_CW), FORWARD (cx > cmin: stand / reverse untouched), inside the
    teacher's command band, NOT teacher rows, NOT launch-override rows. Turns / lateral commands keep their labels.
    Corrections on those rows' parent hold targets, from the newest observation frame as the wrappers read it:
      wheel:  target <= (w + walpha 14 clip(1 - w/45, 0, 2) / 0.5) / 5 while w > wthr, then clamped to +-9 action units
              (the wrappers' +-45 rad/s clamp)                                       (kcap.py / wcap.py law)
      knee:   rear knees += trimA clip((-q - 1.45)/0.20, 0, 1) clip((-dq - 8)/2, 0, 1) / 0.25   (kret.py; q = obs + default)
      thigh:  rear thighs += thigh_off / 0.25                                         (joff.py)
    ramped in over `ramp` actor updates. Logged through the sets mechanism (d2_frac_* / d2_rmse_*): m32_hold (rows corrected),
    m32_cap (rows where the wheel cap lowered a target), m32_trim (rows where the knee trim is active).
Usage: python patch_m32.py <bc_src (m29 output)> <bc_dst>"""
import sys

bc_src, bc_dst = sys.argv[1:3]
s = open(bc_src, encoding="utf-8").read()
OLD = '''        bcw = float(os.environ.get("XT_D2_SLOPE_BCW", "1.0"))
'''
NEW = '''        hf32 = os.environ.get("XT_M32_HOLDFIX", "")
        if hf32 and "pteach" in sets:              # m32: straight held rows get the teacher's motor-rule / gap corrections
            v32 = [float(v) for v in hf32.split(",")]
            wa32, wt32, ta32, to32, rp32, cm32 = v32[:6]
            fa32 = v32[6] if len(v32) > 6 else 0.0     # m34: front-knee early-flexion trim amplitude (kfront.py, Codex 253)
            s32 = min(max((self._updates_done - self._actor_freeze + 1) / max(rp32, 1.0), 0.0), 1.0)
            h32 = a.shape[-1] // ONE_STEP_WIDTH
            c032 = 3 * (h32 - 1)
            cx32, cy32, cw32 = a[:, c032], a[:, c032 + 1], a[:, c032 + 2]
            band32 = sets.get("pband", torch.ones_like(w, dtype=torch.bool))
            launch32 = sets.get("plaunch", torch.zeros_like(w, dtype=torch.bool))
            hold32 = (band32 & ~sets["pteach"] & ~launch32 & (cy32.abs() < 0.05) & (cw32.abs() < self._p_cw)
                      & (cx32 > cm32))
            jp32 = h32 * 9 + 16 * (h32 - 1)
            jv32 = h32 * 25 + 16 * (h32 - 1)
            g32 = hold32.to(tgt.dtype) * s32
            wn32 = a[:, jv32:jv32 + 16][:, list(WHEELS)] / 0.05
            hi32 = (wn32 + wa32 * 14.0 * (1.0 - wn32 / 45.0).clamp(0.0, 2.0) / 0.5) / 5.0
            tw32 = tgt[:, list(WHEELS)]
            capd32 = torch.where(wn32 > wt32, torch.minimum(tw32, hi32), tw32).clamp(-9.0, 9.0)
            tgt[:, list(WHEELS)] = tw32 + g32.unsqueeze(1) * (capd32 - tw32)
            trim_any = torch.zeros_like(hold32)
            for col in (10, 14):
                q32 = a[:, jp32 + col] - 1.37528
                dq32 = a[:, jv32 + col] / 0.05
                tr32 = ((-q32 - 1.45) / 0.20).clamp(0.0, 1.0) * ((-dq32 - 8.0) / 2.0).clamp(0.0, 1.0)
                tgt[:, col] = tgt[:, col] + g32 * ta32 * tr32 / 0.25
                trim_any = trim_any | (tr32 > 0.0)
            for col in (9, 13):
                tgt[:, col] = tgt[:, col] + g32 * to32 / 0.25
            if fa32 > 0.0:                         # front calves 2 / 6: delta_q = -A C((v-8)/2) C((q+0.08v+1.10)/0.24)
                for col in (2, 6):
                    qf32 = a[:, jp32 + col] - 1.44
                    vf32 = a[:, jv32 + col] / 0.05
                    gf32 = ((vf32 - 8.0) / 2.0).clamp(0.0, 1.0) * ((qf32 + 0.08 * vf32 + 1.10) / 0.24).clamp(0.0, 1.0)
                    tgt[:, col] = tgt[:, col] - g32 * fa32 * gf32 / 0.25
            sets = dict(sets)
            sets["m32_hold"] = hold32
            sets["m32_cap"] = hold32 & ((capd32 - tw32).abs() > 1e-6).any(dim=1)
            sets["m32_trim"] = hold32 & trim_any
        bcw = float(os.environ.get("XT_D2_SLOPE_BCW", "1.0"))
'''
assert s.count(OLD) == 1, ("bc anchor", s.count(OLD))
s = s.replace(OLD, NEW)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", bc_dst)
