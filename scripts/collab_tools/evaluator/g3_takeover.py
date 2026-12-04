"""Gear-3 rig inside the judge-style evaluator (4 Dec, gear-3 plan steps 2-4). NOT a policy: a scripted, privileged
pattern controller that takes over from the running policy at sprint speed, so the gait search runs with the evaluator's
own physics (measured leg curve, mirrored braking, W damping, PD, latency queue, contacts) = parity by construction.

Pattern: per leg type (front / rear) a Fourier series of the joint targets (hip outward-positive, thigh, calf, wheel) vs
the leg's own phase, extracted from m36b (collab/obj5/g3_extract.py). Knobs (JSON "knobs", all optional):
  T_scale           stride period x this
  off_FR off_RL off_RR   phase lag behind FL (stride fractions; m36b 0.50 / 0.57 / 0.07)
  th_amp_f th_amp_r      thigh swing amplitude about the pattern mean x this (front / rear)
  th_bias_f th_bias_r    thigh target offset (rad)
  kn_amp_f kn_amp_r      calf amplitude x this
  kn_bias_f kn_bias_r    calf offset (rad)
  wh_add            wheel target offset (rad/s)
  hip_add_f hip_add_r    hip offset (rad, outward +)
Feedback (JSON "fb", 15 gains in hold_gait.py order: ptp ptd pkp pkd rkp rkd rhp rhd yhp yhd ywp ywd ytp ytd kyy):
    thigh += ptp pitch + ptd pitch_rate + left (ytp yaw_err + ytd yaw_rate)
    calf  += front (pkp pitch + pkd pitch_rate) + left (rkp roll + rkd roll_rate)
    hip   += rhp roll + rhd roll_rate + yhp yaw_err + yhd yaw_rate        (raw hip joint sign, as hold_gait)
    wheel -= left (ywp yaw_err + ywd yaw_rate)
    yaw_err = unwrapped yaw since takeover + kyy y
Takeover: once the profile time >= t0 and forward speed >= v_on; the clock offset is the phase (grid of 120) whose thigh
and calf targets are closest to the current joint angles. "morph_s" > 0 blends from the policy's targets over that long.
Env: XT_G3=<json path>. Prints one line at takeover. Writes nothing else; the evaluator's logs are unchanged."""
import json
import math
import os

import numpy as np

LEGS = ("FL", "FR", "RL", "RR")
FRONT = np.array([1.0, 1.0, -1.0, -1.0])
LEFT = np.array([1.0, -1.0, 1.0, -1.0])


class G3Takeover:
    def __init__(self, model, joint_names):
        cfg = json.load(open(os.environ["XT_G3"]))
        pat = cfg["pattern"] if "pattern" in cfg else cfg
        if isinstance(pat, str):
            pat = json.load(open(pat))
        kn = cfg.get("knobs", {})
        self.K = int(pat["K"])
        self.T = float(pat["T"]) * float(kn.get("T_scale", 1.0))
        self.off0 = np.array([0.0, pat["off_FR"], pat["off_RL"], pat["off_RR"]], float)
        self.off1 = np.array([0.0, kn.get("off_FR", pat["off_FR"]), kn.get("off_RL", pat["off_RL"]),
                              kn.get("off_RR", pat["off_RR"])], float)
        # shortest cyclic path from the pattern's offsets to the target offsets, morphed over cfg["off_morph_s"]
        self.doff = (self.off1 - self.off0 + 0.5) % 1.0 - 0.5
        self.off_morph = float(cfg.get("off_morph_s", 0.0))
        self.off = self.off0 + self.doff if self.off_morph <= 0 else self.off0.copy()
        self.C = {"front": np.asarray(pat["front"]["coef"], float), "rear": np.asarray(pat["rear"]["coef"], float)}
        g = lambda k, d: float(kn.get(k, d))
        self.amp = {"front": (g("th_amp_f", 1), g("kn_amp_f", 1)), "rear": (g("th_amp_r", 1), g("kn_amp_r", 1))}
        self.bias = {"front": (g("hip_add_f", 0), g("th_bias_f", 0), g("kn_bias_f", 0)),
                     "rear": (g("hip_add_r", 0), g("th_bias_r", 0), g("kn_bias_r", 0))}
        self.wh_add = g("wh_add", 0.0)
        self.fb = [float(v) for v in cfg.get("fb", [0.0] * 15)]
        self.v_on = float(cfg.get("v_on", 5.8))
        self.t0_min = float(cfg.get("t0", 2.5))
        self.morph = float(cfg.get("morph_s", 0.0))
        self.idx = {n: i for i, n in enumerate(joint_names)}
        self.qadr = {n: int(model.joint(n).qposadr[0]) for n in joint_names}
        self.active = False
        self.t_start = self.clock0 = 0.0
        self.yaw_prev = self.yaw_unw = 0.0

    def _basis(self, ph):
        c = [1.0]
        for k in range(1, self.K + 1):
            c += [math.cos(2 * math.pi * k * ph), math.sin(2 * math.pi * k * ph)]
        return np.asarray(c)

    def _pat(self, li, ph):
        typ = "front" if li < 2 else "rear"
        C = self.C[typ]
        b = self._basis(ph)
        hip, th, kn, wh = (C @ b)
        th = C[1, 0] + self.amp[typ][0] * (th - C[1, 0]) + self.bias[typ][1]
        kn = C[2, 0] + self.amp[typ][1] * (kn - C[2, 0]) + self.bias[typ][2]
        hip = (hip + self.bias[typ][0]) * LEFT[li]          # back to the raw joint sign
        return hip, th, kn, wh + self.wh_add

    @staticmethod
    def _rpy(q):
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return roll, pitch, yaw

    def maybe_start(self, data, t_profile):
        if self.active or t_profile < self.t0_min or data.qvel[0] < self.v_on:
            return False
        # the phase is matched in the first targets() call against the POLICY's own targets (the pattern was fitted
        # to them; joint angles lag the targets by up to ~1 rad at sprint speed, so matching angles is wrong)
        self.active, self.t_start, self.clock0, self.matched = True, float(data.time), 0.0, False
        _, _, yaw = self._rpy(data.qpos[3:7])
        self.yaw_prev, self.yaw_unw = yaw, 0.0
        return True

    def _match(self, data, pol):
        best, best_c = 1e9, 0.0
        for c in np.linspace(0.0, 1.0, 200, endpoint=False):
            err = 0.0
            for li, leg in enumerate(LEGS):
                _, th, kn, _ = self._pat(li, (c - self.off[li]) % 1.0)
                err += (pol[self.idx[f"{leg}_thigh_joint"]] - th) ** 2 + (pol[self.idx[f"{leg}_calf_joint"]] - kn) ** 2
            if err < best:
                best, best_c = err, c
        self.clock0, self.matched = best_c, True
        print(f"[g3] takeover at t {data.time:.2f} s, vx {data.qvel[0]:.2f}, x {data.qpos[0]:.1f} m, phase {best_c:.3f} "
              f"(match err vs policy targets {best:.3f} rad^2)", flush=True)

    def targets(self, data, targets):
        if not self.matched:
            self._match(data, targets)
        if self.off_morph > 0:
            # leg offsets move gradually; the clock is re-based so each leg's phase stays continuous
            w = min(1.0, (data.time - self.t_start) / self.off_morph)
            self.off = self.off0 + w * self.doff
        (ptp, ptd, pkp, pkd, rkp, rkd, rhp, rhd, yhp, yhd, ywp, ywd, ytp, ytd, kyy) = self.fb
        roll, pitch, yaw = self._rpy(data.qpos[3:7])
        dy = yaw - self.yaw_prev
        self.yaw_unw += dy - 2 * math.pi * round(dy / (2 * math.pi))
        self.yaw_prev = yaw
        wx, wy, wz = data.qvel[3:6]
        yaw_err = self.yaw_unw + kyy * data.qpos[1]
        fb_th, fb_kn = ptp * pitch + ptd * wy, pkp * pitch + pkd * wy
        fb_rk = rkp * roll + rkd * wx
        fb_h = rhp * roll + rhd * wx + yhp * yaw_err + yhd * wz
        fb_w, fb_yt = ywp * yaw_err + ywd * wz, ytp * yaw_err + ytd * wz
        ph0 = (data.time - self.t_start) / self.T + self.clock0
        out = targets.copy()
        for li, leg in enumerate(LEGS):
            hip, th, kn, wh = self._pat(li, (ph0 - self.off[li]) % 1.0)
            out[self.idx[f"{leg}_thigh_joint"]] = th + fb_th + LEFT[li] * fb_yt
            out[self.idx[f"{leg}_calf_joint"]] = kn + FRONT[li] * fb_kn + LEFT[li] * fb_rk
            out[self.idx[f"{leg}_wheel_joint"]] = min(max(wh - LEFT[li] * fb_w, -45.0), 45.0)
            out[self.idx[f"{leg}_hip_joint"]] = hip + fb_h
        if self.morph > 0:
            w = min(1.0, (data.time - self.t_start) / self.morph)
            out = w * out + (1.0 - w) * targets
        return out
