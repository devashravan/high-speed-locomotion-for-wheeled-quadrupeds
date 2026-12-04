"""Scripted-trot takeover for the judge-style evaluator (26 Nov, step 3 feasibility, NOT a policy).

The policy (W3B) launches; once the true forward speed reaches XT_TROT_V (default 5.6 m/s) and the run is past
XT_TROT_T0 (default 2 s), the leg / wheel targets come from the held-gait controller of
analysis/speed_limit/hold_gait.py (stored 22-number trot pattern + 15-gain trunk feedback, hold_c_mid by default):
    thigh  = pattern + kp_t pitch + kd_t pitch_rate + left * (k_yt yaw_err + kd_yt yaw_rate)
    knee   = pattern + front * (kp_k pitch + kd_k pitch_rate) + left * (k_rk roll + kd_rk roll_rate)
    wheel  = pattern - left * (k_yw yaw_err + kd_yw yaw_rate), clipped +-45 rad/s
    hip    = k_rh roll + kd_rh roll_rate + k_yh yaw_err + kd_yh yaw_rate
    yaw_err = (yaw - yaw at takeover) + k_lat * sideways position
It uses PRIVILEGED simulator state (heading, sideways position) and its own clock, exactly like hold_gait.py; the
question here is only whether the gait holds in the judge's evaluator (measured motor law, latency, sensor noise in the
policy's observations) after a takeover from a running policy. The clock offset at takeover is the pattern phase whose
thigh / knee targets are closest to the current joint angles (grid of 80 phases).
Env: XT_TROT=1, XT_TROT_JSON (gains + pattern), XT_TROT_V, XT_TROT_T0."""
import json
import math
import os
import sys

import numpy as np

SL = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\analysis\speed_limit"
sys.path.insert(0, SL)
from rig import Rig  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
OFFS = np.array([0.0, 0.5, 0.5, 0.0])
FRONT = np.array([1.0, 1.0, -1.0, -1.0])
LEFT = np.array([1.0, -1.0, 1.0, -1.0])


class TrotTakeover:
    def __init__(self, model, joint_names):
        cfg = json.load(open(os.environ.get("XT_TROT_JSON", os.path.join(SL, "results", "hold_c_mid.json"))))
        self.g = [float(v) for v in cfg["gains"]]
        self.T, self.H, self.th, self.kn, self.wh = Rig.decode(np.asarray(cfg["pattern"], float))
        self.v_on = float(os.environ.get("XT_TROT_V", "5.6"))
        self.t0_min = float(os.environ.get("XT_TROT_T0", "2.0"))
        self.blend = float(os.environ.get("XT_TROT_BLEND", "0"))
        self.idx = {n: i for i, n in enumerate(joint_names)}
        self.qadr = {n: int(model.joint(n).qposadr[0]) for n in joint_names}
        self.active = False
        self.t_start = 0.0
        self.clock0 = 0.0
        self.yaw0 = 0.0
        self.yaw_prev = 0.0
        self.yaw_unw = 0.0

    @staticmethod
    def _rpy(q):
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return roll, pitch, yaw

    def _pat(self, li, ph):
        return Rig.interp(self.th, ph), Rig.interp(self.kn, ph), Rig.interp(self.wh, ph)

    def maybe_start(self, data, t_profile):
        if self.active or t_profile < self.t0_min or data.qvel[0] < self.v_on:
            return False
        q = data.qpos
        best, best_c = 1e9, 0.0
        for c in np.linspace(0.0, self.T, 80, endpoint=False):
            err = 0.0
            for li, leg in enumerate(LEGS):
                ph = (c / self.T + OFFS[li]) % 1.0
                th, kn, _ = self._pat(li, ph)
                err += (q[self.qadr[f"{leg}_thigh_joint"]] - th) ** 2 + (q[self.qadr[f"{leg}_calf_joint"]] - kn) ** 2
            if err < best:
                best, best_c = err, c
        self.active, self.t_start, self.clock0 = True, float(data.time), best_c
        _, _, yaw = self._rpy(q[3:7])
        self.yaw0 = self.yaw_prev = yaw
        self.yaw_unw = 0.0
        print(f"[trot] takeover at t {data.time:.2f} s, vx {data.qvel[0]:.2f}, x {q[0]:.1f} m, phase offset {best_c:.3f} s "
              f"(match err {best:.2f} rad^2)")
        return True

    def targets(self, data, targets):
        (ptp, ptd, pkp, pkd, rkp, rkd, rhp, rhd, yhp, yhd, ywp, ywd, ytp, ytd, kyy) = self.g
        roll, pitch, yaw = self._rpy(data.qpos[3:7])
        dy = yaw - self.yaw_prev
        self.yaw_unw += dy - 2 * math.pi * round(dy / (2 * math.pi))
        self.yaw_prev = yaw
        # body angular rates: free joint qvel[3:6] is in the body frame in MuJoCo
        wx, wy, wz = data.qvel[3:6]
        yaw_err = self.yaw_unw + kyy * data.qpos[1]
        fb_th, fb_kn = ptp * pitch + ptd * wy, pkp * pitch + pkd * wy
        fb_rk = rkp * roll + rkd * wx
        fb_h = rhp * roll + rhd * wx + yhp * yaw_err + yhd * wz
        fb_w, fb_yt = ywp * yaw_err + ywd * wz, ytp * yaw_err + ytd * wz
        t = data.time - self.t_start + self.clock0
        out = targets.copy()
        pol = targets.copy()
        for li, leg in enumerate(LEGS):
            ph = (t / self.T + OFFS[li]) % 1.0
            b_th, b_kn, b_wh = self._pat(li, ph)
            out[self.idx[f"{leg}_thigh_joint"]] = b_th + fb_th + LEFT[li] * fb_yt
            out[self.idx[f"{leg}_calf_joint"]] = b_kn + FRONT[li] * fb_kn + LEFT[li] * fb_rk
            out[self.idx[f"{leg}_wheel_joint"]] = min(max(b_wh - LEFT[li] * fb_w, -45.0), 45.0)
            out[self.idx[f"{leg}_hip_joint"]] = fb_h
        if self.blend > 0:
            w = min(1.0, (data.time - self.t_start) / self.blend)
            out = w * out + (1.0 - w) * pol
        return out
