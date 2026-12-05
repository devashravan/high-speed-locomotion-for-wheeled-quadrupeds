"""Phase 1 (5 Dec, sim2real plan): IMU realism in eval_obj4.py (evaluator copy). Default off.
XT_IMU="roll_deg,pitch_deg,tau_ms": the IMU frame is rotated by a fixed mounting error (roll, pitch, applied to both the
gyro and the gravity direction the policy reads), and both signals pass a first-order low-pass with time constant tau
(the attitude filter's lag; alpha = dt / (tau + dt) at the 50 Hz policy rate; tau 0 = no lag). The true state (falls,
logs) is unchanged; only the policy's inputs see the error.
Usage: python patch_imu.py <scripts dir>"""
import os
import sys

p = os.path.join(sys.argv[1], "eval_obj4.py")
s = open(p, encoding="utf-8").read()
assert "XT_IMU" not in s, "already patched"
a1 = "    _tm_n = 0\n"
b1 = ("    _tm_n = 0\n"
      "    _imu = [float(v) for v in os.environ.get(\"XT_IMU\", \"\").split(\",\") if v]   # 5 Dec: IMU mount + lag\n"
      "    if _imu:\n"
      "        _cr, _sr = math.cos(math.radians(_imu[0])), math.sin(math.radians(_imu[0]))\n"
      "        _cp, _sp = math.cos(math.radians(_imu[1])), math.sin(math.radians(_imu[1]))\n"
      "        _imu_R = (np.array([[_cp, 0, _sp], [0, 1, 0], [-_sp, 0, _cp]]) @\n"
      "                  np.array([[1, 0, 0], [0, _cr, -_sr], [0, _sr, _cr]])).T.astype(np.float32)\n"
      "        _imu_a = 1.0 if _imu[2] <= 0 else float(rt.policy_dt / (_imu[2] * 1e-3 + rt.policy_dt))\n"
      "        _imu_g = None; _imu_w = None\n")
a2 = ("            if _k > 0 and len(_sens_hist) > _k:\n"
      "                jpos_s, jvel_s, proj_grav_s, ang_vel_s = _sens_hist[-1 - _k]\n"
      "            else:\n"
      "                jpos_s, jvel_s, proj_grav_s, ang_vel_s = jpos, jvel, proj_grav, ang_vel\n")
b2 = a2 + ("            if _imu:\n"
           "                _g = _imu_R @ proj_grav_s; _w = _imu_R @ ang_vel_s\n"
           "                _imu_g = _g if _imu_g is None else _imu_g + _imu_a * (_g - _imu_g)\n"
           "                _imu_w = _w if _imu_w is None else _imu_w + _imu_a * (_w - _imu_w)\n"
           "                _gn = float(np.linalg.norm(_imu_g)) or 1.0\n"
           "                proj_grav_s = (_imu_g / _gn).astype(np.float32); ang_vel_s = _imu_w.astype(np.float32)\n")
for a, b in ((a1, b1), (a2, b2)):
    assert s.count(a) == 1, (a[:50], s.count(a))
    s = s.replace(a, b)
assert "import math" in s or "\nimport math" in s
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
