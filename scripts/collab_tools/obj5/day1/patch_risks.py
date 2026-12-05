"""Risk checks (5 Dec, sim2real gap list): two default-off switches for eval_obj4.py (evaluator copy).
XT_JOINT="fric,arm,damp"   extra Coulomb friction (N m, MuJoCo frictionloss), armature (kg m^2) and viscous damping
                           (N m s / rad) on the 12 leg joints (wheels untouched). Spot / PACE fitted these on hardware.
XT_IMU_ACC="k,tau_s"       attitude-filter error under linear acceleration: the gravity direction the policy reads is
                           rotated about the body y axis by k x atan(a_fwd / g), a_fwd = low-passed (time constant tau_s)
                           forward body acceleration. k > 0 / k < 0 bracket the unknown sign of the real filter's error.
Usage: python patch_risks.py <scripts dir>"""
import os
import sys

p = os.path.join(sys.argv[1], "eval_obj4.py")
s = open(p, encoding="utf-8").read()
assert "XT_JOINT" not in s and "XT_IMU_ACC" not in s, "already patched"
a1 = "    sim_dt = model.opt.timestep\n    decimation = max(1, int(round(rt.policy_dt / sim_dt)))\n"
b1 = ("    _xj = [float(v) for v in os.environ.get(\"XT_JOINT\", \"\").split(\",\") if v]   # 5 Dec: leg friction / armature / damping\n"
      "    if _xj:\n"
      "        _legd = np.asarray(idx.dof_idx, dtype=int)[[c for c in range(16) if c not in WHEEL_COLS]]\n"
      "        model.dof_frictionloss[_legd] += _xj[0]\n"
      "        if len(_xj) > 1:\n"
      "            model.dof_armature[_legd] += _xj[1]\n"
      "        if len(_xj) > 2:\n"
      "            model.dof_damping[_legd] += _xj[2]\n"
      + a1 +
      "    _ia = [float(v) for v in os.environ.get(\"XT_IMU_ACC\", \"\").split(\",\") if v]   # 5 Dec: filter error under accel\n"
      "    _ia_v = None; _ia_a = 0.0\n")
a2 = "            # ---- observation (raw -> noise -> clip -> scale, the training order) ----\n"
b2 = ("            if _ia:\n"
      "                _vx = float(lin_vel[0])\n"
      "                if _ia_v is not None:\n"
      "                    _acc = (_vx - _ia_v) / rt.policy_dt\n"
      "                    _ia_a += (rt.policy_dt / (_ia[1] + rt.policy_dt)) * (_acc - _ia_a)\n"
      "                _ia_v = _vx\n"
      "                _th = _ia[0] * math.atan(_ia_a / 9.81)\n"
      "                _c, _s = math.cos(_th), math.sin(_th)\n"
      "                _g = np.asarray(proj_grav_s, dtype=np.float64)\n"
      "                proj_grav_s = np.array([_c * _g[0] + _s * _g[2], _g[1], -_s * _g[0] + _c * _g[2]], dtype=np.float32)\n"
      + a2)
for a, b in ((a1, b1), (a2, b2)):
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
