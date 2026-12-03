"""Objective 4 evaluator extensions (autopilot 3 Dec), applied to a COPY of eval_scenario_dhav1w.py. All are off unless
their environment variable is set, so default runs stay bit-identical:
  XT_LAT_TAU_MS  correlated actuator-delay jitter: with --latency-ms LO HI the delay is redrawn at each policy tick only
                 with probability 1 - exp(-20 ms / tau), otherwise held (tau 100 / 500 ms in the plan)
  XT_OBS_LAG_FIX k  sensors (gyro, gravity, joint pos / vel) seen by the policy are k policy ticks old (20 ms each)
  XT_OBS_LAG_P   p  per tick, with probability p the sensors are one tick old (jittered 0 / 20 ms observation delay)
Always added: metric wheel_gap_min_mm = smallest same-side front-rear wheel-centre distance over the run (per tick).
Usage: python patch_obj4_eval.py <eval_scenario_dhav1w.py>   (edits in place; keeps a .pre_obj4 backup)"""
import shutil, sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
assert "XT_LAT_TAU_MS" not in s, "already patched"
shutil.copy(p, p + ".pre_obj4")
reps = [
    ("from pathlib import Path\n",
     "from pathlib import Path\n"
     "_XT_LAT_TAU = float(os.environ.get(\"XT_LAT_TAU_MS\", \"0\"))      # obj4: correlated delay jitter\n"
     "_XT_OBS_LAG_FIX = int(os.environ.get(\"XT_OBS_LAG_FIX\", \"0\"))   # obj4: stale sensors, ticks\n"
     "_XT_OBS_LAG_P = float(os.environ.get(\"XT_OBS_LAG_P\", \"0\"))     # obj4: jittered stale sensors\n"),
    ("    last_apply = 0\n",
     "    last_apply = 0\n"
     "    _lat_cur = None\n"
     "    _sens_hist: deque = deque(maxlen=4)\n"
     "    _wid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in (\"FL_wheel\", \"FR_wheel\", \"RL_wheel\", \"RR_wheel\")]\n"
     "    _wgap_min = float(\"inf\")\n"),
    ("            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)\n",
     "            ang_vel = (rot.T @ data.cvel[idx.base_id][:3]).astype(np.float32)\n"
     "            _sens_hist.append((jpos, jvel, proj_grav, ang_vel))\n"
     "            _k = _XT_OBS_LAG_FIX\n"
     "            if _XT_OBS_LAG_P > 0 and rng.uniform() < _XT_OBS_LAG_P:\n"
     "                _k = max(_k, 1)\n"
     "            if _k > 0 and len(_sens_hist) > _k:\n"
     "                jpos_s, jvel_s, proj_grav_s, ang_vel_s = _sens_hist[-1 - _k]\n"
     "            else:\n"
     "                jpos_s, jvel_s, proj_grav_s, ang_vel_s = jpos, jvel, proj_grav, ang_vel\n"
     "            if _wid[0] >= 0:\n"
     "                _xp = data.xpos\n"
     "                _wgap_min = min(_wgap_min, float(np.linalg.norm(_xp[_wid[0]] - _xp[_wid[2]])),\n"
     "                                float(np.linalg.norm(_xp[_wid[1]] - _xp[_wid[3]])))\n"),
    ("            joint_pos_rel = jpos + case.encoder_bias - rt.default_joint_pos\n",
     "            joint_pos_rel = jpos_s + case.encoder_bias - rt.default_joint_pos\n"),
    ("            jvel_for_obs = jvel[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel\n",
     "            jvel_for_obs = jvel_s[rt.legacy_jvel_perm] if rt.legacy_jvel_perm is not None else jvel_s\n"),
    ('                _term("base_ang_vel", ang_vel, rt.ang_vel_scale),\n                _term("projected_gravity", proj_grav),\n',
     '                _term("base_ang_vel", ang_vel_s, rt.ang_vel_scale),\n                _term("projected_gravity", proj_grav_s),\n'),
    ("            lag_ms = float(rng.uniform(*case.latency_ms)) if case.latency_ms[1] > case.latency_ms[0] \\\n"
     "                else float(case.latency_ms[0])\n",
     "            if _XT_LAT_TAU > 0 and case.latency_ms[1] > case.latency_ms[0]:\n"
     "                if _lat_cur is None or rng.uniform() < 1.0 - math.exp(-rt.policy_dt * 1e3 / _XT_LAT_TAU):\n"
     "                    _lat_cur = float(rng.uniform(*case.latency_ms))\n"
     "                lag_ms = _lat_cur\n"
     "            else:\n"
     "                lag_ms = float(rng.uniform(*case.latency_ms)) if case.latency_ms[1] > case.latency_ms[0] \\\n"
     "                    else float(case.latency_ms[0])\n"),
    ('        "min_clearance_m": self_probe.min_clearance, "min_clearance_pair": self_probe.min_clearance_pair,\n',
     '        "min_clearance_m": self_probe.min_clearance, "min_clearance_pair": self_probe.min_clearance_pair,\n'
     '        "wheel_gap_min_m": _wgap_min,\n'),
    ('    m["min_clearance_m"] = float(ev["min_clearance_m"]) if np.isfinite(ev["min_clearance_m"]) else nan\n',
     '    m["min_clearance_m"] = float(ev["min_clearance_m"]) if np.isfinite(ev["min_clearance_m"]) else nan\n'
     '    m["wheel_gap_min_mm"] = 1000.0 * float(ev.get("wheel_gap_min_m", nan))\n'),
]
for a, b in reps:
    assert s.count(a) == 1, ("anchor", a[:70], s.count(a))
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
