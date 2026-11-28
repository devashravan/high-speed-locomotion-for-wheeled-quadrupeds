"""Mars side (28 Nov): add physics-rate motor-limit logging to MY copy of the battery evaluator
(~/claude_stab/rith/scripts/eval_scenario_dhav1w.py). Only when XT_EVAL_DUTY=1; nothing else changes (no physics, no
metrics). Per physics substep and joint: u = requested PD torque / the torque-speed limit at the current omega (the
request uses the delayed targets, i.e. what the motor is really asked for); a request against a limit of the wrong
sign counts as u = 10 (same definition as evalhs/patch_req.py). Per run it writes <out>/duty.npz:
  c95, c985  (ticks, 16)  substeps of each policy tick with u >= 0.95 / >= 0.985
  burst985   (16,)        longest run of consecutive substeps with u >= 0.985
  dq_peak    (16,)        |joint speed| max;  names, decimation, sim_dt, pushing, cmd_vx, vx per tick
Idempotent; keeps a backup <file>.pre_duty. Usage: patch_duty.py <path to eval_scenario_dhav1w.py>"""
import shutil
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "XT_EVAL_DUTY" in s:
    print("already patched")
    raise SystemExit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("    jpos_hist, jvel_hist, act_hist, tau_hist = [], [], [], []\n",
    "    jpos_hist, jvel_hist, act_hist, tau_hist = [], [], [], []\n"
    "    _dy = os.environ.get(\"XT_EVAL_DUTY\", \"0\") == \"1\"   # limit logging only, nothing else changes\n"
    "    _dy95, _dy985 = np.zeros(NUM_JOINTS, dtype=np.int64), np.zeros(NUM_JOINTS, dtype=np.int64)\n"
    "    _dy_run, _dy_best = np.zeros(NUM_JOINTS, dtype=np.int64), np.zeros(NUM_JOINTS, dtype=np.int64)\n"
    "    _dy95_hist, _dy985_hist = [], []\n")
rep("        tau_step, tau_lo, tau_hi = rt.actuator.clip(tau_des, dq_step)\n",
    "        tau_step, tau_lo, tau_hi = rt.actuator.clip(tau_des, dq_step)\n"
    "        if _dy:\n"
    "            with np.errstate(divide=\"ignore\", invalid=\"ignore\"):\n"
    "                _up = np.where(tau_hi > 1e-9, tau_des / tau_hi, np.where(tau_des > 1e-9, 10.0, 0.0))\n"
    "                _un = np.where(tau_lo < -1e-9, tau_des / tau_lo, np.where(tau_des < -1e-9, 10.0, 0.0))\n"
    "            _u = np.where(tau_des >= 0.0, _up, _un)\n"
    "            _o985 = _u >= 0.985\n"
    "            _dy95 += _u >= 0.95\n"
    "            _dy985 += _o985\n"
    "            _dy_run = np.where(_o985, _dy_run + 1, 0)\n"
    "            np.maximum(_dy_best, _dy_run, out=_dy_best)\n")
rep("            tau_hist.append(tau_step.copy())\n",
    "            tau_hist.append(tau_step.copy())\n"
    "            if _dy:\n"
    "                _dy95_hist.append(_dy95.copy())\n"
    "                _dy985_hist.append(_dy985.copy())\n"
    "                _dy95[:] = 0\n"
    "                _dy985[:] = 0\n")
rep("    out[\"events\"] = {\n",
    "    _dy_out = None\n"
    "    if _dy:\n"
    "        _dy_out = {\"c95\": np.asarray(_dy95_hist, dtype=np.int16).reshape(-1, NUM_JOINTS),\n"
    "                   \"c985\": np.asarray(_dy985_hist, dtype=np.int16).reshape(-1, NUM_JOINTS),\n"
    "                   \"burst985\": _dy_best.copy(), \"dq_peak\": dq_peak.copy(),\n"
    "                   \"names\": np.asarray(list(drv.POLICY_JOINT_NAMES)),\n"
    "                   \"decimation\": np.asarray(decimation), \"sim_dt\": np.asarray(float(model.opt.timestep)),\n"
    "                   \"pushing\": out[\"pushing\"], \"cmd_vx\": out[\"cmd_vx\"], \"vx\": out[\"vx\"]}\n"
    "    out[\"events\"] = {\n"
    "        \"duty\": _dy_out,\n")
rep("    if not args.no_timeseries:\n",
    "    if ev.get(\"duty\") is not None:\n"
    "        np.savez_compressed(out / \"duty.npz\", **ev[\"duty\"])\n"
    "    if not args.no_timeseries:\n")
shutil.copyfile(p, p + ".pre_duty")
open(p, "w", encoding="utf-8", newline="").write(s)
print("patched")
