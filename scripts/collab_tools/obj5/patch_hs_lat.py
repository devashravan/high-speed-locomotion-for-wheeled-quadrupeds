"""Copy of the team lead's eval_policy_dhav1w.py (Mars evalhs) with (5 Dec):
  - actuator latency that keeps varying inside a run: env XT_LAT_MS="lo,hi" (e.g. "0,20"), XT_LAT_TAU_MS = mean hold
    time (default 100): at every policy tick the delay is redrawn uniform in [lo, hi] with probability
    1 - exp(-20 ms / tau), else held; new targets reach the PD law `delay` later (FIFO, monotone apply times).
    XT_LAT_SEED seeds it. Unset = no delay (original behaviour).
  - wheel actual-max speed W: env XT_WHEEL_W -> wheel joint damping (14 (1 - W / 45) - 0.2) / W (organiser rule, as
    eval_obj4.py). Unset = MJCF value.
Usage: python patch_hs_lat.py <scripts dir of the copy>"""
import os, sys
p = os.path.join(sys.argv[1], "eval_policy_dhav1w.py")
s = open(p, encoding="utf-8").read()
assert "XT_LAT_MS" not in s
# 1) latency state after the initial ctrl_targets
a1 = "    ctrl_targets = noise.pd_target(targets)\n\n    log = {k: [] for k in (\n"
b1 = ("    ctrl_targets = noise.pd_target(targets)\n"
      "    # 5 Dec: varying actuator latency (XT_LAT_MS lo,hi; XT_LAT_TAU_MS hold) -> FIFO of (apply step, targets)\n"
      "    import collections as _co, math as _m, os as _o\n"
      "    _lat = [float(v) for v in _o.environ.get(\"XT_LAT_MS\", \"0,0\").split(\",\")]\n"
      "    _lat_tau = float(_o.environ.get(\"XT_LAT_TAU_MS\", \"100\") or 100)\n"
      "    _lat_rng = np.random.default_rng(int(_o.environ.get(\"XT_LAT_SEED\", \"0\") or 0))\n"
      "    _lat_cur = float(_lat_rng.uniform(_lat[0], _lat[1])) if _lat[1] > _lat[0] else _lat[0]\n"
      "    _pend = _co.deque(); _last_apply = 0\n\n"
      "    log = {k: [] for k in (\n")
# 2) new targets go through the FIFO
a2 = ("                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))\n"
      "            ctrl_targets = noise.pd_target(targets)\n")
b2 = ("                targets[j] = float(np.clip(raw_t, rt.target_lo[j], rt.target_hi[j]))\n"
      "            _new_t = noise.pd_target(targets)\n"
      "            if _lat[1] > 0.0:\n"
      "                if _lat[1] > _lat[0] and _lat_rng.uniform() < 1.0 - _m.exp(-rt.policy_dt * 1e3 / _lat_tau):\n"
      "                    _lat_cur = float(_lat_rng.uniform(_lat[0], _lat[1]))\n"
      "                _last_apply = max(_last_apply, step + int(round(_lat_cur * 1e-3 / sim_dt)))\n"
      "                _pend.append((_last_apply, np.array(_new_t, copy=True)))\n"
      "            else:\n"
      "                ctrl_targets = _new_t\n")
# 3) physics step: apply due targets
a3 = "        q_step = data.qpos[qpos_idx_arr]\n        dq_step = data.qvel[dof_idx_arr]\n        tau_step_des = np.where(\n"
b3 = ("        while _pend and _pend[0][0] <= step:\n"
      "            ctrl_targets = _pend.popleft()[1]\n" + a3)
# 4) wheel W damping after the model is loaded
a4 = "        model = load_model(str(terrain_paths[name]), args.payload_kg, args.payload_com_z)\n"
b4 = (a4 + "        _ww = float(os.environ.get(\"XT_WHEEL_W\", \"\") or 0.0)   # 5 Dec: organiser wheel max -> damping\n"
      "        if _ww > 0:\n"
      "            for _n in (\"FL_wheel_joint\", \"FR_wheel_joint\", \"RL_wheel_joint\", \"RR_wheel_joint\"):\n"
      "                model.dof_damping[model.joint(_n).dofadr[0]] = (14.0 * (1.0 - _ww / 45.0) - 0.2) / _ww\n")
for a, b in ((a1, b1), (a2, b2), (a3, b3), (a4, b4)):
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)
if "\nimport os" not in s and "import os\n" not in s:
    s = "import os\n" + s
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
