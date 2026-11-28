"""Mars side (28 Nov evening, speed plan step 1): physics-substep logger for MY copy of the battery evaluator.
With XT_EVAL_SUB=<file.npz> every physics substep is stored, all quantities taken from the SAME forward pass (the
pre-step state that mj_step used): joint position / speed / applied torque / requested torque / torque limits,
trunk velocity, and per wheel: axle velocity, wheel-body and calf-body angular velocity, wheel axis, axle position,
ground contact force (world frame, sign chosen so that the ground pushes up) and force-weighted contact point.
Needs tools/patch_duty.py applied first (uses its init line as anchor). Idempotent.
Usage: patch_sub.py <path to eval_scenario_dhav1w.py>"""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if "XT_EVAL_DUTY" not in s:
    raise SystemExit("patch_duty.py first")
if "XT_EVAL_SUB" in s:
    print("already patched (sub)")
    raise SystemExit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("    _dy95_hist, _dy985_hist = [], []\n",
    "    _dy95_hist, _dy985_hist = [], []\n"
    "    _sb_on, _sb_rows, _sb_wb, _sb_wj = __import__('os').environ.get('XT_EVAL_SUB'), [], None, None\n")
rep("        mujoco.mj_step(model, data)\n",
    "        mujoco.mj_step(model, data)\n"
    "        if _sb_on:\n"
    "            if _sb_wb is None:\n"
    "                _sb_d = np.asarray(dof_idx)[wheel_cols]\n"
    "                _sb_wb = [int(model.dof_bodyid[d]) for d in _sb_d]\n"
    "                _sb_wj = [int(model.dof_jntid[d]) for d in _sb_d]\n"
    "            _r6 = np.zeros(6)\n"
    "            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, idx.base_id, _r6, 0)\n"
    "            _row = {'t': float(data.time), 'base_v': _r6[3:].copy(), 'base_w': _r6[:3].copy(),\n"
    "                    'base_p': np.array(data.xpos[idx.base_id]),\n"
    "                    'q': np.array(q_step, dtype=float), 'dq': np.array(dq_step, dtype=float),\n"
    "                    'tau': np.array(tau_step, dtype=float), 'tau_des': np.array(tau_des, dtype=float),\n"
    "                    'tau_lo': np.broadcast_to(np.asarray(tau_lo, dtype=float), (NUM_JOINTS,)).copy(),\n"
    "                    'tau_hi': np.broadcast_to(np.asarray(tau_hi, dtype=float), (NUM_JOINTS,)).copy()}\n"
    "            _F, _cp, _nc, _M = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros(4), np.zeros((4, 3))\n"
    "            _f6 = np.zeros(6)\n"
    "            _scn, _scp = 0, (-1, -1)\n"
    "            for _ci in range(data.ncon):\n"
    "                _c = data.contact[_ci]\n"
    "                _b1, _b2 = int(model.geom_bodyid[_c.geom1]), int(model.geom_bodyid[_c.geom2])\n"
    "                if _b1 != 0 and _b2 != 0 and _b1 != _b2 and _c.dist < 0:\n"
    "                    _scn += 1\n"
    "                    if _scp[0] < 0:\n"
    "                        _scp = (_b1, _b2)\n"
    "                for _wi, _wb in enumerate(_sb_wb):\n"
    "                    if (_b1 == _wb and _b2 == 0) or (_b2 == _wb and _b1 == 0):\n"
    "                        mujoco.mj_contactForce(model, data, _ci, _f6)\n"
    "                        _fw = np.asarray(_c.frame, dtype=float).reshape(3, 3).T @ _f6[:3]\n"
    "                        _sg = -1.0 if _fw[2] < 0 else 1.0\n"
    "                        _fw = _sg * _fw\n"
    "                        _M[_wi] += _sg * (np.asarray(_c.frame, dtype=float).reshape(3, 3).T @ _f6[3:])\n"
    "                        _F[_wi] += _fw\n"
    "                        _cp[_wi] += _fw[2] * (np.asarray(_c.pos, dtype=float) - data.xpos[_wb])\n"
    "                        _nc[_wi] += 1\n"
    "            _av, _ww, _cw = np.zeros((4, 3)), np.zeros((4, 3)), np.zeros((4, 3))\n"
    "            _ax, _ap = np.zeros((4, 3)), np.zeros((4, 3))\n"
    "            for _wi, _wb in enumerate(_sb_wb):\n"
    "                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, _wb, _r6, 0)\n"
    "                _ww[_wi], _av[_wi] = _r6[:3], _r6[3:]\n"
    "                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, int(model.body_parentid[_wb]), _r6, 0)\n"
    "                _cw[_wi] = _r6[:3]\n"
    "                _ax[_wi], _ap[_wi] = data.xaxis[_sb_wj[_wi]], data.xpos[_wb]\n"
    "            _row.update(sc=np.asarray(_scn), sp=np.asarray(_scp), F=_F, M=_M, cpw=_cp, nc=_nc, axle_v=_av, wheel_w=_ww, calf_w=_cw, axis=_ax, axle_p=_ap)\n"
    "            _sb_rows.append(_row)\n")
rep("    data.xfrc_applied[idx.base_id, :] = 0.0\n    n = len(log[\"t\"])\n",
    "    data.xfrc_applied[idx.base_id, :] = 0.0\n    n = len(log[\"t\"])\n"
    "    if _sb_on and _sb_rows:\n"
    "        np.savez_compressed(_sb_on, wheel_cols=np.asarray(wheel_cols), leg_cols=np.asarray(leg_cols),\n"
    "                            pos_mask=np.asarray(pos_mask), sim_dt=np.asarray(sim_dt),\n"
    "                            bnames=np.asarray([model.body(_i).name for _i in range(model.nbody)]),\n"
    "                            **{k: np.asarray([r[k] for r in _sb_rows]) for k in _sb_rows[0]})\n")
open(p, "w", encoding="utf-8", newline="").write(s)
print("patched (sub)")
