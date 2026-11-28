"""One-off (26 Nov, ChatGPT Round 100 corrections to R3D1): substep-peak impact costs (total and per wheel), a
file-controlled flight ceiling (evaluator-gated advancement: XT_FLC_FILE), 20-update critic warm-up. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w"
p = ROOT + r"\phase4_arm21s_env_cfg.py"
s = open(p, encoding="utf-8").read()
if "imp_tot" in s:
    raise SystemExit("already patched")


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("    imp = mf * ((fz - F_REF) / MG).clamp(min=0.0).square().mean(1)\n",
    "    # Round 100: impacts from the physics-substep force history (the policy-step force read ~160 N max): per-wheel\n"
    "    # substep peak above F_REF and the substep peak of the SUMMED normal force above 3.5 mg\n"
    "    fzh = fh[..., 2].abs()                                                    # [n, 4, H]\n"
    "    fpk = fzh.max(dim=-1)[0]                                                  # [n, 4]\n"
    "    ftot = fzh.sum(dim=1).max(dim=-1)[0]                                      # [n]\n"
    "    imp = mf * ((fpk - F_REF) / MG).clamp(min=0.0).square().mean(1)\n"
    "    imp_tot = mf * ((ftot / MG - 3.5) / 0.75).clamp(min=0.0).square()\n"
    "    _stat(env, \"ftot_pk_mg\", m, ftot / MG)\n"
    "    _stat(env, \"ftot_over35\", m, (ftot / MG > 3.5).float())\n"
    "    _stat(env, \"fwheel_pk\", m, fpk.max(1)[0])\n")
rep("stance=stc, duty=dut, hip=hip, air=air_r)\n", "stance=stc, duty=dut, hip=hip, air=air_r, imp_tot=imp_tot)\n")
rep("    if acc is not None and float(acc[0]) >= SX_N:\n        phi, vx = float(acc[1] / acc[0]), float(acc[2] / acc[0])\n",
    "    path = os.environ.get(\"XT_FLC_FILE\")\n"
    "    if path:                                   # Round 100: advancement decided on evaluator checkpoints (file)\n"
    "        k = getattr(env, \"_xt_flc_k\", 0)\n"
    "        env._xt_flc_k = k + 1\n"
    "        if k % 200 == 0:\n"
    "            try:\n"
    "                v = float(open(path).read().split()[0])\n"
    "                if abs(v - env._xt_flth) > 1e-6:\n"
    "                    print(f\"[FL] flight ceiling -> {v:.2f} (file)\", flush=True)\n"
    "                env._xt_flth = v\n"
    "            except (OSError, ValueError, IndexError):\n"
    "                pass\n"
    "    if acc is not None and float(acc[0]) >= SX_N:\n        phi, vx = float(acc[1] / acc[0]), float(acc[2] / acc[0])\n")
rep("        if phi <= env._xt_flth + 0.02 and vx >= FLC_VMIN and env._xt_flth > FLC_FINAL + 1e-6:\n",
    "        if not path and phi <= env._xt_flth + 0.02 and vx >= FLC_VMIN and env._xt_flth > FLC_FINAL + 1e-6:\n")
rep("    cfg.rewards.pop(\"sx_air\", None)\n",
    "    cfg.rewards.pop(\"sx_air\", None)\n"
    "    cfg.rewards[\"s_impact_total\"] = RewardTermCfg(func=_s_term(\"imp_tot\"), weight=-W_IMP)\n")
rep("    cfg = arm21y_runner_cfg(\"arm21r3d1\")\n",
    "    cfg = arm21y_runner_cfg(\"arm21r3d1\")\n    cfg.algorithm.actor_freeze_updates = 20\n")
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
