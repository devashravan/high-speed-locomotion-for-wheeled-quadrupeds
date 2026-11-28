"""One-off (26 Nov, ChatGPT Round 99 R3D1): constrained PPO on the R3D0 clone to lower airtime. Adds to
phase4_arm21s_env_cfg.py: flight weight knob XT_S_WFL, a flight-ceiling curriculum (env._xt_flth, steps down while the
sprint samples hold speed), the steep extra above ceiling + 0.05, arm21r3d1_env_cfg / runner; registers Phase4-Arm21R3D1.
S1 / S2 / SX defaults unchanged. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w"
p = ROOT + r"\phase4_arm21s_env_cfg.py"
s = open(p, encoding="utf-8").read()
if "arm21r3d1_env_cfg" in s:
    raise SystemExit("already patched")


def rep(old, new):
    global s
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new)


rep("W_PROG, W_FLIGHT, W_LONG, W_IMP = 0.5, 1.0, 0.5, 0.5\n",
    "W_PROG, W_FLIGHT, W_LONG, W_IMP = 0.5, float(os.environ.get(\"XT_S_WFL\", 1.0)), 0.5, 0.5\n"
    "# R3D1 flight-ceiling curriculum (training phi = substep-force all-wheel flight, 0.5 s window; the clone reads ~0.47\n"
    "# here vs ~0.53-0.55 in the evaluator): start FLC_START, step FLC_STEP down while the sprint samples sit within 0.02 of\n"
    "# the ceiling and hold vx >= FLC_VMIN, floor FLC_FINAL\n"
    "FLC_START, FLC_STEP = float(os.environ.get(\"XT_FLC_START\", 0.47)), float(os.environ.get(\"XT_FLC_STEP\", 0.03))\n"
    "FLC_FINAL, FLC_VMIN = float(os.environ.get(\"XT_FLC_FINAL\", 0.37)), float(os.environ.get(\"XT_FLC_VMIN\", 6.4))\n")
rep("        sx_curriculum: bool = False\n",
    "        sx_curriculum: bool = False\n        fl_curriculum: bool = False\n")
rep("    fl = mf * ((phi - FL_TH) / 0.15).clamp(min=0.0).square()\n",
    "    flth = float(getattr(env, \"_xt_flth\", FL_TH))\n"
    "    fl = mf * ((phi - flth) / 0.15).clamp(min=0.0).square()\n")
rep("    if getattr(tw.cfg, \"sx_curriculum\", False):\n",
    "    if getattr(tw.cfg, \"fl_curriculum\", False):\n"
    "        fa = env.__dict__.setdefault(\"_xt_fl_acc\", torch.zeros(3, device=env.device))\n"
    "        fa += torch.stack((mf.sum(), (mf * phi).sum(), (mf * vx).sum()))\n"
    "    if getattr(tw.cfg, \"sx_curriculum\", False):\n")
rep("    return _mask(env).float() * 2.0 * ((phi - 0.45) / 0.10).clamp(min=0.0).square()\n",
    "    th = float(getattr(env, \"_xt_flth\", 0.40)) + 0.05\n"
    "    return _mask(env).float() * 2.0 * ((phi - th) / 0.10).clamp(min=0.0).square()\n")

s = s.rstrip("\n") + '''


def _fl_curriculum(env, env_ids):
    """Lower the flight ceiling by FLC_STEP once the sprint samples sit within 0.02 of it while holding FLC_VMIN."""
    if not hasattr(env, "_xt_flth"):
        env._xt_flth = FLC_START
        env._xt_fl_last = (0.0, 0.0)
    acc = getattr(env, "_xt_fl_acc", None)
    if acc is not None and float(acc[0]) >= SX_N:
        phi, vx = float(acc[1] / acc[0]), float(acc[2] / acc[0])
        env._xt_fl_last = (phi, vx)
        if phi <= env._xt_flth + 0.02 and vx >= FLC_VMIN and env._xt_flth > FLC_FINAL + 1e-6:
            env._xt_flth = max(FLC_FINAL, env._xt_flth - FLC_STEP)
            print(f"[FL] flight ceiling -> {env._xt_flth:.2f} (phi {phi:.3f}, vx {vx:.2f})", flush=True)
        acc.zero_()
    return {"fl_ceiling": float(env._xt_flth), "fl_phi": env._xt_fl_last[0], "fl_vx": env._xt_fl_last[1]}


def arm21r3d1_env_cfg(play=False):
    """R3D1 (ChatGPT Round 99): constrained PPO on the R3D0 Robust3 clone. Arm21SX env (mostly flat, sprint cohort + flat
    dashes, monotonic velocity reward, stance / duty / hip / impact / wheel-speed / posture / gap terms) with the airtime
    reward removed, the sprint range fixed by XT_SX_START = XT_SX_MAX (no speed curriculum) and the flight-ceiling
    curriculum on (cost weight XT_S_WFL above the ceiling, steep extra above ceiling + 0.05)."""
    cfg = arm21sx_env_cfg(play)
    if play:
        return cfg
    cfg.commands["twist"].fl_curriculum = True
    cfg.rewards.pop("sx_air", None)
    cfg.curriculum["fl_curriculum"] = CurriculumTermCfg(func=_fl_curriculum)
    return cfg


def arm21r3d1_runner_cfg():
    """PPO from the clone (JointBCPPO: BC lambda XT_Y_BC to the clone as a small anchor), std XT_STD, LR 3e-5 fixed."""
    cfg = arm21y_runner_cfg("arm21r3d1")
    cfg.save_interval = 25
    cfg.max_iterations = 400
    return cfg
'''
open(p, "w", encoding="utf-8", newline="").write(s)

q = ROOT + r"\__init__.py"
t = open(q, encoding="utf-8").read()
if "Arm21R3D1" not in t:
    old = "arm21sx_env_cfg, arm21sx_runner_cfg, arm21r3d_runner_cfg  # noqa: E402"
    assert old in t
    t = t.replace(old, "arm21sx_env_cfg, arm21sx_runner_cfg, arm21r3d_runner_cfg, arm21r3d1_env_cfg, "
                       "arm21r3d1_runner_cfg  # noqa: E402")
    t = t.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D1\",\n"
        "    env_cfg=arm21r3d1_env_cfg(),\n    play_env_cfg=arm21r3d1_env_cfg(play=True),\n"
        "    rl_cfg=arm21r3d1_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(q, "w", encoding="utf-8", newline="").write(t)
print("ok")
