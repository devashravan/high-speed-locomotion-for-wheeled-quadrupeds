"""One-off (26 Nov): add Arm21SX (speed curriculum sprint expert, the team lead "Yes, from YS3 init") to phase4_arm21s_env_cfg.py.
S1 / S2 behaviour unchanged by default (new knobs default to the old constants). Idempotent."""
p = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w\phase4_arm21s_env_cfg.py"
s = open(p, encoding="utf-8").read()
if "arm21sx_env_cfg" in s:
    raise SystemExit("already patched")


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old, s.count(old))
    s = s.replace(old, new)


# --- knobs -------------------------------------------------------------------------------------------------------------
rep("WIN = 25                                                   # 0.5 s at 50 Hz\n",
    "WIN = 25                                                   # 0.5 s at 50 Hz\n"
    "FL_TH = float(os.environ.get(\"XT_S_FLTH\", 0.30))           # SX: 0.40 (flight share above which it costs)\n"
    "LF_TH = float(os.environ.get(\"XT_S_LFTH\", 0.06))           # SX: 0.08 s (single all-wheel flight)\n"
    "# SX (speed curriculum): cohort / flat-dash range U(max(SX_LO, hi - SX_SPAN), hi); hi starts at SX_START and rises\n"
    "# SX_STEP whenever the sprint samples hold SX_RATIO of their command (>= SX_N samples), up to SX_MAX\n"
    "SX_START, SX_LO, SX_SPAN = float(os.environ.get(\"XT_SX_START\", 6.2)), 5.5, 0.7\n"
    "SX_STEP, SX_MAX, SX_RATIO = 0.25, float(os.environ.get(\"XT_SX_MAX\", 7.5)), float(os.environ.get(\"XT_SX_RATIO\", 0.95))\n"
    "SX_N = float(os.environ.get(\"XT_SX_N\", 2.0e5))\n"
    "AIR_REF = 0.25                                             # airtime reward saturates at 25 % all-wheel flight\n"
    "ST_MIN, ST_SCALE = 0.07, 0.03                              # minimum stance 70 ms\n"
    "DUTY_MAX, DUTY_SCALE = 0.60, 0.15                          # rear wheel contact share\n"
    "HIP_IN, HIP_SCALE = 0.0698, 0.05                           # hips at most 4 deg inward of default\n"
    "HIP_SIGN = (1.0, -1.0, 1.0, -1.0)                          # +hip moves every wheel +y: outward on the left legs\n")

# --- command: dynamic range + flat dash speeds -------------------------------------------------------------------------
rep("    @dataclass(kw_only=True)\n    class Arm21SCommandCfg(YCfg):\n        def build(self, env):",
    "    @dataclass(kw_only=True)\n    class Arm21SCommandCfg(YCfg):\n"
    "        sx_curriculum: bool = False\n        sprint_vmin: float = 6.0\n\n"
    "        def build(self, env):")
rep("            class Arm21SCommand(cls):\n                def _resample_command(self, env_ids):",
    "            class Arm21SCommand(cls):\n"
    "                def _sx_range(self):\n"
    "                    if not self.cfg.sx_curriculum:\n"
    "                        return S_CMD\n"
    "                    hi = float(getattr(self._env, \"_xt_sx_hi\", SX_START))\n"
    "                    return max(SX_LO, hi - SX_SPAN), hi\n\n"
    "                def _fixed_dash_speed(self, ids, u):\n"
    "                    out = super()._fixed_dash_speed(ids, u)\n"
    "                    if not self.cfg.sx_curriculum:\n"
    "                        return out\n"
    "                    e = self._env\n"
    "                    _, col = self.current_tiles()\n"
    "                    loaded = getattr(e, \"_xt_loaded\", torch.zeros(e.num_envs, dtype=torch.bool, device=e.device))\n"
    "                    pick = (col[ids] == self.flat_col) & ~loaded[ids]\n"
    "                    lo, hi = self._sx_range()\n"
    "                    return torch.where(pick, (lo + torch.rand_like(u) * (hi - lo)).to(out.dtype), out)\n\n"
    "                def _resample_command(self, env_ids):")
rep("                    u = torch.rand(ids.numel(), device=self.device)\n"
    "                    self.vel_command_b[ids, 0] = S_CMD[0] + u * (S_CMD[1] - S_CMD[0])\n",
    "                    u = torch.rand(ids.numel(), device=self.device)\n"
    "                    lo, hi = self._sx_range()\n"
    "                    self.vel_command_b[ids, 0] = lo + u * (hi - lo)\n")

# --- mask threshold ----------------------------------------------------------------------------------------------------
rep("    straight = (cmd[:, 0] >= 6.0) & (cmd[:, 1].abs() < 0.1) & (cmd[:, 2].abs() < 0.2)\n",
    "    vmin = float(getattr(tw.cfg, \"sprint_vmin\", 6.0))\n"
    "    straight = (cmd[:, 0] >= vmin) & (cmd[:, 1].abs() < 0.1) & (cmd[:, 2].abs() < 0.2)\n")

# --- state: contact timers, rear duty window, hips ---------------------------------------------------------------------
rep("        self.wheel_ids = [names.index(f\"{l}_wheel_joint\") for l in (\"FL\", \"FR\", \"RL\", \"RR\")]\n",
    "        self.wheel_ids = [names.index(f\"{l}_wheel_joint\") for l in (\"FL\", \"FR\", \"RL\", \"RR\")]\n"
    "        self.hip_ids = [names.index(f\"{l}_hip_joint\") for l in (\"FL\", \"FR\", \"RL\", \"RR\")]\n"
    "        self.hip_sign = torch.tensor(HIP_SIGN, device=d)\n"
    "        self.c_time = torch.zeros(n, 4, device=d)               # continuous contact time per wheel\n"
    "        self.prev = torch.zeros(n, 4, dtype=torch.bool, device=d)\n"
    "        self.rbuf = torch.zeros(n, WIN, 2, device=d)            # rear wheel contact window\n")
rep("    fl = mf * ((phi - 0.30) / 0.15).clamp(min=0.0).square()\n"
    "    lf = mf * ((st.t_air - 0.06) / 0.04).clamp(min=0.0).square()\n",
    "    fl = mf * ((phi - FL_TH) / 0.15).clamp(min=0.0).square()\n"
    "    lf = mf * ((st.t_air - LF_TH) / 0.04).clamp(min=0.0).square()\n"
    "    # SX terms. Stance length per wheel from substep contact: at a lift-off, the contact time just ended\n"
    "    lift = st.prev & ~touched & ~fresh.unsqueeze(1)\n"
    "    short = torch.where(lift, ((ST_MIN - st.c_time) / ST_SCALE).clamp(0.0, 2.0).square(), torch.zeros_like(st.c_time))\n"
    "    _stat(env, \"stance_at_lift\", m.unsqueeze(1) & lift, st.c_time)\n"
    "    _stat(env, \"lift_per_s\", m, lift.float().sum(1) / env.step_dt)\n"
    "    st.c_time = torch.where(touched, st.c_time + env.step_dt, torch.zeros_like(st.c_time))\n"
    "    st.c_time[fresh] = 0.0\n"
    "    st.prev = touched.clone()\n"
    "    stc = mf * short.sum(1) / env.step_dt                    # per lift-off event (the manager multiplies by dt)\n"
    "    st.rbuf[:, (st.ptr - 1) % WIN] = touched[:, 2:].float()\n"
    "    st.rbuf[fresh] = 1.0\n"
    "    duty = st.rbuf.mean(1)                                   # [n, 2] RL, RR\n"
    "    dut = mf * ((duty - DUTY_MAX) / DUTY_SCALE).clamp(min=0.0).square().mean(1)\n"
    "    hq = (data.joint_pos[:, st.hip_ids] - data.default_joint_pos[:, st.hip_ids]) * st.hip_sign   # + = outward\n"
    "    hip = mf * ((-HIP_IN - hq) / HIP_SCALE).clamp(min=0.0).square().mean(1)\n"
    "    air_r = mf * (phi / AIR_REF).clamp(0.0, 1.0)\n"
    "    _stat(env, \"rear_duty\", m, duty.mean(1))\n"
    "    _stat(env, \"hip_out_min_deg\", m, hq.min(1)[0] * 57.2958)\n"
    "    if getattr(tw.cfg, \"sx_curriculum\", False):\n"
    "        acc = env.__dict__.setdefault(\"_xt_sx_acc\", torch.zeros(3, device=env.device))\n"
    "        acc += torch.stack((mf.sum(), (mf * vx).sum(), (mf * tw.command[:, 0]).sum()))\n")
rep("    st.out = dict(prog=prog, over=over, req=rq, flight=fl, long=lf, imp=imp)\n",
    "    st.out = dict(prog=prog, over=over, req=rq, flight=fl, long=lf, imp=imp, stance=stc, duty=dut, hip=hip, air=air_r)\n")

# --- SX cfg ------------------------------------------------------------------------------------------------------------
s = s.rstrip("\n") + '''


def _sx_curriculum(env, env_ids):
    """Raise the sprint top speed by SX_STEP once the sprint samples hold SX_RATIO of their command."""
    if not hasattr(env, "_xt_sx_hi"):
        env._xt_sx_hi = SX_START
        env._xt_sx_last = 0.0
    acc = getattr(env, "_xt_sx_acc", None)
    if acc is not None and float(acc[0]) >= SX_N:
        ratio = float(acc[1]) / max(float(acc[2]), 1e-6)
        env._xt_sx_last = ratio
        if ratio >= SX_RATIO and env._xt_sx_hi < SX_MAX - 1e-6:
            env._xt_sx_hi = min(SX_MAX, env._xt_sx_hi + SX_STEP)
            print(f"[SX] top speed -> {env._xt_sx_hi:.2f} (held {ratio:.3f})", flush=True)
        acc.zero_()
    return {"sx_hi": float(env._xt_sx_hi), "sx_ratio": float(env._xt_sx_last)}


SX_W = {"air": float(os.environ.get("XT_SX_WAIR", 1.5)), "stance": float(os.environ.get("XT_SX_WSTANCE", 0.3)),
        "duty": float(os.environ.get("XT_SX_WDUTY", 0.5)), "hip": float(os.environ.get("XT_SX_WHIP", 0.5))}


def arm21sx_env_cfg(play=False):
    """Arm21SX speed curriculum sprint expert (26 Nov, the team lead "Yes, from YS3 init"): Arm21S2 (mostly flat, monotonic
    velocity reward 3 / (m/s), relaxed smoothness, legacy contact-pattern terms off, wheel gaps / self-contact / attitude
    kept) plus
      * a speed curriculum: the cohort and the flat unloaded dashes (standing starts) draw U(max(5.5, hi - 0.7), hi), hi from
        6.2 up by 0.25 whenever the sprint samples hold 95 % of the command, up to 7.5; sprint mask from 5.4 m/s;
      * airtime reward +W clip(phi / 0.25, 0, 1) (phi = 0.5 s share of all-wheel flight), flight cost above XT_S_FLTH
        (launch 0.40) and steep above 0.45, single flight above XT_S_LFTH (launch 0.08 s);
      * minimum stance: per lift-off max(0, (0.07 - t_contact) / 0.03)^2 (capped at 4);
      * rear duty: max(0, (D - 0.60) / 0.15)^2, D = 0.5 s rear-wheel contact share;
      * hips: max(0, (-4 deg - outward hip) / 0.05)^2, mean over legs.
    All new terms on sprint samples only."""
    cfg = arm21s2_env_cfg(play)
    if play:
        return cfg
    tw = cfg.commands["twist"]
    tw.sx_curriculum = True
    tw.sprint_vmin = 5.4
    r = cfg.rewards
    r["sx_air"] = RewardTermCfg(func=_s_term("air"), weight=SX_W["air"])
    r["sx_stance"] = RewardTermCfg(func=_s_term("stance"), weight=-SX_W["stance"])
    r["sx_duty"] = RewardTermCfg(func=_s_term("duty"), weight=-SX_W["duty"])
    r["sx_hip"] = RewardTermCfg(func=_s_term("hip"), weight=-SX_W["hip"])
    cfg.curriculum["sx_curriculum"] = CurriculumTermCfg(func=_sx_curriculum)
    return cfg


def arm21sx_runner_cfg():
    """Plain PPO from YS3-620 (JointBCPPO, lambda 0), std XT_STD learnable (XT_STD_FREEZE=0), fixed LR 3e-5."""
    cfg = arm21y_runner_cfg("arm21sx")
    cfg.save_interval = 25
    cfg.max_iterations = 450
    return cfg
'''
open(p, "w", encoding="utf-8", newline="").write(s)

q = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w\__init__.py"
t = open(q, encoding="utf-8").read()
if "Arm21SX" not in t:
    old = "arm21s2_runner_cfg  # noqa: E402"
    assert old in t
    t = t.replace(old, "arm21s2_runner_cfg, arm21sx_env_cfg, arm21sx_runner_cfg  # noqa: E402")
    t = t.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21SX\",\n"
        "    env_cfg=arm21sx_env_cfg(),\n    play_env_cfg=arm21sx_env_cfg(play=True),\n"
        "    rl_cfg=arm21sx_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(q, "w", encoding="utf-8", newline="").write(t)
print("ok")
