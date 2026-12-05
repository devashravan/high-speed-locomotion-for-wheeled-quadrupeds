"""m37 (5 Dec, sim2real plan 263): hardware-like perturbations for one combined fine-tune from m36b @6997. All default off.

Env cfg (phase4_arm21s_env_cfg.py):
  XT_M37_MISS="frac,pmax,burst"   at reset a share `frac` of envs gets a missed-tick rate p ~ U(0, pmax); every policy
                                  step such an env, with probability p, keeps its previous processed leg/wheel targets
                                  (the drive holds the last target; the policy's own action history is unchanged); a miss
                                  repeats on the next step with probability `burst` (double misses).
  XT_M37_KP="frac,lo,hi,kdlo,kdhi,res"  at reset a share `frac` of envs gets leg kp x U(lo, hi) and kd x U(kdlo, kdhi)
                                  (common mode) times a per-leg residual U(1-res, 1+res); the rest keep the defaults.
  XT_M37_OS="frac,alo,ahi"        at reset a share `frac` of envs gets an overspeed braking floor alpha ~ U(alo, ahi) on
                                  every measured leg joint (actuator param os_alpha, measured_leg.py patch).
  XT_M37_WIN=steps (default 10)   a missed tick marks the env as perturbed for this many policy steps.
  Perturbed rows (miss window, kp-scaled envs, os envs) are OR-ed into the drifting-delay copy mask, so they get the
  XT_B4_JIT_BCW copy weight (0.1 in m36b): PPO decides recovery there; clean rows keep the full copy.
Logged: d2_stats/m37_miss_share, m37_pert_share.

Actuator (xterra_loco/mjlab/actuator/measured_leg.py): new param os_alpha (default 0 = unchanged). For |w| above the
joint no-load speed the bounds become [-cap, -B] (w > 0) / [B, cap] (w < 0), B = os_alpha * min(cap, s (|w| - w0)),
cap = gear x torque_scale x 38.71, s = gear^2 x torque_scale x 38.71 / (24.33 - 9.94) / speed_scale.
Usage: python patch_m37.py <env_cfg path> <measured_leg.py path>"""
import sys

env_p, leg_p = sys.argv[1:3]

# ---------------- actuator ----------------
s = open(leg_p, encoding="utf-8").read()
assert "os_alpha" not in s
a1 = "def measured_leg_limits(vel, gear, torque_scale, speed_scale, offset, brake_frac):\n"
b1 = "def measured_leg_limits(vel, gear, torque_scale, speed_scale, offset, brake_frac, os_alpha=None):\n"
a2 = ("    pos = vel >= 0.0\n"
      "    hi = torch.where(pos, drive, brake)\n"
      "    lo = torch.where(pos, -brake, -drive)\n"
      "    return lo, hi\n")
b2 = ("    pos = vel >= 0.0\n"
      "    hi = torch.where(pos, drive, brake)\n"
      "    lo = torch.where(pos, -brake, -drive)\n"
      "    if os_alpha is not None:                    # m37: braking floor above no-load speed (0 = unchanged)\n"
      "        cap = gear * torque_scale * MEASURED_LEG_PLATEAU\n"
      "        w0 = MEASURED_LEG_NO_LOAD * speed_scale / gear\n"
      "        sl = gear * gear * torque_scale * MEASURED_LEG_PLATEAU / (MEASURED_LEG_NO_LOAD - 9.94) / speed_scale\n"
      "        flo = os_alpha * torch.minimum(cap, sl * torch.clamp(vel.abs() - w0, min=0.0))\n"
      "        over = (os_alpha > 0.0) & (vel.abs() > w0)\n"
      "        hi = torch.where(over & pos, -flo, torch.where(over, cap, hi))\n"
      "        lo = torch.where(over & pos, -cap, torch.where(over, flo, lo))\n"
      "    return lo, hi\n")
a3 = ('        "pos_hi",\n    )\n')
b3 = ('        "pos_hi",\n        "os_alpha",           # m37: overspeed braking floor (0 = off)\n    )\n')
a4 = ("            params[\"drive_offset\"], params[\"brake_frac\"])\n")
b4 = ("            params[\"drive_offset\"], params[\"brake_frac\"], params[\"os_alpha\"])\n")
a5 = ("        self.derate_margin = full(0.0)\n")
b5 = ("        self.derate_margin = full(0.0)\n        self.os_alpha = full(0.0)\n")
for a, b in ((a1, b1), (a2, b2), (a3, b3), (a4, b4), (a5, b5)):
    assert s.count(a) == 1, (a[:50], s.count(a))
    s = s.replace(a, b)
open(leg_p, "w", encoding="utf-8", newline="\n").write(s)

# ---------------- env cfg ----------------
e = open(env_p, encoding="utf-8").read()
assert "XT_M37" not in e
FUNCS = '''

# ===== m37 (5 Dec, sim2real plan 263): missed ticks, gain spread, overspeed braking floor =====
def _m37_f(name):
    return tuple(float(v) for v in os.environ.get(name, "").split(",") if v)


M37_MISS = _m37_f("XT_M37_MISS")
M37_KP = _m37_f("XT_M37_KP")
M37_OS = _m37_f("XT_M37_OS")
M37_MOTOR = _m37_f("XT_M37_MOTOR")     # m39: "frac,tlo,thi,slo,shi" leg torque x U(tlo,thi), no-load speed x U(slo,shi)
M37_MOTOR_BC = float(os.environ.get("XT_M37_MOTOR_BC", "0"))   # 1 = weaker-motor envs keep the full copy weight
M37_WIN = int(os.environ.get("XT_M37_WIN", "10"))
M37_ON = bool(M37_MISS or M37_KP or M37_OS or M37_MOTOR)


def _m37_install(env):
    """Wrap the action manager once: missed ticks keep the previous processed targets of the affected envs."""
    am = env.action_manager
    orig = am.process_action
    terms = list(am._terms.values())

    def process_action(action):
        prev = [t._processed_actions.clone() for t in terms]
        orig(action)
        p = env._xt_m37_p
        rep = env._xt_m37_rep
        miss = (torch.rand(env.num_envs, device=env.device) < p) | rep
        miss = miss & (env.episode_length_buf > 2)
        if M37_MISS and len(M37_MISS) > 2:
            env._xt_m37_rep = miss & (torch.rand(env.num_envs, device=env.device) < M37_MISS[2]) & ~rep
        else:
            env._xt_m37_rep = torch.zeros_like(miss)
        if miss.any():
            for t, pv in zip(terms, prev):
                t._processed_actions[miss] = pv[miss]
        env._xt_m37_left = torch.where(miss, torch.full_like(env._xt_m37_left, M37_WIN),
                                       torch.clamp(env._xt_m37_left - 1, min=0))
        _d2_stat(env, "m37_miss_share", p > 0.0, miss.float())

    am.process_action = process_action
    env._xt_m37_hooked = True


def _m37_reset(env, env_ids):
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_m37_p"):
        env._xt_m37_p = torch.zeros(n, device=dev)
        env._xt_m37_rep = torch.zeros(n, dtype=torch.bool, device=dev)
        env._xt_m37_left = torch.zeros(n, dtype=torch.long, device=dev)
        env._xt_m37_pers = torch.zeros(n, dtype=torch.bool, device=dev)
    if M37_MISS and not getattr(env, "_xt_m37_hooked", False):
        _m37_install(env)
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=dev)
    ids = ids.to(dev, dtype=torch.long)
    k = ids.numel()
    if k == 0:
        return
    env._xt_m37_left[ids] = 0
    env._xt_m37_rep[ids] = False
    pers = torch.zeros(k, dtype=torch.bool, device=dev)
    if M37_MISS:
        on = torch.rand(k, device=dev) < M37_MISS[0]
        env._xt_m37_p[ids] = torch.where(on, torch.rand(k, device=dev) * M37_MISS[1], torch.zeros(k, device=dev))
    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
    legs = [a for a in env.scene["robot"].actuators if isinstance(a, MeasuredLegActuator)]
    if M37_KP:
        fr, lo, hi, dlo, dhi, res = M37_KP
        on = torch.rand(k, device=dev) < fr
        pers |= on
        kps = lo + torch.rand(k, device=dev) * (hi - lo)
        kds = dlo + torch.rand(k, device=dev) * (dhi - dlo)
        for a in legs:
            nj = a.stiffness.shape[1]
            r = 1.0 + (torch.rand(k, 1, device=dev) * 2.0 - 1.0) * res
            ks = torch.where(on[:, None], kps[:, None] * r, torch.ones(k, 1, device=dev)).expand(k, nj)
            ds = torch.where(on[:, None], kds[:, None] * r, torch.ones(k, 1, device=dev)).expand(k, nj)
            a.stiffness[ids] = a.default_stiffness[ids] * ks
            a.damping[ids] = a.default_damping[ids] * ds
    if M37_OS:
        fr, alo, ahi = M37_OS
        on = torch.rand(k, device=dev) < fr
        pers |= on
        al = torch.where(on, alo + torch.rand(k, device=dev) * (ahi - alo), torch.zeros(k, device=dev))
        for a in legs:
            a.os_alpha[ids] = al[:, None].expand(k, a.os_alpha.shape[1])
    if M37_MOTOR:                                   # m39: weaker motors (battery sag / hot windings), per env, all legs
        fr, tlo, thi, slo, shi = M37_MOTOR
        on = torch.rand(k, device=dev) < fr
        if M37_MOTOR_BC < 0.5:
            pers |= on
        ts = torch.where(on, tlo + torch.rand(k, device=dev) * (thi - tlo), torch.ones(k, device=dev))
        ss = torch.where(on, slo + torch.rand(k, device=dev) * (shi - slo), torch.ones(k, device=dev))
        for a in legs:
            nj = a.saturation_effort.shape[1]
            a.saturation_effort[ids] = a.sat_nominal[ids] * ts[:, None].expand(k, nj)
            a.velocity_limit_motor[ids] = a.vel_nominal[ids] * ss[:, None].expand(k, nj)
        _d2_stat(env, "m37_motor_tscale", on, ts)
    env._xt_m37_pers[ids] = pers


def _m37_pert(env):
    if not hasattr(env, "_xt_m37_pers"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    m = env._xt_m37_pers | (env._xt_m37_left > 0)
    _d2_stat(env, "m37_pert_share", torch.ones_like(m), m.float())
    return m
'''
anchor_f = "\n\ndef _d2_slope_pin(env, env_ids):\n"
assert e.count(anchor_f) == 1
e = e.replace(anchor_f, FUNCS + anchor_f)
a6 = "    env.extras[\"b4_jit_mask\"] = m\n    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)\n"
b6 = ("    if M37_ON:\n        m = m | _m37_pert(env)\n"
      "    env.extras[\"b4_jit_mask\"] = m\n    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)\n")
assert e.count(a6) == 1
e = e.replace(a6, b6)
a7 = "    if M36_PIN:\n        cfg.curriculum[\"m36_pin\"] = CurriculumTermCfg(func=_m36_pin)\n"
b7 = (a7 + "    if M37_ON:\n"
      "        assert B4_FRAC > 0.0, \"m37 needs the drifting-delay copy mask (XT_B4_JIT_FRAC > 0)\"\n"
      "        cfg.events[\"m37_reset\"] = _C1EventTermCfg(func=_m37_reset, mode=\"reset\")\n"
      "        print(f\"[INFO] m37: missed ticks {M37_MISS}, gain spread {M37_KP}, overspeed floor {M37_OS}, motor {M37_MOTOR}, \"\n"
      "              f\"perturbed-row window {M37_WIN}\", flush=True)\n")
assert e.count(a7) == 1
e = e.replace(a7, b7)
open(env_p, "w", encoding="utf-8", newline="\n").write(e)
print("patched", env_p, leg_p)
