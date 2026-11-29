"""One-off (26 Nov, the team lead: torque >= 95 % of the limit ideally 0 % of the time, <= 25 % acceptable; speed must go UP to
6.5): TQS = constrained PPO on the R3D0b Robust3 clone with (a) the judge's measured leg curve in the simulator for every
env (MeasuredLegActuator, exact nominal motor), (b) requested-torque costs (ChatGPT Round 101 normalised form), on top of
the R3D1 env (sprint lane, velocity reward, flight ceiling, impacts, posture). Registers Phase4-Arm21TQS. Idempotent."""
ROOT = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w"
p = ROOT + r"\phase4_arm21s_env_cfg.py"
s = open(p, encoding="utf-8").read()
if "arm21tqs_env_cfg" not in s:
    s = s.rstrip("\n") + '''


# ---------------------------------------------------------------------------------------------------------------------
# TQS (26 Nov): requested-torque usage per joint at the policy step (the team lead's 95 % rule; ChatGPT Round 101 form).
# tau_req = kp (q* - q) + kd (w* - w) (legs, kp 40 kd 1), kd (w* - w) (wheels, kd 0.5), from the entity's joint targets.
# Signed limits at the current w: legs = judge's measured curve (knee x2 torque / 2 speed, braking at the plateau),
# wheels = DC line (sat 14, v_nl 45). u = tau / hi (tau >= 0) or tau / lo (tau < 0); a drive request where the limit has
# the wrong sign (joint past no-load speed) counts as u = 2. Costs: shoulder s = clip((u - 0.85) / 0.10, 0, 1)^2 and
# violation v = (max(0, tau - 0.95 hi, 0.95 lo - tau) / stall)^2, each as mean over the 16 joints and as the worst joint.
TQ_W = {k: float(os.environ.get(f"XT_TQW_{k.upper()}", d)) for k, d in
        (("ms", 1.0), ("ws", 1.0), ("mv", 10.0), ("wv", 10.0))}
_TQ_GROUPS = ("hip", "thigh", "calf", "wheel")


class _TQState:
    def __init__(self, env):
        robot = env.scene["robot"]
        names = robot.joint_names
        d = env.device
        legs = ("FL", "FR", "RL", "RR")
        self.ids = [names.index(f"{l}_{g}_joint") for l in legs for g in _TQ_GROUPS]
        self.grp = torch.tensor([_TQ_GROUPS.index(g) for l in legs for g in _TQ_GROUPS], device=d)
        wheel = self.grp == 3
        self.wheel = wheel
        self.kp = torch.where(wheel, torch.zeros(16, device=d), torch.full((16,), 40.0, device=d))
        self.kd = torch.where(wheel, torch.full((16,), 0.5, device=d), torch.ones(16, device=d))
        self.gear = torch.where(self.grp == 2, torch.full((16,), 2.0, device=d), torch.ones(16, device=d))
        self.stall = torch.where(wheel, torch.full((16,), 14.0, device=d), 38.71 * self.gear)
        self.step = -1
        self.out = None


def _tq_update(env):
    st = getattr(env, "_xt_tq", None)
    if st is None:
        st = env._xt_tq = _TQState(env)
    if st.step == env.common_step_counter:
        return st.out
    st.step = env.common_step_counter
    from xterra_loco.mjlab.actuator.measured_leg import measured_leg_limits
    data = env.scene["robot"].data
    q, w = data.joint_pos[:, st.ids], data.joint_vel[:, st.ids]
    qt, wt = data.joint_pos_target[:, st.ids], data.joint_vel_target[:, st.ids]
    tau = st.kp * (qt - q) + st.kd * (wt - w)
    one = torch.ones_like(w)
    lo_l, hi_l = measured_leg_limits(w, st.gear * one, one, one, 0.0 * one, one)
    wc = w.clamp(-90.0, 90.0)
    hi_w = torch.clamp(14.0 * (1.0 - wc / 45.0), max=14.0)
    lo_w = torch.clamp(14.0 * (-1.0 - wc / 45.0), min=-14.0)
    hi = torch.where(st.wheel, hi_w, hi_l)
    lo = torch.where(st.wheel, lo_w, lo_l)
    u_pos = torch.where(hi > 1e-6, tau / hi.clamp(min=1e-6), torch.where(tau > 1e-6, 2.0 * one, 0.0 * one))
    u_neg = torch.where(lo < -1e-6, tau / lo.clamp(max=-1e-6), torch.where(tau < -1e-6, 2.0 * one, 0.0 * one))
    u = torch.where(tau >= 0.0, u_pos, u_neg)
    sh = ((u - 0.85) / 0.10).clamp(0.0, 1.0).square()
    e = torch.maximum(torch.maximum(tau - torch.where(hi > 0, 0.95 * hi, hi), torch.where(lo < 0, 0.95 * lo, lo) - tau),
                      torch.zeros_like(tau))
    vi = (e / st.stall).square()
    st.out = dict(ms=sh.mean(1), ws=sh.max(1)[0], mv=vi.mean(1), wv=vi.max(1)[0])
    m = _mask(env)
    allm = torch.ones_like(m)
    for g, name in enumerate(_TQ_GROUPS):
        sel = st.grp == g
        _stat(env, f"tq_over95_{name}", m, (u[:, sel] >= 0.95).float().mean(1))
        _stat(env, f"tq_over95_{name}_all", allm, (u[:, sel] >= 0.95).float().mean(1))
    return st.out


def _tq_term(key):
    def f(env):
        return _tq_update(env)[key]
    f.__name__ = f"_tq_{key}"
    return f


def arm21tqs_env_cfg(play=False):
    """TQS: R3D1 env + measured leg law on every env + requested-torque costs; no wheel-speed cost (the team lead: no omega
    derating)."""
    import dataclasses

    from mjlab.managers.event_manager import EventTermCfg

    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuatorCfg, measured_leg_law

    from .phase4_deploy_env_cfg import _leg_actuator
    cfg = arm21r3d1_env_cfg(play)
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(_leg_actuator(a) for a in art.actuators)
    assert sum(isinstance(a, MeasuredLegActuatorCfg) for a in acts) == 2, [type(a) for a in acts]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))
    if play:
        return cfg
    cfg.events["leg_motor_law"] = EventTermCfg(func=measured_leg_law, mode="reset", params=dict(
        measured_frac=1.0, exact_frac=1.0, offset_nm=0.0, brake_range=(1.0, 1.0), derate_frac=0.0))
    r = cfg.rewards
    r.pop("s_overspeed", None)
    for k, w in TQ_W.items():
        if w > 0.0:
            r[f"tq_{k}"] = RewardTermCfg(func=_tq_term(k), weight=-w)
    return cfg
'''
    open(p, "w", encoding="utf-8", newline="").write(s)
    print("env cfg patched")

q = ROOT + r"\__init__.py"
t = open(q, encoding="utf-8").read()
if "Arm21TQS" not in t:
    old = "arm21r3d1_env_cfg, arm21r3d1_runner_cfg, arm21tq1_runner_cfg  # noqa: E402"
    assert old in t
    t = t.replace(old, "arm21r3d1_env_cfg, arm21r3d1_runner_cfg, arm21tq1_runner_cfg, arm21tqs_env_cfg  # noqa: E402")
    t = t.rstrip("\n") + (
        "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQS\",\n"
        "    env_cfg=arm21tqs_env_cfg(),\n    play_env_cfg=arm21tqs_env_cfg(play=True),\n"
        "    rl_cfg=arm21r3d1_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
    open(q, "w", encoding="utf-8", newline="").write(t)
    print("registered")
