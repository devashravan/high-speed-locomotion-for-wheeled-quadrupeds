"""m30 (4 Dec, objective 5; team lead: "Yes, build and smoke"; Codex 247 / 248). Applied on top of patch_m28.py's env
output (phase4_arm21s_env_cfg.py). Two switches, both off by default (earlier runs unchanged):

XT_M30_CALFHIP=1   a calf touching its OWN hip ends the episode (port of the C1 chain: latched EpisodeContact sensors
    c1_own_hip_{fl,fr,rl,rr} = {leg}_calf_collision[123] vs {leg}_hip_collision, spawn-latch clearing, termination
    c1_calf_hip) and the existing failure cost b1_contact_fail (-100) charges once on B1 OR C1. Why: m29 / T6 fold the
    rear knee past its no-load speed under the flipped braking law and the calf hits the hip; training generates and
    detects that contact (mars_pose_test.py) but only limb_contact charged it.
XT_M30_W_FLEX=w    -w x sum over the four calves of clip((flexion speed - v_nl) / XT_M30_FLEX_WIDTH, 0, 2)^2,
    v_nl = 12.165 rad/s x the knee actuator's per-env speed scale (velocity_limit_motor / vel_nominal) = the speed at
    which the measured curve (and so the flipped braking limit) reaches zero torque. Flexion = calf joint velocity < 0.
    Not gated on the command (covers drops and brakes); spawn step skipped. The extension term _m2_knee is unchanged.
    No m26 / model_5500 physics trace crosses v_nl (Codex 248, seeds 0-2); m29 / T6 folds reach 16.9-17.3 rad/s.
    Logged: d2_stats/m30_flex_over_share (share of env steps with any knee past v_nl), d2_stats/m30_flex_excess
    (mean of the largest excess, rad/s).
Usage: python patch_m30.py <env_src (m28 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m30 (4 Dec, objective 5): own calf-hip contact ends the episode; knee flexion past its no-load speed =====
M30_CALFHIP = os.environ.get("XT_M30_CALFHIP", "0") == "1"
M30_W_FLEX = float(os.environ.get("XT_M30_W_FLEX", 0.0))
M30_FLEX_WIDTH = float(os.environ.get("XT_M30_FLEX_WIDTH", 1.0))
_M30_KNEE_NL = 24.33 / 2.0      # measured curve's zero (motor side 24.33 rad/s), knee gear 2, nominal speed scale


def _m30_knee_act(env, st):
    """(knee actuator, column of each _D2State calf in that actuator), cached."""
    c = env.__dict__.get("_xt_m30_knee")
    if c is None:
        from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
        robot = env.scene["robot"]
        _, names = robot.find_joints([f"{l}_calf_joint" for l in ("FL", "FR", "RL", "RR")], preserve_order=True)
        hit = None
        for a in robot.actuators:
            if not isinstance(a, MeasuredLegActuator):
                continue
            tn = list(a._target_names)
            cols = [next((i for i, t in enumerate(tn) if t == n or t.endswith("/" + n)), None) for n in names]
            if all(v is not None for v in cols):
                hit = (a, torch.tensor(cols, dtype=torch.long, device=env.device))
        assert hit is not None, "m30: no measured knee actuator covering the four calves"
        c = env._xt_m30_knee = hit
    return c


def _m30_flex(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    a, cols = _m30_knee_act(env, st)
    vnl = _M30_KNEE_NL * a.velocity_limit_motor[:, cols] / a.vel_nominal[:, cols]
    flex = -env.scene["robot"].data.joint_vel[:, st.calf]             # + = the knee folds (toward the -2.80 stop)
    over = flex - vnl
    ex = (over / M30_FLEX_WIDTH).clamp(0.0, 2.0)
    on = env.episode_length_buf > 1
    cost = ex.square().sum(dim=1)
    allr = torch.ones_like(on)
    big = over.max(dim=1).values
    _d2_stat(env, "m30_flex_over_share", allr, (on & (big > 0.0)).float())
    _d2_stat(env, "m30_flex_excess", allr, torch.where(on, big.clamp(min=0.0), torch.zeros_like(big)))
    return torch.where(on, cost, torch.zeros_like(cost))


def arm21d2_env_cfg(play=False):
'''
BLOCK = '''    if M30_CALFHIP:                                  # m30: own calf-hip contact ends the episode (C1 port)
        cfg.scene.sensors = (*cfg.scene.sensors, *(
            _C1ContactCfg(name=name,
                          primary=_C1ContactMatch(mode="geom", entity="robot", pattern=rf"{leg}_calf_collision[123]"),
                          secondary=_C1ContactMatch(mode="geom", entity="robot", pattern=f"{leg}_hip_collision"),
                          fields=("found", "force"), reduce="netforce", num_slots=1)
            for leg, name in zip(_C1_LEGS, _C1_CONTACTS)
        ))
        terms = cfg.terminations
        assert terms["b1_contact"].func is _b1b_contact, ("M30_B1B_CONTACT_ANCHOR", terms["b1_contact"].func)
        terms["b1_contact"] = _c1_replace(terms["b1_contact"], func=_c1_b1_contact)
        terms["c1_calf_hip"] = TerminationTermCfg(func=_c1_calf_hip)
        if "b1_contact_fail" in r:
            assert r["b1_contact_fail"].func is _b1b_fail, ("M30_B1B_COST_ANCHOR", r["b1_contact_fail"].func)
            r["b1_contact_fail"] = _c1_replace(r["b1_contact_fail"], func=_c1_contact_fail)
        print(f"[INFO] m30: own calf-hip termination on ({', '.join(_C1_CONTACTS)}); "
              f"b1_contact_fail charges B1 or C1: {'b1_contact_fail' in r}", flush=True)
    if M30_W_FLEX > 0.0:
        r["m30_flex"] = RewardTermCfg(func=_m30_flex, weight=-M30_W_FLEX)
        print(f"[INFO] m30: knee flexion hinge weight {M30_W_FLEX} width {M30_FLEX_WIDTH} rad/s at v_nl "
              f"{_M30_KNEE_NL:.3f} x speed scale", flush=True)
    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)
'''
reps = [
    ("def arm21d2_env_cfg(play=False):\n", FUNCS),
    ('    cfg.curriculum["d2_stats"] = CurriculumTermCfg(func=_d2_stats)\n', BLOCK),
]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
