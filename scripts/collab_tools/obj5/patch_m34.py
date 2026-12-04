"""m34 (4 Dec night, objective 5): FRONT-knee extension hinge at the knee's no-load speed. Applied on top of
patch_m31.py's env output. One switch, off by default:

XT_M34_W_FEXT=w   -w x sum over the two FRONT calves of clip((extension speed - v_nl) / XT_M34_FEXT_WIDTH, 0, 2)^2,
    v_nl = 12.165 x the knee actuator's per-env speed scale (as the m30 flexion hinge), extension = calf joint velocity > 0
    (toward the -0.86 straight stop); every command, spawn step skipped.
    Why (front_ext_scan.py over 188 laptop dash logs): runs where a front calf extends past its no-load speed have the
    lowest same-side wheel gaps (mean 276.8 / min 207.2 mm vs 298.3 / 273.3 without); every gap below 250 mm (m31 @6100
    W34 s9 237, m32 @6100 W33 s1 236, m26 on blocks 207 / 213) has a front calf flying open to -0.69..-0.75 at 18-25 rad/s:
    under the flipped braking law the knee has zero torque there, so it slams onto its straight stop while the thigh is
    swung back. Rear knees routinely extend at 22-23 rad/s at push-off (harmless for the gap): not costed here; the old
    _m2_knee (all calves, > 11 rad/s, cmd > 5, weight 0.25) is unchanged.
    Logged: d2_stats/m34_fext_over_share, m34_fext_excess.
Usage: python patch_m34.py <env_src (m31 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m34 (4 Dec night): front-knee extension hinge at no-load =====
M34_W_FEXT = float(os.environ.get("XT_M34_W_FEXT", 0.0))
M34_FEXT_WIDTH = float(os.environ.get("XT_M34_FEXT_WIDTH", 1.0))
M34_FEXT_ONSET = float(os.environ.get("XT_M34_FEXT_ONSET", 1.0))   # Codex 253: 0.8 x v_nl, width 2, weight 1


def _m34_fext(env):
    st = getattr(env, "_xt_d2", None)
    if st is None:
        st = env._xt_d2 = _D2State(env)
    a, cols = _m30_knee_act(env, st)
    vnl = _M30_KNEE_NL * a.velocity_limit_motor[:, cols] / a.vel_nominal[:, cols]
    ext = env.scene["robot"].data.joint_vel[:, st.calf]              # + = the knee extends (toward the straight stop)
    over = (ext - vnl)[:, :2]                                         # _D2State calf order FL, FR, RL, RR -> front two
    ex = ((ext - M34_FEXT_ONSET * vnl)[:, :2] / M34_FEXT_WIDTH).clamp(0.0, 2.0)   # cost onset (stat stays at v_nl)
    on = env.episode_length_buf > 1
    cost = ex.square().sum(dim=1)
    allr = torch.ones_like(on)
    big = over.max(dim=1).values
    _d2_stat(env, "m34_fext_over_share", allr, (on & (big > 0.0)).float())
    _d2_stat(env, "m34_fext_excess", allr, torch.where(on, big.clamp(min=0.0), torch.zeros_like(big)))
    return torch.where(on, cost, torch.zeros_like(cost))


def arm21d2_env_cfg(play=False):
'''
BLOCK_OLD = '''    if M30_W_FLEX > 0.0:
'''
BLOCK_NEW = '''    if M34_W_FEXT > 0.0:
        r["m34_fext"] = RewardTermCfg(func=_m34_fext, weight=-M34_W_FEXT)
        print(f"[INFO] m34: front-knee extension hinge weight {M34_W_FEXT} width {M34_FEXT_WIDTH} rad/s, onset "
              f"{M34_FEXT_ONSET} x v_nl {_M30_KNEE_NL:.3f} x speed scale", flush=True)
    if M30_W_FLEX > 0.0:
'''
reps = [("def arm21d2_env_cfg(play=False):\n", FUNCS), (BLOCK_OLD, BLOCK_NEW)]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
