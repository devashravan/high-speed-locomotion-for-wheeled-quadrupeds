"""m31 (4 Dec night, objective 5 stage 2; Codex 249 / 250). Applied on top of patch_m30.py's env output. One switch, off by
default (earlier runs unchanged):

XT_M31_GAP="f0,f2,f4,f6,fpush,width,weight"   same-side front-rear wheel distance floor (m): one per actuator lag of the
    episode (0 / 2 / 4 / 6 physics steps = 0 / 10 / 20 / 30 ms) on flat, unloaded rows commanded forward > 3 m/s, and a
    separate floor fpush on push-recovery rows (the m2 recovery mask: < XT_M2_REC_S s after a push, command > 5), whatever
    the lag (Codex 250: a push dip is normal; the lag floor would charge the maximum there). Independent of the teacher
    selection. Cost = weight x clip((floor - d) / width, 0, 3)^2, d = min over the two sides of |wheel FL - wheel RL|,
    |FR - RR| (wheel geom centres, as _m2_gap and the evaluator's whole-run wheel_gap_min_mm). Floors are set at the
    selected teacher's measured 12-seed minima (they stop the student mixing below its teacher; m30 @6100 went ~10 mm
    below both parents) - a soft cost cannot guarantee a run minimum.
    Logged: d2_stats/m31_gap_below_lag{0,2,4,6}, m31_gap_below_push (share of the rows below their floor), m31_gap_d_mean.
Usage: python patch_m31.py <env_src (m30 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m31 (4 Dec night): wheel-gap floor per actuator lag + a push-recovery floor =====
M31_GAP = tuple(float(v) for v in os.environ.get("XT_M31_GAP", "").split(",")) if os.environ.get("XT_M31_GAP") else None
assert M31_GAP is None or len(M31_GAP) == 7, M31_GAP


def _m31_gap(env):
    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _flat_tile, _loaded
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    vx = env.command_manager.get_command("twist")[:, 0]
    rows = (env.episode_length_buf > 1) & _flat_tile(env) & ~_loaded(env) & (vx > 3.0)
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        lag = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    floor = torch.full_like(d, M31_GAP[0])
    for i, steps in enumerate((2, 4, 6)):
        floor = torch.where(lag == steps, torch.full_like(d, M31_GAP[1 + i]), floor)
    rec = _m2_rec_mask(env)
    floor = torch.where(rec, torch.full_like(d, M31_GAP[4]), floor)
    cost = ((floor - d) / M31_GAP[5]).clamp(0.0, 3.0).square()
    for steps in (0, 2, 4, 6):
        m = rows & (lag == steps) & ~rec
        _d2_stat(env, f"m31_gap_below_lag{steps}", m, (d < floor).float())
    _d2_stat(env, "m31_gap_below_push", rows & rec, (d < floor).float())
    _d2_stat(env, "m31_gap_d_mean", rows, d)
    return torch.where(rows, cost, torch.zeros_like(cost))


def arm21d2_env_cfg(play=False):
'''
BLOCK_OLD = '''    if M30_W_FLEX > 0.0:
'''
BLOCK_NEW = '''    if M31_GAP is not None:
        r["m31_gap"] = RewardTermCfg(func=_m31_gap, weight=-M31_GAP[6])
        print(f"[INFO] m31: wheel-gap floor per lag {M31_GAP[:4]} m, push-recovery floor {M31_GAP[4]} m, width "
              f"{M31_GAP[5]}, weight {M31_GAP[6]}", flush=True)
    if M30_W_FLEX > 0.0:
'''
reps = [("def arm21d2_env_cfg(play=False):\n", FUNCS), (BLOCK_OLD, BLOCK_NEW)]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
