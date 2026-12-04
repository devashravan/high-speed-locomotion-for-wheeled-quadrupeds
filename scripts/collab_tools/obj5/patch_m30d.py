"""m30 DIAGNOSTIC (4 Dec night): WHERE in training does the own calf-hip fold happen? Applied on top of patch_m30.py's env
output. Switch XT_M30_DIAG=1 (needs XT_M30_CALFHIP=1): the c1_calf_hip termination is wrapped; every env step it adds
the exposure (env steps, spawn step excluded) and the hits (envs whose own calf-hip latch fired this step) per category:
  lag   = actuator lag of the episode (physics steps, B1)      b4 = drifting-delay episode (B4)
  W     = wheel limit bin (<30, 30-33, 33-35, >35)            mirror = flipped braking law on this env
  load  = payload episode                                     terr = terrain column name
  cmd   = commanded vx bin (<1, 1-3, 3-5, 5-6, >=6)
and every XT_M30_DIAG_EVERY env steps prints one line "M30D {json}" with {cat: {value: [exposure, hits]}}.
Usage: python patch_m30d.py <env_src (m30 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m30 diagnostic: where do own calf-hip folds happen in training =====
M30_DIAG = os.environ.get("XT_M30_DIAG", "0") == "1"
M30_DIAG_EVERY = int(os.environ.get("XT_M30_DIAG_EVERY", 2000))


def _m30d_calf_hip(env):
    import json
    hit = _c1_calf_hip(env)
    on = env.episode_length_buf > 1
    st = env.__dict__.setdefault("_xt_m30d", {})
    n, dev = env.num_envs, env.device
    cats = {}
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is not None:
        cats["lag"] = lag.long()
    b4 = getattr(env, "_xt_b4_jit", None)
    if b4 is not None:
        cats["b4"] = b4.long()
    w5 = getattr(env, "_xt_w5", None)
    if w5 is not None:
        cats["W"] = torch.bucketize(w5, torch.tensor([30.0, 33.0, 35.0], device=dev))
    fl = env.__dict__.get("_xt_m2_flip")
    if fl is not None:
        cats["mirror"] = fl.long()
    ld = getattr(env, "_xt_loaded", None)
    if ld is not None:
        cats["load"] = ld.long()
    cats["terr"] = env.scene.terrain.terrain_types.long()
    vx = env.command_manager.get_command("twist")[:, 0]
    cats["cmd"] = torch.bucketize(vx, torch.tensor([1.0, 3.0, 5.0, 6.0], device=dev))
    for c, v in cats.items():
        k = int(v.max().item()) + 1 if v.numel() else 1
        k = max(k, 8)
        e = torch.zeros(k, device=dev).index_add_(0, v[on], torch.ones(int(on.sum()), device=dev))
        h = torch.zeros(k, device=dev).index_add_(0, v[on & hit], torch.ones(int((on & hit).sum()), device=dev))
        a = st.get(c)
        if a is None or a.shape[1] < k:
            b = torch.zeros(2, k, device=dev)
            if a is not None:
                b[:, :a.shape[1]] = a
            a = st[c] = b
        a[0, :k] += e
        a[1, :k] += h
    if env.common_step_counter % M30D_EVERY_SAFE(env) == 0:
        names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
        out = {}
        for c, a in st.items():
            d = {}
            for i in range(a.shape[1]):
                if float(a[0, i]) > 0:
                    key = names[i] if c == "terr" and i < len(names) else str(i)
                    d[key] = [int(a[0, i]), int(a[1, i])]
            out[c] = d
        print("M30D " + json.dumps(out), flush=True)
    return hit


def M30D_EVERY_SAFE(env):
    return max(int(M30_DIAG_EVERY), 1)


def arm21d2_env_cfg(play=False):
'''
BLOCK_OLD = '''        terms["c1_calf_hip"] = TerminationTermCfg(func=_c1_calf_hip)
'''
BLOCK_NEW = '''        terms["c1_calf_hip"] = TerminationTermCfg(func=_m30d_calf_hip if M30_DIAG else _c1_calf_hip)
'''
reps = [("def arm21d2_env_cfg(play=False):\n", FUNCS), (BLOCK_OLD, BLOCK_NEW)]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
