"""m36 candidate (4 Dec, objective 5): put robots on the admitted mild rows. Applied on top of patch_m35.py's env output.
Why: m35 resumed m34's terrain curriculum (mean level 14.8 of 19), so only ~3 % of robots stand on the admitted mild
rows (random_rough <= 9, obstacles <= 8) and only ~1.5 % of copy rows got the teacher's mild-rough labels (smoke from a
fresh start: 10-20 %). Same mechanism as the slope pin (_d2_slope_pin, m18v): a curriculum term that runs after
terrain_levels at reset.

XT_M36_PIN="name:lo:hi:p,..."   at reset, a robot on column `name` gets, with probability p, a level drawn uniformly from
                               lo..hi (its env origin moves with it); the rest keep the curriculum's level.
                               e.g. "random_rough:0:9:0.5,obstacles:0:8:0.5".
Logged: Curriculum/m36_pin/pinned_now.
Usage: python patch_m36.py <env_src (m35 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m36 (4 Dec): pin a share of robots on the admitted mild rows =====
M36_PIN = tuple((p.split(":")[0], int(p.split(":")[1]), int(p.split(":")[2]), float(p.split(":")[3]))
                for p in os.environ.get("XT_M36_PIN", "").split(",") if p)


def _m36_pin(env, env_ids):
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    terr = env.scene.terrain
    if env_ids is None or len(env_ids) == 0:
        return {}
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device)
    ids = ids.to(env.device, dtype=torch.long)
    n = 0
    for nm, lo, hi, p in M36_PIN:
        if nm not in names:
            continue
        on = ids[terr.terrain_types[ids] == names.index(nm)]
        on = on[torch.rand(on.numel(), device=env.device) < p]
        if on.numel():
            hi2 = min(hi, terr.terrain_origins.shape[0] - 1)
            lv = torch.randint(lo, hi2 + 1, (on.numel(),), device=env.device)
            terr.terrain_levels[on] = lv.to(terr.terrain_levels.dtype)
            terr.env_origins[on] = terr.terrain_origins[terr.terrain_levels[on], terr.terrain_types[on]]
            n += int(on.numel())
    return {"pinned_now": float(n)}


M36_OBS_GAP = tuple(float(v) for v in os.environ.get("XT_M36_OBS_GAP", "").split(",")) if os.environ.get("XT_M36_OBS_GAP") else None
M36_OBS_COLS = tuple(s for s in os.environ.get("XT_M36_OBS_COLS", "obstacles,random_rough").split(",") if s)


def _m36_obs_gap(env):
    """4 Dec (autopilot): same-side front-rear wheel distance floor on ROUGH tiles (the m31 floor only covers flat tiles):
    the m36a blocks10 self-contacts are FL / RL wheel against wheel (laptop replay W33 s25; zero5 minimum gaps 168-179 mm on
    the self-contact runs). Rows: robot on a column in XT_M36_OBS_COLS now (current_tiles), unloaded, command > cxmin.
    Cost = weight x clip((floor - d) / width, 0, 3)^2. XT_M36_OBS_GAP = "floor,width,weight,cxmin"."""
    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _loaded, _twist
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    _, col = _twist(env).current_tiles()
    on = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for nm in M36_OBS_COLS:
        if nm in names:
            on = on | (col == names.index(nm))
    pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)]                # wheel centres, order FL, RL, FR, RR
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    vx = env.command_manager.get_command("twist")[:, 0]
    rows = (env.episode_length_buf > 1) & on & ~_loaded(env) & (vx > M36_OBS_GAP[3])
    cost = ((M36_OBS_GAP[0] - d) / M36_OBS_GAP[1]).clamp(0.0, 3.0).square()
    _d2_stat(env, "m36_obs_gap_below", rows, (d < M36_OBS_GAP[0]).float())
    _d2_stat(env, "m36_obs_gap_d_min", rows, d)
    return torch.where(rows, cost, torch.zeros_like(cost))


def arm21d2_env_cfg(play=False):
'''
REG2_OLD = '''    if M30_W_FLEX > 0.0:
'''
REG2_NEW = '''    if M36_OBS_GAP is not None:
        r["m36_obs_gap"] = RewardTermCfg(func=_m36_obs_gap, weight=-M36_OBS_GAP[2])
        print(f"[INFO] m36: rough-tile wheel-gap floor {M36_OBS_GAP} on {M36_OBS_COLS}", flush=True)
    if M30_W_FLEX > 0.0:
'''
REG_OLD = '''        if D2_SLOPE_PIN:
            cfg.curriculum["d2_slope_pin"] = CurriculumTermCfg(func=_d2_slope_pin)
    return cfg
'''
REG_NEW = '''        if D2_SLOPE_PIN:
            cfg.curriculum["d2_slope_pin"] = CurriculumTermCfg(func=_d2_slope_pin)
    if M36_PIN:
        cfg.curriculum["m36_pin"] = CurriculumTermCfg(func=_m36_pin)
        print(f"[INFO] m36: mild-row pin {M36_PIN}", flush=True)
    return cfg
'''
# XT_M36_REL="name:lo:hi,..." (4 Dec, Codex 256): bit 2 (4) of m35_cls = robot on a RELEASED tile (column name, row in
# lo..hi), unloaded and outside push recovery (same gate as the mild bit); joint_bc (patch_m36b) re-weights those rows.
CLS_OLD = '''    env.extras["m35_cls"] = slope.long() + 2 * mild.long()
'''
CLS_NEW = '''    rel = torch.zeros_like(ok)
    for p36 in os.environ.get("XT_M36_REL", "").split(","):
        if p36:
            nm36, lo36, hi36 = p36.split(":")
            if nm36 in names:
                rel = rel | ((col == names.index(nm36)) & (row >= int(lo36)) & (row <= int(hi36)))
    rel = rel & ok
    env.extras["m35_cls"] = slope.long() + 2 * mild.long() + 4 * rel.long()
    _d2_stat(env, "m36_rel_share", torch.ones_like(ok), rel.float())
'''
reps = [("def arm21d2_env_cfg(play=False):\n", FUNCS), (REG_OLD, REG_NEW), (CLS_OLD, CLS_NEW), (REG2_OLD, REG2_NEW)]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
