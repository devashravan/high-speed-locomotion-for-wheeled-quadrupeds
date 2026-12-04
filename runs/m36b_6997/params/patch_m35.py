"""m35 (4 Dec, objective 5, Codex 254 "narrow 2b"): per-transition terrain class for the copy stage. Applied on top of
patch_m34.py's env output. One switch, off by default:

XT_M35=1             publish extras["m35_cls"] every step (always-False termination term), per robot, from the tile it is
                     ON NOW (the twist command's current_tiles() grid lookup, as _flat_tile; a dash crosses several
                     tiles, so the spawn tile is not used):
                       bit 0 (1) = the slope column (d2_slope),
                       bit 1 (2) = an admitted mild-rough tile: column name and row <= its max row in XT_M35_MILD,
                     both only for an UNLOADED robot outside a push-recovery window (as e_flat_mask); 0 elsewhere
                     (border, other tiles, payload). The copy stage (patch_m35b.py) records it per transition.
XT_M35_MILD="name:row,..."   admitted mild rows, e.g. "random_rough:9,obstacles:8". Measured on the m34 training scene
                     (mars_terrain_probe2.py, whole-tile 0.2 m ray grid): random_rough row r = uniform noise about +-0.25 r cm
                     (row 9: +-2.3 cm, 17 % of cells > 1 cm above); obstacles row r = boxes and pits of +-(2 + 0.5 r) cm
                     (row 8: +-5.0 cm). a15_uneven (the payload course, 6 / 12 / 20 cm bumps) is not admissible.
Logged: d2_stats/m35_slope_share, m35_mild_share, m35_tile_moved (share of robots on a different tile than spawned).
Usage: python patch_m35.py <env_src (m34 output)> <env_dst>"""
import sys

env_src, env_dst = sys.argv[1:3]
s = open(env_src, encoding="utf-8").read()
FUNCS = '''# ===== m35 (4 Dec): per-transition terrain class for the copy stage (Codex 254) =====
M35_ON = os.environ.get("XT_M35", "0") == "1"
M35_MILD = tuple((p.split(":")[0], int(p.split(":")[1])) for p in os.environ.get("XT_M35_MILD", "").split(",") if p)


def _m35_cls_term(env):
    # tile under the robot from the twist command's grid lookup (the same one _flat_tile / e_flat_mask use: the grid is
    # centred on the world origin, tile (r, c) spans fixed squares, -1 off the grid). NOT nearest terrain origin: the a15
    # course puts its origin RUNUP_M before the course start, so origins are not all tile centres (Codex 255).
    from .phase4_arm20g_env_cfg import _loaded, _twist
    terr = env.scene.terrain
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    row, col = _twist(env).current_tiles()
    inside = (row >= 0) & (col >= 0)
    ok = inside & ~_loaded(env)
    if M2_ON:
        ok = ok & ~_m2_rec_mask(env)
    slope = torch.zeros_like(ok)
    if D2_SLOPE_NAME in names:
        slope = ok & (col == names.index(D2_SLOPE_NAME))
    mild = torch.zeros_like(ok)
    for nm, rmax in M35_MILD:
        if nm in names:
            mild = mild | ((col == names.index(nm)) & (row <= rmax))
    mild = mild & ok
    env.extras["m35_cls"] = slope.long() + 2 * mild.long()
    allm = torch.ones_like(ok)
    _d2_stat(env, "m35_slope_share", allm, slope.float())
    _d2_stat(env, "m35_mild_share", allm, mild.float())
    moved = inside & ((row != terr.terrain_levels.long()) | (col != terr.terrain_types.long()))
    _d2_stat(env, "m35_tile_moved", allm, moved.float())
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def arm21d2_env_cfg(play=False):
'''
REG_OLD = '''    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
'''
REG_NEW = '''    if E_FLAT:
        cfg.terminations["e_flat_mask"] = TerminationTermCfg(func=_e_flat_mask_term)
    if M35_ON:
        cfg.terminations["m35_cls"] = TerminationTermCfg(func=_m35_cls_term)
        print(f"[INFO] m35: terrain class record on (slope column {D2_SLOPE_NAME}, mild rows {M35_MILD})", flush=True)
'''
reps = [("def arm21d2_env_cfg(play=False):\n", FUNCS), (REG_OLD, REG_NEW)]
for a, b in reps:
    assert s.count(a) == 1, ("env anchor", a[:60], s.count(a))
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched", env_dst)
