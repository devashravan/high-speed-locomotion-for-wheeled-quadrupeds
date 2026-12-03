"""m18v (3 Dec): (1) slope tiles pinned to fixed levels, (2) weaker copy pull on slope climbing rows.
Both off by default.
  XT_D2_SLOPE_PIN="lo,hi"  at every reset, robots on the slope column get a uniformly drawn terrain level in [lo, hi]
                           (the curriculum cannot move them); with XT_D2_SLOPE_RANGE 0.25,0.47 levels 0..19 = 14..25 deg
  XT_D2_SLOPE_BCW=w        copy weight multiplier on rows that climb: nose-up incline (minus projected gravity x of the
                           newest frame) above XT_D2_SLOPE_BC_SIN (default 0.17, ~10 deg) and forward command > 2.5
"""
import sys

env_src, env_dst, bc_src, bc_dst = sys.argv[1:5]
s = open(env_src, encoding="utf-8").read()
reps = [
    ('D2_SLOPE_LINE = os.environ.get("XT_D2_SLOPE_LINE", "0") == "1"\n',
     'D2_SLOPE_LINE = os.environ.get("XT_D2_SLOPE_LINE", "0") == "1"\n'
     'D2_SLOPE_PIN = tuple(int(v) for v in os.environ.get("XT_D2_SLOPE_PIN", "").split(",") if v)\n'),
    ('''        if D2_SLOPE_WHEAD > 0.0:
            cfg.rewards["d2_slope_head"] = RewardTermCfg(func=_d2_slope_head, weight=-D2_SLOPE_WHEAD)
''',
     '''        if D2_SLOPE_WHEAD > 0.0:
            cfg.rewards["d2_slope_head"] = RewardTermCfg(func=_d2_slope_head, weight=-D2_SLOPE_WHEAD)
        if D2_SLOPE_PIN:
            cfg.curriculum["d2_slope_pin"] = CurriculumTermCfg(func=_d2_slope_pin)
'''),
    ('''def _d2_slope_head(env):''',
     '''def _d2_slope_pin(env, env_ids):
    """m18v: robots on the slope column get a fixed-distribution terrain level at reset (runs after terrain_levels)."""
    names = tuple(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    terr = env.scene.terrain
    if D2_SLOPE_NAME not in names or env_ids is None or len(env_ids) == 0:
        return {}
    ids = env_ids if torch.is_tensor(env_ids) else torch.as_tensor(env_ids, device=env.device)
    ids = ids.to(env.device, dtype=torch.long)
    on = ids[terr.terrain_types[ids] == names.index(D2_SLOPE_NAME)]
    if on.numel():
        lo, hi = D2_SLOPE_PIN
        hi = min(hi, terr.terrain_origins.shape[0] - 1)
        lv = torch.randint(lo, hi + 1, (on.numel(),), device=env.device)
        terr.terrain_levels[on] = lv.to(terr.terrain_levels.dtype)
        terr.env_origins[on] = terr.terrain_origins[terr.terrain_levels[on], terr.terrain_types[on]]
    return {"pinned_now": float(on.numel())}


def _d2_slope_head(env):'''),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(env_dst, "w", encoding="utf-8", newline="\n").write(s)

s = open(bc_src, encoding="utf-8").read()
a = '''            for col, d in cols:
                tgt[:, col] = tgt[:, col] + og * (d / 0.25)
        return w, tgt, sets
'''
b = '''            for col, d in cols:
                tgt[:, col] = tgt[:, col] + og * (d / 0.25)
        bcw = float(os.environ.get("XT_D2_SLOPE_BCW", "1.0"))
        if bcw != 1.0:                            # m18v: weaker copy pull on climbing rows, PPO decides more there
            hs = a.shape[-1] // ONE_STEP_WIDTH
            inc = -a[:, 6 * hs + 3 * (hs - 1)]
            climb = (inc > float(os.environ.get("XT_D2_SLOPE_BC_SIN", "0.17"))) & (a[:, 3 * (hs - 1)] > 2.5)
            w = torch.where(climb, w * bcw, w)
            sets = dict(sets)
            sets["slope_climb"] = climb
        return w, tgt, sets
'''
assert s.count(a) == 1, "bc anchor"
s = s.replace(a, b)
open(bc_dst, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
