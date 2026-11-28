#!/usr/bin/env bash
cd $HOME/claude_stab
echo "--- terrain level read-outs in b3a.log (last)"
grep -a "terrain_levels\|Curriculum/terrain\|level\b\|_row\|rows" b3a.log | tail -15
echo "--- generator"
export PYTHONPATH=$PWD XT_STAGE=5 XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 PYTHONDONTWRITEBYTECODE=1
~/venvs/dhav/bin/python - <<'EOF' 2>&1 | grep -v Warning | tail -40
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import arm21b1c_env_cfg
cfg = arm21b1c_env_cfg()
g = cfg.scene.terrain.terrain_generator
print("rows", g.num_rows, "cols", g.num_cols, "curriculum", g.curriculum, "size", g.size)
for k, s in g.sub_terrains.items():
    d = {a: getattr(s, a) for a in dir(s) if not a.startswith("_") and ("range" in a or a in ("proportion",))}
    print(k, type(s).__name__, d)
print("max_init_terrain_level", getattr(cfg.scene.terrain, "max_init_terrain_level", None))
c = cfg.curriculum.get("terrain_levels")
print("terrain_levels curriculum", c.func if c else None, c.params if c else None)
tw = cfg.commands["twist"]
print("terrain_speed_caps", getattr(tw, "terrain_speed_caps", None))
EOF
