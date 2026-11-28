#!/usr/bin/env bash
cd $HOME/claude_stab
export PYTHONPATH=$PWD XT_STAGE=5 XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 PYTHONDONTWRITEBYTECODE=1
~/venvs/dhav/bin/python - <<'EOF' 2>&1 | grep -v Warning | tail -40
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import arm21b1_env_cfg
cfg = arm21b1_env_cfg()
c = cfg.scene.entities["robot"].collisions[0]
print("robot collision: contype", c.contype, "conaffinity", c.conaffinity, "condim", c.condim)
print("terminations:", sorted(cfg.terminations.keys()))
for k in ("wheel_clearance_fore_aft", "wheel_clearance", "a20g_min_gap", "a20g_fore_aft", "limb_contact"):
    r = cfg.rewards.get(k)
    if r is not None:
        p = {a: b for a, b in (r.params or {}).items() if a not in ("site_cfg", "asset_cfg")}
        print(k, "weight", r.weight, "params", p)
print("sensors:", [s.name for s in cfg.scene.sensors])
EOF
