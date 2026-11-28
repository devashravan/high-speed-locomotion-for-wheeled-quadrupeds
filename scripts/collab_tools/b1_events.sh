#!/usr/bin/env bash
cd $HOME/claude_stab
export PYTHONPATH=$PWD XT_STAGE=5 XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.5 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 PYTHONDONTWRITEBYTECODE=1
~/venvs/dhav/bin/python - <<'EOF' 2>&1 | grep -v Warning | tail -40
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm21s_env_cfg import arm21b1c_env_cfg
cfg = arm21b1c_env_cfg()
for k, e in cfg.events.items():
    p = {a: b for a, b in (e.params or {}).items() if a not in ("asset_cfg",)}
    f = getattr(e.func, "__name__", str(e.func))
    print(f"{k:24s} {e.mode:8s} {f:32s} {str(p)[:150]}")
EOF
