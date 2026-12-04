#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
mkdir -p m31src
python patch_m31.py m30src/phase4_arm21s_env_cfg.py m31src/phase4_arm21s_env_cfg.py
python check_syntax.py m31src/phase4_arm21s_env_cfg.py
grep -n "_twist(env)\|def _twist" m30src/phase4_arm21s_env_cfg.py | head -3
