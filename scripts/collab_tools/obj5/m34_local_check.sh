#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
mkdir -p m34src
python patch_m34.py m31src/phase4_arm21s_env_cfg.py m34src/phase4_arm21s_env_cfg.py
python check_syntax.py m34src/phase4_arm21s_env_cfg.py
grep -n "preserve_order=True)\[0\]" m34src/phase4_arm21s_env_cfg.py | head -3
