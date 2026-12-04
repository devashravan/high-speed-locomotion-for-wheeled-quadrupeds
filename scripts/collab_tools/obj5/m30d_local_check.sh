#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
mkdir -p m30dsrc
python patch_m30d.py m30src/phase4_arm21s_env_cfg.py m30dsrc/phase4_arm21s_env_cfg.py
python check_syntax.py m30dsrc/phase4_arm21s_env_cfg.py
