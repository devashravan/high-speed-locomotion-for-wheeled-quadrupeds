#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
mkdir -p m34bc
python patch_m29.py m28src/joint_bc.py m34bc/joint_bc_m29.py
python patch_m32.py m34bc/joint_bc_m29.py m34bc/joint_bc.py
python check_syntax.py m34bc/joint_bc.py
grep -n "wmin9" m34bc/joint_bc.py | head
