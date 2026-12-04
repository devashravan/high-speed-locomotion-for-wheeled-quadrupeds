#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
mkdir -p m32src
python patch_m32.py m29src/joint_bc.py m32src/joint_bc.py
python check_syntax.py m32src/joint_bc.py
grep -n "WHEELS =\|^WHEELS\|ONE_STEP_WIDTH =" m29src/joint_bc.py | head -3
grep -n "sets\[\"pteach\"\]\|\"turn\"" m29src/joint_bc.py | head -5
