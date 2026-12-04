#!/usr/bin/env bash
# Laptop: upload the m27 patch + setup to Mars and run the smoke there; print the m27 stats.
cd "/d/inter iit/collab/obj5"
sed -i 's/\r$//' m27_setup.sh
md5sum m27src/*.py
scp -q -i ~/.ssh/mars_claude patch_m27.py m27_setup.sh mars@10.61.0.192:claude_stab/obj5/
ssh -i ~/.ssh/mars_claude mars@10.61.0.192 'cd ~/claude_stab/obj5 && timeout 1100 bash m27_setup.sh smoke' 2>&1 | grep -v "^[<>]" | grep -v "^---" | tail -40
