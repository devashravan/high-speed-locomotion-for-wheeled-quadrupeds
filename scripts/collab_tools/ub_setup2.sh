#!/usr/bin/env bash
# New machine step 2: the Mars environment's exact package list -> collab/tools/mars_freeze.txt (no install yet).
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh '~/venvs/dhav/bin/pip freeze 2>/dev/null' > mars_freeze.txt
wc -l mars_freeze.txt
grep -n " @ \|^-e\|git+" mars_freeze.txt
grep -i "^nvidia\|^torch\|^triton\|^warp\|^mujoco\|^mjlab\|^rsl" mars_freeze.txt
