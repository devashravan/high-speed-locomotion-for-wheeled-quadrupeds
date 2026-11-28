#!/usr/bin/env bash
# Copy the CleanScratch-1 code and tests from the laptop worktree to Mars (~/claude_stab). Usage: cs_sync.sh
set -euo pipefail
SRC="/d/inter iit/own-fast"
KEY="$HOME/.ssh/mars_claude"
DST="mars@10.61.0.192:claude_stab"
D=xterra_loco/mjlab/tasks/velocity/config/dhav1w
cd "$SRC"
scp -q -i "$KEY" -o BatchMode=yes "$D/clean_scratch_env_cfg.py" "$D/__init__.py" "$D/rl_cfg.py" "$DST/$D/"
scp -q -i "$KEY" -o BatchMode=yes xterra_loco/mjlab/rl/estimator.py "$DST/xterra_loco/mjlab/rl/"
scp -q -i "$KEY" -o BatchMode=yes xterra_loco/mjlab/terrains/potholes.py "$DST/xterra_loco/mjlab/terrains/"
scp -q -i "$KEY" -o BatchMode=yes tests/test_cleanscratch_unit.py "$DST/tests/"
echo synced
