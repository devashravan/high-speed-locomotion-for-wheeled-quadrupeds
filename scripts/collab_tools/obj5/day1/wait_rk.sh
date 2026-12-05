#!/usr/bin/env bash
# local helper: wait on Mars until the ff04 and m38 risk batteries finish, then print the reports
ssh -T -i ~/.ssh/mars_claude mars@10.61.0.192 bash -s <<'EOF'
cd ~/claude_stab/obj5
for f in rk_m36b_ff04 rk_m38_7296; do
  until grep -q "runs," hw2/$f.out 2>/dev/null; do sleep 30; done
  echo "## $f done $(date +%H:%M)"
done
for f in hw2/rk_*.jsonl; do echo "## $f"; ~/venvs/dhav/bin/python hw2_sweep_new.py report $f 2>&1 | grep -v "^$\|^=="; done
EOF
