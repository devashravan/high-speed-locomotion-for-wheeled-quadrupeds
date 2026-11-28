#!/usr/bin/env bash
# Read-only: copy the installed training source (task config + mdp + rl) from Mars to D:\inter iit\collab\mars_src_d2.
mkdir -p "D:/inter iit/collab/mars_src_d2" && cd "D:/inter iit/collab/mars_src_d2" || exit 1
ssh -i ~/.ssh/mars_claude -o BatchMode=yes mars@10.61.0.192 'cd claude_stab/xterra_loco/mjlab && tar czf - --exclude=__pycache__ tasks/velocity/config/dhav1w/*.py tasks/velocity/mdp/*.py tasks/velocity/*.py rl/*.py' | tar xzf -
find . -name "*.py" | wc -l; du -sh .
ssh -i ~/.ssh/mars_claude -o BatchMode=yes mars@10.61.0.192 'cd claude_stab; awk "/Learning iteration/{buf=\"\"} {buf=buf \"\n\" \$0} END{print buf}" b1d.log | cut -c1-110' > b1d_last_iter.txt 2>&1
wc -l b1d_last_iter.txt
