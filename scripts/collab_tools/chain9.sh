#!/usr/bin/env bash
# Local chain (28 Nov night, NO training; plan clause S1, second half). Obstacle group (18 cases) x noise seeds 0 1 2
# for the three best teachers on p2 @2160, first under MIRRORED braking (p2 itself: 8 / 12 / 9, tools/bm_battery.txt),
# then under plateau braking (p2: 18 / 17 / 18).   -> tools/egj_tm.txt (mirrored), tools/egj_tp.txt (plateau)
#   g90k5 = guard, front cap 0.9, pgk 0.05      g50 = guard, front cap 0.5      g70 = guard, front cap 0.7
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py || exit 1
waitfree
scp -q $K mars_mkt.sh mars_egj.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_mkt.sh tools/mkt.sh && mv tools/mars_egj.sh tools/egj.sh && bash tools/mkt.sh tg90k5 pkg_p2_2160_c70 'pgf=0.9,pgk=0.05' && bash tools/mkt.sh tg50 pkg_p2_2160_c70 'pgf=0.5' && bash tools/mkt.sh tg70 pkg_p2_2160_c70 'pgf=0.7'" | tail -3
P="g90k5=pkg_ps_tg90k5 g50=pkg_ps_tg50 g70=pkg_ps_tg70"
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=mirror bash tools/egj.sh tm $P; XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh tp $P\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/egj_tm.txt" > egj_tm.txt 2>&1
bash mars_cmd.sh "cat claude_stab/speed/egj_tp.txt" > egj_tp.txt 2>&1
echo "MIRRORED"; grep -a "measured\|fails:" egj_tm.txt | cut -c1-200
echo "PLATEAU"; grep -a "measured\|fails:" egj_tp.txt | cut -c1-200
echo CHAIN9_DONE
