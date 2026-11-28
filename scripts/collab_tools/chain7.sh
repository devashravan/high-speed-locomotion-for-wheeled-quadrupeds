#!/usr/bin/env bash
# Local chain (28 Nov night, NO training). The 12-seed delayed collision counts are too noisy to rank teachers
# (r90 with front cap 1.1 / 1.0 / 0.9 gave 1 / 3 / 5 of 12). So: 36 seeds per delay, MIRRORED braking, p2 @2160 with
#   id                    f90 / f80 = static front lead cap 0.9 / 0.8
#   g90 / g70 / g50       = Codex 176's predictive same-side guard, front lead cap 0.9 / 0.7 / 0.5 while the wheels close
#   g70r90                = guard on both axles (front 0.7, rear 0.9)
#   g70w                  = front 0.7 with a wider trigger (starts at 0.60 m predicted distance)
#  -> tools/ps_kc3.txt, kc3_dash.txt   (peak, gap and fell / self / body are now over 36 seeds)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 480); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
V="id@ f90@fkc=0.9 f80@fkc=0.8 g90@pgf=0.9 g70@pgf=0.7 g50@pgf=0.5 g70r90@pgf=0.7,pgr=0.9 g70w@pgf=0.7,pgd=0.6"
python -m py_compile pwrap.py ps_table.py || exit 1          # d1_meas.py needs Mars's newer Python: compiled there
waitfree
scp -q $K mars_psearch.sh pwrap.py d1_meas.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && ~/venvs/dhav/bin/python -m py_compile tools/d1_meas.py && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_D1_NSEED=36 XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh kc3 $V\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_kc3.txt" > ps_kc3.txt 2>&1
echo "MIRRORED, 36 seeds"; python ps_table.py ps_kc3.txt | tee kc3_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_kc3.txt | head -3
echo CHAIN7_DONE
