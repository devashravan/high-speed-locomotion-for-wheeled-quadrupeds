#!/usr/bin/env bash
# Local chain (28 Nov night, NO training). Forensics (s4_p2m.txt): in the failing delayed runs under mirrored braking it
# is the FRONT knee that whips (16.5 rad/s, zero torque available past 12.2) and throws the front wheel into the rear
# one. So: knee target LEAD caps on BOTH axles, 12-seed dash on p2 @2160.
#  1. mirrored braking  -> tools/ps_kc2.txt, kc2_dash.txt        2. plateau braking -> tools/ps_kc2p.txt, kc2p_dash.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 360); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
V="id@ r90f110@rkc=0.9,fkc=1.1 r90f100@rkc=0.9,fkc=1.0 r90f90@rkc=0.9,fkc=0.9 r80f110@rkc=0.8,fkc=1.1 r80f100@rkc=0.8,fkc=1.0 r80f90@rkc=0.8,fkc=0.9 f100@fkc=1.0 f90@fkc=0.9"
python -m py_compile pwrap.py ps_table.py || exit 1
waitfree
scp -q $K mars_psearch.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh kc2 $V; XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh kc2p $V\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_kc2.txt" > ps_kc2.txt 2>&1
bash mars_cmd.sh "cat claude_stab/speed/ps_kc2p.txt" > ps_kc2p.txt 2>&1
echo "MIRRORED"; python ps_table.py ps_kc2.txt | tee kc2_dash.txt
echo "PLATEAU"; python ps_table.py ps_kc2p.txt | tee kc2p_dash.txt
echo CHAIN6_DONE
