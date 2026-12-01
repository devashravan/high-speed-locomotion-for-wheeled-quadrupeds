#!/usr/bin/env bash
# Local chain (30 Nov, NO training; Codex 192: "bench a capped p2 / s3d fallback now ... prefer 54 of 54 at a lower cap
# over 50 of 54 at a higher one"). The scenario battery takes its "max" forward command from deploy.yaml, so the limit
# written there decides how fast every dash / obstacle / push case runs. Under the FLIPPED braking law:
#  1. packages <base>_c60 / _c55 / _c50 / _c45 = the same policy file, forward limit 6.0 / 5.5 / 5.0 / 4.5
#  2. obstacle group x noise seeds 0 1 2 for each                                   -> egj_cap<tag>.txt
#  3. 12-seed dashes at 0 / 30 ms for each (peak, wheel contacts)                   -> ps_cap<tag><cap>.txt, cap<tag>_dash.txt
# Usage: chain71.sh [base package] [tag] [caps...]     default pkg_s3d_2270_c70 s "60 55 50 45"
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
B=${1:-pkg_s3d_2270_c70}; T=${2:-s}; CAPS=${3:-60 55 50 45}; S=${B%_c70}
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab/ckpt && N=\$(diff pkg_b1d_1076_c70/params/deploy.yaml pkg_b1d_1076_c75/params/deploy.yaml | head -1 | grep -o '^[0-9]*') && echo \"limit line \$N: \$(sed -n \"\${N}p\" $B/params/deploy.yaml)\" && for c in $CAPS; do rm -rf ${S}_c\$c; cp -r $B ${S}_c\$c; v=\$(echo \$c | sed 's/\(.\)\(.\)/\1.\2/'); sed -i \"\${N}s/7\.0/\$v/\" ${S}_c\$c/params/deploy.yaml; echo \"c\$c: \$(sed -n \"\${N}p\" ${S}_c\$c/params/deploy.yaml)\"; done; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'" > cap_build_$T.txt 2>&1
cat cap_build_$T.txt | cut -c1-120
L=""; for c in $CAPS; do grep -q "c$c: .*${c:0:1}\.${c:1:1}" cap_build_$T.txt || { echo "cap package c$c not built"; exit 1; }; L="$L c$c=${S}_c$c"; done
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
PSQ=""; for c in $CAPS; do PSQ="$PSQ XT_PS_BASE=${S}_c$c bash tools/psearch.sh cap$T$c s@gate=5:6;"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_SEEDS='0 1 2' bash tools/egj.sh cap$T $L; $PSQ\"" || { echo "cap batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_cap$T.txt" > egj_cap$T.txt 2>&1
grep -a "measured \|EGJ_" egj_cap$T.txt | cut -c1-80
: > cap${T}_dash.txt
for c in $CAPS; do XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_cap$T$c.txt" > ps_cap$T$c.txt 2>&1; echo "== cap $c" >> cap${T}_dash.txt; grep -a "^delay" ps_cap$T$c.txt | cut -c1-135 >> cap${T}_dash.txt; python ps_table.py ps_cap$T$c.txt | tail -1 >> cap${T}_dash.txt; done
cat cap${T}_dash.txt
echo CHAIN71_DONE
