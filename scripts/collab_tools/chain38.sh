#!/usr/bin/env bash
# Local chain (29 Nov, NO training). Every s3b checkpoint and every blend sits at pitch -2.2 (limit 2.1); the flat
# wheel distance comes back only with s3a's front shortening (blend 1: 287.2 / 204.1 at 6.129 / 6.147).
# Wrapper probes, 12 seeds, for a teacher that has speed + pitch + wheel distance at once:
#  on p2 @2160 (R = rear fold 0.12):                                              -> tools/ps_p8.txt, p8_dash.txt
#    f R + fc -.025 (= b4, reference)   a R + fc -.025 + rc .02   b R + fc -.025 + rc .01
#    c R + fc -.02 + rc .02             d R + fc -.025 + rc .03
#  on blend 1 (0.5 s3b_2260 + 0.5 s3a_2240) and on s3b_2260, offsets only:        -> tools/ps_p9.txt, ps_p10.txt
#    g rc .01   h rc .02   i rc .02 + fc -.0125
# Starts after chain37 (marker tools/egj_s3t.txt).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f egj_s3t.txt ] && break; sleep 20; done
sleep 30; waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"; O="kff=0,kfr=0,gate=5:6,wg=30:36"
V="f@$R,fc=-0.025 a@$R,fc=-0.025,rc=0.02 b@$R,fc=-0.025,rc=0.01 c@$R,fc=-0.02,rc=0.02 d@$R,fc=-0.025,rc=0.03"
W="g@$O,rc=0.01 h@$O,rc=0.02 i@$O,rc=0.02,fc=-0.0125"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh p8 $V; XT_PS_BASE=pkg_s3t_1_c70 bash tools/psearch.sh p9 $W; XT_PS_BASE=pkg_s3b_2260_c70 bash tools/psearch.sh p10 $W\"" || exit 1
sleep 45; waitfree
for n in p8 p9 p10; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  python ps_table.py ps_$n.txt | tee ${n}_dash.txt
done
echo CHAIN38_DONE
