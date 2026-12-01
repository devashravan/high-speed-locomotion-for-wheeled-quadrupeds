#!/usr/bin/env bash
# Local chain (30 Nov, NO training). m2a did not gain stability at top command. A direct lever that needs no training:
# the forward command limit in deploy.yaml (the evaluator's "max" command; 7.0 in every package so far, not a gain or
# an actuator value). The fast gait is fully on from command 6. How do speed and stability trade when "max" is 6.5 or
# 6.0 instead of 7.0?  On m2a @2590:
#  1. packages pkg_m2a_2590_c65 / _c60 = the same policy file, limit 6.5 / 6.0
#  2. dashes, 12 seeds, 0 / 30 ms: plateau -> ps_c65p / ps_c60p ; flipped -> ps_c65f / ps_c60f        (tools/cap_dash.txt)
#  3. obstacle group x seeds 0 1 2: plateau and flipped, both caps                                   (tools/egj_capp.txt, egj_capf.txt)
#  reference at 7.0: plateau 6.505 / 6.446, obstacles 51 of 54; flipped 30 ms contact 12 of 12, obstacles 20 of 54
# Starts after chain63 (marker tools/p17_dash.txt).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f p17_dash.txt ] && break; sleep 20; done
sleep 20; waitfree
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/ckpt && N=$(diff pkg_b1d_1076_c70/params/deploy.yaml pkg_b1d_1076_c75/params/deploy.yaml | head -1 | grep -o "^[0-9]*") && echo "limit line $N: $(sed -n "${N}p" pkg_m2a_2590_c70/params/deploy.yaml)" && for c in 65 60; do rm -rf pkg_m2a_2590_c$c; cp -r pkg_m2a_2590_c70 pkg_m2a_2590_c$c; v=$(echo $c | sed "s/\(.\)\(.\)/\1.\2/"); sed -i "${N}s/7\.0/$v/" pkg_m2a_2590_c$c/params/deploy.yaml; echo "c$c: $(sed -n "${N}p" pkg_m2a_2590_c$c/params/deploy.yaml)"; done; cd ..; find speed -name timeseries.npz -delete; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"' > cap_build.txt 2>&1
cat cap_build.txt | cut -c1-160
grep -q "c60: .*6\.0" cap_build.txt || { echo "cap packages not built"; exit 1; }
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_m2a_2590_c65 bash tools/psearch.sh c65p s@gate=5:6; XT_LEG_BRAKE=plateau XT_PS_BASE=pkg_m2a_2590_c60 bash tools/psearch.sh c60p s@gate=5:6; XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_m2a_2590_c65 bash tools/psearch.sh c65f s@gate=5:6; XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_m2a_2590_c60 bash tools/psearch.sh c60f s@gate=5:6; XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh capp c65=pkg_m2a_2590_c65 c60=pkg_m2a_2590_c60; XT_SEEDS='0 1 2' XT_LEG_BRAKE=mirror bash tools/egj.sh capf c65=pkg_m2a_2590_c65 c60=pkg_m2a_2590_c60\"" || exit 1
sleep 45; waitfree
: > cap_dash.txt
for n in c65p c60p c65f c60f; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  echo "== $n" >> cap_dash.txt; grep -ao "finished.*" ps_$n.txt >> cap_dash.txt; python ps_table.py ps_$n.txt | tail -1 >> cap_dash.txt
done
cat cap_dash.txt | cut -c1-200
for b in capp capf; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_$b.txt" > egj_$b.txt 2>&1
  echo "== $b"; grep -a "measured" egj_$b.txt | cut -c1-70
done
echo CHAIN64_DONE
