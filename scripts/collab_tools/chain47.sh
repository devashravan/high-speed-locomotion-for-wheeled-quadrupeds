#!/usr/bin/env bash
# Local chain (29 Nov, NO training). After the obstacle screen of s3d (marker tools/egj_s3e.txt):
#  1. the 10 cm step: forensics, 12 seeds, top command (several models lose all three step cases of one noise seed to
#     a front-rear wheel contact): p2, s3b @2260, s3d @2310                      -> tools/s4_step.txt
#  2. the rest of the full gate of the fast checkpoint s3b @2260 (battery already read: 87 / 85 / 86, obstacle wheel
#     distance 176.0): turning at 1 / 2 / 4 and braking 2-5.5 against p2          -> tools/s3g_ym_b60.txt, s3g_brake_b60.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 900); do [ -f egj_s3e.txt ] && break; sleep 20; done
sleep 30; waitfree
# 0. (added) the team lead: "this phase has so many high speed checkpoints, instead of rejecting why dont we improve on them".
#    The older fast policies of this phase, on TODAY's dash screen (12 seeds, 0 / 30 ms, same evaluator, same table):
#    Robust3 clone @718 (raw), the clone with the 40 rad/s wheel wrapper, a1e @919, b1d @1076
#                                                        -> tools/ps_o1.txt .. ps_o4.txt, old_dash.txt
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=pkg_clone718_gm bash tools/psearch.sh o1 clone718@gate=5:6; XT_PS_BASE=pkg_clone_w40 bash tools/psearch.sh o2 clonew40@gate=5:6; XT_PS_BASE=pkg_a1e_919_c70 bash tools/psearch.sh o3 a1e919@gate=5:6; XT_PS_BASE=pkg_b1d_1076_c70 bash tools/psearch.sh o4 b1d1076@gate=5:6\"" || exit 1
sleep 45; waitfree
: > old_dash.txt
for n in o1 o2 o3 o4; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  python ps_table.py ps_$n.txt | tail -1 | tee -a old_dash.txt
  grep -a "Traceback\|Error" ps_$n.txt | head -2
done
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain step --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && rm -rf speed/s4_o && tmux new-session -d -s claude_s4 \"export XT_LEG_BRAKE=plateau; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o p2_step=\\\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt b60_step=\\\$PWD/ckpt/pkg_s3b_2260_c70/model_jit.pt d10_step=\\\$PWD/ckpt/pkg_s3d_2310_c70/model_jit.pt > speed/s4_step.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_step.txt" > s4_step.txt 2>&1
grep -a "^== \|seed \|rror" s4_step.txt | cut -c1-230 | head -30
waitfree
L=s3b_2260; P=pkg_s3b_2260_c70
bash y_mid.sh s3g p2_2160=pkg_p2_2160_c70 $L=$P > s3g_ym_b60.txt 2>&1; tail -20 s3g_ym_b60.txt | cut -c1-200
waitfree
bash p3_brake.sh s3 p2_2160=pkg_p2_2160_c70 $L=$P > s3g_brake_b60.txt 2>&1; tail -14 s3g_brake_b60.txt | cut -c1-200
echo CHAIN47_DONE
