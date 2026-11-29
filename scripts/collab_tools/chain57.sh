#!/usr/bin/env bash
# Local chain (29 Nov, NO training). the team lead: "did u test switching back to p2 at obstacles or push etc at high speed?"
# Obstacles: yes (trunk-shake switch, no help). PUSHES: only the built-in switch on the steering command was tested;
# it loses the top-speed side pushes (battery group D: max_left, max_right, max_three). Test other switch-backs on the
# PUSH group (23 cases x noise seeds 0 1 2), wrapper = p2 + command-gated tqwa @750 (plain, no hip change):
#   1 as tested: steering gate full to 0.3, zero at 0.6 (reference)      2 earlier steering switch: full to 0.15, zero at 0.3
#   3 reference + trunk-shake switch L = 6      4 reference + L = 8      5 early steering + L = 8
#   6 later steering switch: full to 0.6, zero at 1.2 (the fast gait keeps going through small corrections)
#  a. push group D x 3 seeds for all six (p2: 23 / 23 / 23; m1 @2340: 18 / 17 / 20)   -> tools/egj_mp.txt
#  b. 12-seed dash screen of 2 and 5 (does the earlier switch flicker under heading hold?)  -> tools/mp_screen.txt
# Starts after chain56 (the battery of m1 @2460).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do grep -qa "over all" night_d12_m1_2460.txt 2>/dev/null && break; sleep 20; done
sleep 20; waitfree
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
P=ckpt/pkg_p2_2160_c70/model_jit.pt; T=ckpt/pkg_tqwa_750_c70/model_jit.pt
M="~/venvs/dhav/bin/python -W ignore tools/mixwrap.py"; C=ckpt/pkg_p2_2160_c70/params
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_mp && mkdir -p \$R && $M $P $T \$R/model_1_jit.pt gate=5:6,st=0.2:0.6 | tail -1 && $M $P $T \$R/model_2_jit.pt gate=5:6,st=0.2:0.3 | tail -1 && $M $P $T \$R/model_3_jit.pt gate=5:6,st=0.2:0.6,qg=6 | tail -1 && $M $P $T \$R/model_4_jit.pt gate=5:6,st=0.2:0.6,qg=8 | tail -1 && $M $P $T \$R/model_5_jit.pt gate=5:6,st=0.2:0.3,qg=8 | tail -1 && $M $P $T \$R/model_6_jit.pt gate=5:6,st=0.4:1.2 | tail -1 && for n in 1 2 3 4 5 6; do mkdir -p ckpt/pkg_mp_\${n}_c70 && cp \$R/model_\${n}_jit.pt ckpt/pkg_mp_\${n}_c70/model_jit.pt && rm -rf ckpt/pkg_mp_\${n}_c70/params && cp -r $C ckpt/pkg_mp_\${n}_c70/; done; ls -d ckpt/pkg_mp_* | tr '\n' ' '; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'" > mp_build.txt 2>&1
grep -q "pkg_mp_6_c70" mp_build.txt || { echo "mix build failed"; tail -4 mp_build.txt | cut -c1-200; exit 1; }
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_GROUP=D XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh mp mp_1=pkg_mp_1_c70 mp_2=pkg_mp_2_c70 mp_3=pkg_mp_3_c70 mp_4=pkg_mp_4_c70 mp_5=pkg_mp_5_c70 mp_6=pkg_mp_6_c70\"" || { echo "push batch not started (disk?)"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_mp.txt" > egj_mp.txt 2>&1
grep -a "measured" egj_mp.txt | cut -c1-70
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh mp 2 5 > /dev/null 2>&1
cat es_mp.txt es_mp_over95.txt > mp_screen_raw.txt 2>/dev/null
python ps_table.py mp_screen_raw.txt | tee mp_screen.txt
echo CHAIN57_DONE
