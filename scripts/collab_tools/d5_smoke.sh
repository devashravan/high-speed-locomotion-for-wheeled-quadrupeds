#!/usr/bin/env bash
# Local: push the Objective D2 files to Mars, run the 256-env / 13-update smoke (10 warm-up + 3 actor updates), wait,
# fetch the key log lines of the last iteration (D rewards, d2_stats, BC diagnostics).
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objd2.py patch_objd2_alg.txt d5_go.sh d5_watch.sh d1_meas.py d2_delay.py d3_sweep.py posture_audit.py || exit 1
bash mars_cmd.sh 'rm -rf claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; XT_D2_FRAC=1.0 XT_D2_SFRAC=0.25 XT_D2_FRAC_ROUGH=0.25 XT_D2_MIX=0.25,0.20,0.10,0.15,0.20,0.10 XT_D2_W_LIN=1.0 XT_D2_W_TUCKX=2.0 XT_D2_LR=2e-5 bash claude_stab/tools/d5_go.sh smoke' 2>&1 | grep -v "already patched" > d5_smoke.txt
tail -3 d5_smoke.txt
for i in $(seq 1 80); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d5 2>/dev/null' || break
  sleep 15
done
bash mars_cmd.sh 'cd claude_stab; grep -a "TrackBCPPO\|d2smoke exit\|Error\|assert\|restored terrain" d2smoke.log | cut -c1-300 | head -12; grep -a -B2 -A25 "Traceback" d2smoke.log | tail -60 | cut -c1-220; echo "--- last iteration"; awk "/Learning iteration/{buf=\"\"} {buf=buf \"\n\" \$0} END{print buf}" d2smoke.log | grep -a "Learning iteration\|d2_\| d_\|jbc_\|falls/random_rough\|episodes/random_rough\|kl_\|actor_frozen\|symmetry\|track_lin_vel_x:\|track_ang_vel_z:\|directional_progress\|heading_hold\|a20g_track\|joint_pos_limits\|Mean\|mean reward\|fell_over\|b1_contact:\|y_lane\|s_ppo\|sprint_frac\|action std" | cut -c1-110; rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2smoke; df -h / | tail -1' >> d5_smoke.txt 2>&1
grep -c . d5_smoke.txt
