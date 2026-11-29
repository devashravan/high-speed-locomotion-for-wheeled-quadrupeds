#!/usr/bin/env bash
# Local (28 Nov night; the team lead: "show me the new torque_study plots according to this new rule"): the team lead's eval
# (collab/evalhs copy on Mars) with the leg BRAKING limit flipped = the motoring curve (XT_LEG_BRAKE=mirror, opt-in
# switch added to evalhs/scripts/_actuator.py by tools/patch_brake.py: both the simulated torque clip and the limit
# envelope drawn in the torque-speed plots use it). p2 @2160 at commands 2-7, flipped and plateau side by side.
#  -> Desktop\torque_study\p2_2160_flipped\ and \p2_2160_plateau\, table tools/p0_over95_p2flip.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K patch_brake.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; ls evalhs/scripts/eval_policy_dhav1w.py evalhs/run_hs.sh >/dev/null || { echo "evalhs missing"; exit 1; }; ~/venvs/dhav/bin/python tools/patch_brake.py evalhs/scripts/_actuator.py && echo "switch lines: $(grep -c "_XT_BRAKE_MIRROR" evalhs/scripts/_actuator.py)" || exit 1; [ "$(df -Pm / | awk "NR==2 {print \$4}")" -ge 600 ] || { echo "disk low"; exit 1; }; tmux has-session -t =claude_hs 2>/dev/null && { echo "claude_hs already running"; exit 1; }; P=$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt; rm -rf speed/hs_measured/p0_p2_2160_flipped speed/hs_measured/p0_p2_2160_plateau; rm -f speed/hs_measured/p0_p2_2160_flipped.log speed/hs_measured/p0_p2_2160_plateau.log; tmux new-session -d -s claude_hs -c $PWD "(XT_LEG_BRAKE=mirror bash evalhs/run_hs.sh p0_p2_2160_flipped $P 2.0 3.0 4.0 5.0 6.0 7.0 & XT_LEG_BRAKE=plateau bash evalhs/run_hs.sh p0_p2_2160_plateau $P 2.0 3.0 4.0 5.0 6.0 7.0 & wait)"; echo started' || exit 1
sleep 60
for i in $(seq 1 240); do bash mars_cmd.sh 'tmux has-session -t =claude_hs 2>/dev/null' || break; sleep 20; done
bash mars_cmd.sh 'cd claude_stab/speed/hs_measured; grep -ac "XT_LEG_BRAKE=mirror" p0_p2_2160_flipped.log p0_p2_2160_plateau.log; tail -n 2 p0_p2_2160_flipped.log | cut -c1-160'
XT_P0_OUT=p0_over95_p2flip.txt bash p0_fetch.sh p0_p2_2160_flipped p0_p2_2160_plateau | tail -6
echo HS_FLIP_DONE
