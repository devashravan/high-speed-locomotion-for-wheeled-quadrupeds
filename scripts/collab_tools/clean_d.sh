#!/usr/bin/env bash
# Local -> Mars (only ~/claude_stab/speed): free disk after the Objective D screens. Removes the raw per-run traces
# (timeseries.npz, logs) of D checkpoints that are NOT current references or candidates; every metrics.json and every
# result .txt stays. Kept with traces: b1d_1076, a1e_919, d2b @1240, d2f @1399 (speed/d1, speed/d2).
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/speed || exit 1; df -h / | tail -1; pgrep -fc "eval_scenario_dhav1w[.]py"; du -sm d1 d2 d1_sweep d1_trans deva_sweep 2>/dev/null | tr "\n" " "; echo; KEEP="b1d_1076 a1e_919 d2b214219_1240 d2f232352_1399"; for root in d1 d2; do for d in $root/*/; do l=$(basename $d); case " $KEEP " in *" $l "*) continue;; esac; find "$d" \( -name "timeseries.npz" -o -name "*.log" \) -type f -delete; done; done; for d in deva_sweep d1_sweep d1_trans s0_sweep y_gate yaw_trans p1 launch_teach; do [ -d $d ] && find $d \( -name "timeseries.npz" -o -name "*.log" -o -name "run.log" \) -type f -delete; done; rm -f deva_sweep_*.log; du -sm d1 d2 deva_sweep 2>/dev/null | tr "\n" " "; echo; df -h / | tail -1'
