#!/usr/bin/env bash
# Local: download two Objective D checkpoints from Mars and zip each as a package like runs/b1d_1076_c70.zip
# (model_<N>_jit.pt, model_<N>.pt, params/ = 1076's deploy files with the 7.0 limit, README.txt).
set -u
REPO="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
PY="$REPO/.venv/Scripts/python.exe"
L=mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed
S="scp -q -i $HOME/.ssh/mars_claude -o BatchMode=yes"
mk() {  # <name> <run dir> <ckpt> <readme text>
  local D="$REPO/runs/$1"
  mkdir -p "$D" && rm -rf "$D/params" && cp -r "$REPO/runs/b1d_1076_c70/params" "$D/" || return 1
  $S "$L/$2/model_$3.pt" "$L/$2/model_$3_jit.pt" "$D/" || return 1
  printf '%s\n' "$4" > "$D/README.txt"
  ( cd "$D" && md5sum model_$3_jit.pt model_$3.pt >> README.txt )
  ( cd "$REPO/runs" && rm -f "$1.zip" && "$PY" -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', '.', sys.argv[1])" "$1" )
  ls -la "$REPO/runs/$1.zip" | awk '{print $5, $NF}'
}
mk d2f_1399_c70 2026-11-27_23-23-52_d2f 1399 "d2f @1399 (28 Nov 2026) - latest Objective D checkpoint: knee-stop + tuck fix on top of b1d_1076. Same 360 -> 16 contract, params = 1076's (limit 7.0), kp / kd unchanged. Evaluate model_1399_jit.pt.
Measured vs b1d_1076 (team evaluator, measured leg curve, noise on): peak 6.151 vs 6.146 (12 seeds); rear knee past its straight stop at a 4 m/s command 0 % of the time vs 47 %; front wheels vs hip at commands 3 / 4 / 5: +32 / 0 / -45 mm vs -156 / -156 / -134; launch dip at command 4: 3.6 vs 9.3 deg; yaw reached at 1 / 2 / 4 m/s: 91 / 76 / 84 % vs 73 / 57 / 72; battery /93 on noise seeds 0 / 1 / 2: 86 / 87 / 84 vs 86 / 85 / 87.
KNOWN PROBLEM: it FALLS FORWARD when the command jumps from a ~6 m/s sprint straight into reverse (battery B:random_cmds scenario 2, 2 of 3 noise seeds); 1076 survives that jump with 10-18 deg of pitch. Also slower at commands 3-4 (3.0 -> 2.81, 4.0 -> 3.59; 1076 3.08 / 3.90). Not an accepted base yet; a fix run (d2g) is in progress."
mk d2b_1240_c70 2026-11-27_21-42-19_d2b 1240 "d2b @1240 (27 Nov 2026) - Objective D checkpoint WITHOUT the knee / tuck fix but with no known fall: better turning and mid-speed tracking than b1d_1076. Same contract, params = 1076's (limit 7.0), kp / kd unchanged. Evaluate model_1240_jit.pt.
Measured vs b1d_1076: peak 6.155 vs 6.146 (9 of 12 seeds >= 6.15 vs 5); yaw reached at 0.5 / 1 / 2 / 4 m/s: 98 / 93 / 85 / 78 % vs 91 / 73 / 57 / 72; command 5.0 -> 4.95 vs 4.63; command 1.0 -> 0.85 vs 0.79; survives the sprint -> reverse jump on 3 of 3 seeds.
Known gaps: overshoot at 20-30 ms action delay larger than 1076 (+0.2 to +0.7 m/s at commands 1.5-3.5); obstacle wheel-centre gap lowest of 54 noisy runs 166.2 mm vs 179.1; rear knee past its stop ~41 % of the time at a 4 m/s command (as 1076); its battery (86/93) was run without sensor noise."
