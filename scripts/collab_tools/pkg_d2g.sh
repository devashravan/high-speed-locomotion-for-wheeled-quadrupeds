#!/usr/bin/env bash
# Local: download d2g @1528 from Mars and zip it as a package (model_1528_jit.pt, model_1528.pt, params/ = 1076's
# deploy files with the 7.0 limit, README.txt), like runs/b1d_1076_c70.zip.
set -u
REPO="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
PY="$REPO/.venv/Scripts/python.exe"
N=d2g_1528_c70; D="$REPO/runs/$N"
R=$(ssh -i ~/.ssh/mars_claude -o BatchMode=yes mars@10.61.0.192 'basename $(ls -d claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_d2g | tail -1)')
[ -n "$R" ] || { echo "run dir not found"; exit 1; }
mkdir -p "$D" && rm -rf "$D/params" && cp -r "$REPO/runs/b1d_1076_c70/params" "$D/" || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes "mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/$R/model_1528.pt" "mars@10.61.0.192:claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/$R/model_1528_jit.pt" "$D/" || exit 1
cat > "$D/README.txt" <<'EOF'
d2g @1528 (28 Nov 2026) - Objective D result: b1d_1076 + turning, knee-stop and tuck fixes. Same 360 -> 16 contract,
params = 1076's (limit 7.0), kp / kd unchanged. Evaluate model_1528_jit.pt.
Measured vs b1d_1076 (team evaluator, measured leg curve, sensor noise on):
  peak 0 / 30 ms delay             6.148 / 6.171   (1076 6.146 / 6.176)
  battery /93, noise seeds 0-2     87 / 85 / 85    (1076 86 / 85 / 87); random commands 11/11, pushes 23/23
  flat wheel gap 0 / 30 ms         262.0 / 187.1 mm (1076 256.0 / 184.5)
  rear knee past its straight stop at commands 4 / 5   0 % / 0 % of the time (1076 47 % / 29 %)
  front wheels vs hip at commands 3 / 4 / 5            +61 / -13 / -48 mm (1076 -156 / -156 / -134)
  launch nose dip at command 4     4.0 deg (1076 9.3)
  yaw reached, turning at 1 / 2 / 4 m/s                86 / 64 / 68 % (1076 73 / 57 / 72)
  sprint straight into reverse, falls of 24            0 (1076 4)
Known gaps (deferred, see D:\inter iit\collab\LEFT_FOR_LATER.md):
  slower at commands 3.5 / 4.0 / 4.5 with no delay: 3.13 / 3.35 / 4.02 m/s (1076 3.52 / 3.90 / 4.21) - speed is the next phase
  obstacle wheel-centre gap, lowest of 54 noisy runs 169.1 mm (1076 179.1)
  below 1 m/s and reverse as 1076 (1.0 -> 0.77, 0.5 -> 0.22, -1 -> -0.38); sideways commands not improved
  rear knee still past the stop 8 % of the time in the full sprint; 10 kg payload on bars / uneven not addressed (Objective C parked)
EOF
( cd "$D" && md5sum model_1528_jit.pt model_1528.pt >> README.txt )
( cd "$REPO/runs" && rm -f "$N.zip" && "$PY" -c "import shutil,sys; shutil.make_archive(sys.argv[1], 'zip', '.', sys.argv[1])" "$N" )
ls -la "$REPO/runs/$N.zip" | awk '{print $5, $NF}'
