#!/usr/bin/env bash
# Local (30 Nov): run m6 = copy a PREBUILT two-stage teacher (tools/pwrap.py on m3's jit, then tools/gov9.py on the result,
# built on Mars by tools/gsearch.sh = collab/tools/mars_gsearch.sh as ckpt/pkg_ps_<label>/model_jit.pt) into m3 @2380 on
# Mars's GPU (tmux claude_tr, through collab/tools/mars_m4.sh). Sibling of collab/tools/mars_m5.sh.
# NOT started without the team lead's go. "smoke" = exactly what mars_m4.sh smoke does (13 updates, 256 envs, run d2smoke,
# then stop); "go" = the same smoke, then the real run if the smoke exits 0 with no traceback (slurm_payload.sh:102-111).
# Differences against mars_m5.sh:
#   - NO teacher build (no pwrap.py / mars_mkt.sh push, no mkt.sh): the package ckpt/pkg_ps_<teacher> must already exist
#     on Mars; its md5 / size / date are printed and the launcher stops if it is missing
#   - XT_S3_TEACHER=<teacher label>  (slurm_payload.sh:67 -> ckpt/pkg_ps_<label>/model_jit.pt)
#   - XT_S3_ITERS default 70 = 10 critic-only + 60 actor updates (the 10 critic-only updates count inside the total, as
#     m5's 310 = 10 + 300); override XT_M6_ITERS
#   - XT_S3_RAMP default 1 (m5's value); override XT_M6_RAMP
#   - checkpoints stay every 10 updates: d5_go.sh:51 passes a literal XT_D2_SAVE=10 AFTER the caller's XT_D2_* variables
#     on the same "env" command line, so no environment value reaches patch_objd2.py:846 (see launcher_notes.md)
# Everything else as m5: start and hold target m3 @2380, labels on every row commanded above 5, lambda 1000, LR 2e-5,
# flipped braking on 75 % of envs (override XT_M6_MIRROR as m5's XT_M5_MIRROR), self-contact ends the episode on every
# tile, shake level 5.
# Usage: mars_m6.sh smoke|go <teacher label> [run name, default m6]
set -u
MODE=${1:-}; TEACHER=${2:-}; RN=${3:-m6}
case "$MODE" in smoke|go) ;; *) echo "Usage: $0 smoke|go <teacher label> [run name, default m6]" >&2; exit 2;; esac
[[ "$TEACHER" =~ ^[A-Za-z0-9_]+$ ]] || { echo "teacher label missing or not [A-Za-z0-9_]+: '$TEACHER'" >&2; exit 2; }
[[ "$RN" =~ ^[A-Za-z0-9_]+$ ]] || { echo "run name not [A-Za-z0-9_]+: '$RN'" >&2; exit 2; }
ITERS=${XT_M6_ITERS:-70}; RAMP=${XT_M6_RAMP:-1}; MIRROR=${XT_M6_MIRROR:-0.75}
IR=${XT_M6_INIT_RUN:-m3}; IC=${XT_M6_INIT_CK:-2380}      # start + hold checkpoint (m7: XT_M6_INIT_RUN=m5 XT_M6_INIT_CK=2420)
[[ "$IR" =~ ^[A-Za-z0-9_]+$ ]] && [[ "$IC" =~ ^[0-9]+$ ]] || { echo "bad start checkpoint $IR @$IC" >&2; exit 2; }
[[ "$ITERS" =~ ^[0-9]+$ ]] && [ "$ITERS" -gt 10 ] || { echo "XT_M6_ITERS must be an integer above 10 (10 are critic-only): '$ITERS'" >&2; exit 2; }
[[ "$RAMP" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "XT_M6_RAMP must be a number: '$RAMP'" >&2; exit 2; }
[[ "$MIRROR" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "XT_M6_MIRROR must be a number: '$MIRROR'" >&2; exit 2; }
[ -n "${XT_M6_SAVE:-}" ] && echo "NOTE: XT_M6_SAVE=$XT_M6_SAVE ignored: d5_go.sh:51 fixes the checkpoint interval at 10"
cd "D:/inter iit/collab/tools" || exit 1

# 1. Read-only checks on Mars (nothing is written or started there).
echo "=== Mars checks (mode $MODE, teacher $TEACHER, run $RN)"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab || exit 9; L=logs/him_rsl_rl/mjlab/dhav1w/highspeed; F=ckpt/pkg_ps_$TEACHER/model_jit.pt; \
[ -f \$F ] || { echo \"M6_FAIL teacher package missing: ~/claude_stab/\$F\"; exit 3; }; \
echo \"teacher \$F  md5 \$(md5sum \$F | cut -c1-32)  size \$(stat -c %s \$F) bytes  modified \$(date -r \$F '+%F %T')\"; \
echo \"teacher params: \$(ls ckpt/pkg_ps_$TEACHER/params 2>/dev/null | tr '\n' ' ')\"; \
I0=\$(ls \$L/*_$IR/model_$IC.pt 2>/dev/null | head -1); [ -n \"\$I0\" ] || { echo 'M6_FAIL start / hold checkpoint missing'; exit 3; }; echo \"start + hold \$I0\"; \
P2=\$(ls \$L/*_p2/model_2160.pt 2>/dev/null | head -1); [ -n \"\$P2\" ] || { echo 'M6_FAIL p2 @2160 missing (slurm_payload.sh:72 requires it)'; exit 3; }; \
[ -f ckpt/pkg_a1e_919_c70/model_jit.pt ] || { echo 'M6_FAIL ckpt/pkg_a1e_919_c70/model_jit.pt missing (d5_go.sh:39-40 requires it)'; exit 3; }; \
ls -d \$L/*_$RN >/dev/null 2>&1 && { echo \"M6_FAIL a run named $RN already exists: \$(ls -d \$L/*_$RN | tr '\n' ' ')\"; exit 3; }; \
tmux has-session -t =claude_tr 2>/dev/null && { echo 'M6_FAIL tmux session claude_tr exists (a payload may still be running)'; exit 3; }; \
pgrep -f 'tools/slurm_payload[.]sh' >/dev/null && { echo 'M6_FAIL a slurm_payload.sh is running (mars_m4.sh would overwrite the .sh it executes)'; exit 3; }; \
FREE=\$(df -Pm / | awk 'NR==2 {print \$4}'); echo \"disk free \$FREE MB\"; [ \"\$FREE\" -ge 700 ] || { echo 'M6_FAIL less than 700 MB free'; exit 3; }; \
pgrep -f 'eval_(scenario|policy)_dhav1w[.]py' >/dev/null && echo 'INFO: an evaluator batch is running now' || echo 'INFO: no evaluator running'; \
echo M6_CHECKS_OK" || { echo "Mars checks failed or Mars unreachable: nothing was started"; exit 1; }

# 2. RUN_ENV (read and pushed by mars_m4.sh:12 and :16 from collab/tools/RUN_ENV, as mars_m5.sh:15 writes it).
cat > RUN_ENV <<EOT
export XT_S3_RUN=$RN XT_S3_TEACHER=$TEACHER XT_S3_INIT_RUN=$IR XT_S3_INIT_CK=$IC XT_S3_ANCHOR_INIT=1
export XT_S3_FLAT=0 XT_S3_PW=1 XT_S3_LAUNCH_W=-1 XT_S3_RAMP=$RAMP XT_S3_MIRROR=$MIRROR XT_S3_TERM_ALL=1
export XT_S3_SHAKE_L=5 XT_S3_ITERS=$ITERS XT_S3_PCX=${XT_M6_PCX:-5} XT_S3_LAT=${XT_M6_LAT:-0} XT_S3_LAT_V=${XT_M6_LAT_V:-0.15,1.0}
export XT_S3_VEC=${XT_M6_VEC:-0} XT_S3_VEC_VX=${XT_M6_VEC_VX:-0.5,6.5} XT_S3_TOP=${XT_M6_TOP:-0} XT_S3_TOP_VX=${XT_M6_TOP_VX:-5.6,7.0}
EOT
echo "=== RUN_ENV written to $PWD/RUN_ENV:"
cat RUN_ENV
echo "=== (10 critic-only + $((ITERS - 10)) actor updates in go mode; smoke always runs 13 updates on 256 envs, d5_go.sh:29)"

# 3. Start on Mars (mars_m4.sh: syntax checks, GPU / training check, SMOKE_ONLY flag, tool + RUN_ENV push, tmux claude_tr).
bash mars_m4.sh $MODE
RC=$?
echo "mars_m4.sh exit $RC"
echo "watch : XT_HOST=mars bash mars_cmd.sh 'tail -30 claude_stab/payload_mars.log'   (ends with PAYLOAD_DONE)"
[ "$MODE" = go ] && echo "        XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; grep -a \" exit [0-9]\" $RN.log; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -c _jit'"
exit $RC
