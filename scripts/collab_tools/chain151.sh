#!/usr/bin/env bash
# 1 Dec: follow launch run m15l on Mars; when it has ended, package checkpoints 3330 / 3360 / 3390 / last and run the
# development check (mars_l1check.sh -> tools/l1check.sh) on them plus m14 @3289 (paired seeds). No training of its own.
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
scp -q $K mars_l1check.sh mars@10.61.0.192:claude_stab/tools/l1check.sh || { echo "push failed"; exit 1; }
for i in $(seq 1 720); do mc "grep -qa 'PAYLOAD_DONE' claude_stab/payload_l1.log" && break; sleep 30; done
mc "cat claude_stab/payload_l1.log" > payload_l1_run.log
mc "cd claude_stab; grep -a 'm15l exit' m15l.log; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m15l | tail -1); ls \$L | grep _jit | tail -5"
LAST=$(mc "cd claude_stab; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m15l | tail -1); ls \$L/model_*_jit.pt | sed 's/.*model_//;s/_jit.pt//' | sort -n | tail -1")
echo "last checkpoint $LAST"
ARGS=""
for it in 3330 3360 3390 $LAST; do
  mc "cd claude_stab; L=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m15l | tail -1); [ -f \$L/model_${it}_jit.pt ] || exit 7; P=ckpt/pkg_m15l_${it}_c70; mkdir -p \$P && cp \$L/model_${it}_jit.pt \$P/model_jit.pt && rm -rf \$P/params && cp -r ckpt/pkg_m14_3289_c70/params \$P/" && ARGS="$ARGS c$it=pkg_m15l_${it}_c70"
done
echo "check: $ARGS"
mc "cd claude_stab; find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/deva_sweep/egj_*; tmux has-session -t =claude_eg 2>/dev/null && exit 8; tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; bash tools/l1check.sh l1c $ARGS m14=pkg_m14_3289_c70\"" || { echo "check not started"; exit 1; }
for i in $(seq 1 900); do mc "grep -qa 'L1C_DONE\|PS_FAIL\|EGJ_FAIL' claude_stab/speed/ps_l1c.txt" && break; sleep 30; done
for f in ps_l1c egj_l1ce egj_l1cc egj_l1cd; do mc "cat claude_stab/speed/$f.txt" > $f.txt; done
echo CHAIN151_DONE
