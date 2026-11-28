#!/usr/bin/env bash
# Local: (1) full Objective D screen of d2c @1270 and @1299, then (2) the paired obstacle wheel-gap check (battery
# group E, noise seeds 0-2) for b1d_1076, d2b @1240 and d2c @1270. One after the other (never two evaluator batches).
cd "D:/inter iit/collab/tools"
bash d5_full.sh d2c 1270 1299
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d8_egap.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh 'cd claude_stab; C=$PWD/ckpt; tmux has-session -t =claude_d8 2>/dev/null && { echo "claude_d8 exists"; exit 1; }; for p in pkg_b1d_1076_c70 pkg_2026-11-27_21-42-19_d2b_1240_c70 pkg_2026-11-27_22-30-47_d2c_1270_c70; do [ -f $C/$p/model_jit.pt ] || { echo "missing $p"; exit 1; }; done; tmux new-session -d -s claude_d8 -c $PWD "bash tools/d8_egap.sh b1d_1076=$C/pkg_b1d_1076_c70/model_jit.pt d2b_1240=$C/pkg_2026-11-27_21-42-19_d2b_1240_c70/model_jit.pt d2c_1270=$C/pkg_2026-11-27_22-30-47_d2c_1270_c70/model_jit.pt" && echo "Started claude_d8"' || exit 1
for i in $(seq 1 120); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d8 2>/dev/null' || break
  sleep 30
done
bash mars_cmd.sh 'cat claude_stab/speed/d8_egap.txt' > d8_egap.txt 2>&1
grep -v "^GAP" d8_egap.txt
