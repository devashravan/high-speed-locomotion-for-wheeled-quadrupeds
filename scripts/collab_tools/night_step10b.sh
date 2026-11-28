#!/usr/bin/env bash
# Local chain (after BOTH D screens): paired batteries on fresh noise seeds 3 / 4 / 5 for the lead candidate e6 @2000
# and the base d2g @1528 (Codex 161), one policy at a time, 10 workers. -> tools/d12s_e6_2000.txt, d12s_d2g_1528.txt
# It starts only when the e2 D screen (the second of the two) has written its DONE line, no d5_watch.sh is running and
# the battery slot is free - a battery must never overlap a 16-worker screen (Mars ran out of RAM that way on 27 Nov).
cd "D:/inter iit/collab/tools"
for i in $(seq 1 360); do
  bash mars_cmd.sh 'cd claude_stab; grep -q D5_WATCH_DONE speed/d5_e2_full.txt 2>/dev/null && ! pgrep -f "d5_watch[.]sh" > /dev/null && ! tmux has-session -t =claude_d12 2>/dev/null' && break
  sleep 30
done
bash mars_cmd.sh 'cd claude_stab; C=$PWD/ckpt; tmux new-session -d -s claude_d12 -c $PWD "bash tools/d12_seeds.sh e6_2000 $C/pkg_e6_2000_c70/model_jit.pt \"3 4 5\" > speed/d12s_e6.log 2>&1; bash tools/d12_seeds.sh d2g_1528 $C/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt \"3 4 5\" > speed/d12s_base.log 2>&1" && echo started'
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
for L in e6_2000 d2g_1528; do bash mars_cmd.sh "cat claude_stab/speed/d12s_$L.txt" > d12s_$L.txt 2>&1; echo "== $L"; grep -a "/93\|fails:\|selfcol\|D12" d12s_$L.txt | cut -c1-200; done
