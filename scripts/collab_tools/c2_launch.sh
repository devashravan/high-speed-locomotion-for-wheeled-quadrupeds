#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh patch_objc1.py patch_objc2.py c2_go.sh c2_watch.sh ow_sum.py b1_run.sh > /dev/null
bash mars_cmd.sh 'cd claude_stab; hostname; rm -f $HOME/GPU; [ -f c2a.log ] && mv c2a.log c2a_ub_cut.log; bash tools/c2_go.sh 2>&1 | grep -v "already patched"; sleep 100; grep -a -A30 Traceback c2a.log | head -40; grep -a "ObjC2\|FrontShiftBCPPO\|restored\|WARN\] terrain" c2a.log | head -8; grep -a "Learning iteration\|c2_gate_frac\|c2_la_check\|c2_shift_learned\|Iteration time\|ETA" c2a.log | tail -8; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; df -h / | tail -1'
