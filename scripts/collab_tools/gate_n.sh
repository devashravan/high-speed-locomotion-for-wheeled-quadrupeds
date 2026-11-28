#!/usr/bin/env bash
# Local: judges' battery (/93) with observation noise at noise seeds 0 / 1 / 2 + obstacle wheel gap (54 noisy runs) for
# one package on Mars, in tmux claude_d12 (tools/d12_noisy.sh; base d2g @1528: 87 / 85 / 85, obstacle gap min 169.1).
# Usage: gate_n.sh start <label> <package dir under ckpt> | status <label> | fetch <label>
cd "D:/inter iit/collab/tools"
M=${1:?mode}; L=${2:?label}
case "$M" in
start)
  P=${3:?package}
  bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_d12 2>/dev/null && { echo 'claude_d12 busy'; exit 1; }; [ -f ckpt/$P/model_jit.pt ] || { echo 'missing package'; exit 1; }; ls ckpt/$P/params | head -3; tmux new-session -d -s claude_d12 -c \$PWD \"bash tools/d12_noisy.sh $L \$PWD/ckpt/$P/model_jit.pt > speed/d12_$L.log 2>&1\" && echo started" ;;
status)
  bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_d12 2>/dev/null && echo RUNNING || echo IDLE; grep -a '^===\|/93\|D12' speed/d12_$L.txt 2>/dev/null | tail -8 | cut -c1-200" ;;
fetch)
  bash mars_cmd.sh "cat claude_stab/speed/d12_$L.txt" > d12_$L.txt 2>&1; grep -a "/93\|D12_\|min\|GAP\|below" d12_$L.txt | cut -c1-220 ;;
esac
