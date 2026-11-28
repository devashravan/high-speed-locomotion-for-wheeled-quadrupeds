#!/usr/bin/env bash
# Local: run the noisy battery x3 + obstacle gap (tools/d12_noisy.sh) for several packages one after another on Mars
# in tmux claude_d12. Usage: gate_chain.sh start <label>=<package dir> [...] | status <label> [...] | fetch <label> [...]
cd "D:/inter iit/collab/tools"
M=${1:?mode}; shift
case "$M" in
start)
  CMD=""; for V in "$@"; do L=${V%%=*}; P=${V#*=}; CMD="$CMD bash tools/d12_noisy.sh $L \$PWD/ckpt/$P/model_jit.pt > speed/d12_$L.log 2>&1;"; done
  bash mars_cmd.sh "cd claude_stab; tmux has-session -t =claude_d12 2>/dev/null && { echo 'claude_d12 busy'; exit 1; }; for V in $*; do P=\${V#*=}; [ -f ckpt/\$P/model_jit.pt ] || { echo \"missing \$P\"; exit 1; }; done; tmux new-session -d -s claude_d12 -c \$PWD \"$CMD\" && echo started" ;;
status)
  for L in "$@"; do bash mars_cmd.sh "cd claude_stab; grep -a '/93\|D12_' speed/d12_$L.txt 2>/dev/null | tail -4 | cut -c1-150"; done
  bash mars_cmd.sh "tmux has-session -t =claude_d12 2>/dev/null && echo RUNNING || echo IDLE" ;;
fetch)
  for L in "$@"; do bash mars_cmd.sh "cat claude_stab/speed/d12_$L.txt" > d12_$L.txt 2>&1; echo "== $L"; grep -a "/93\|fails:\|selfcol\|over all\|D12_FAIL" d12_$L.txt | cut -c1-200; done ;;
esac
