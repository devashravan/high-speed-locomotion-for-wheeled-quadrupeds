#!/usr/bin/env bash
# Local: judges' battery (/93, noise seed 0) + stance / obstacle wheel gap for one D2 checkpoint on Mars, with the tool
# used for b1d_1076 (tools/gate_final.sh). Usage: d7_gate.sh <run dir name> <ckpt> <label>
cd "D:/inter iit/collab/tools"
RD=${1:?run dir}; M=${2:?ckpt}; LAB=${3:?label}
if [ "${4:-}" != wait ]; then
  bash mars_cmd.sh "cd claude_stab; ls tools/gate_final.sh speed/gate_final_b1d_1076_c70.txt >/dev/null || exit 1; tmux has-session -t =claude_d7 2>/dev/null && { echo 'claude_d7 exists'; exit 1; }; n=\$(pgrep -fc 'eval_scenario_dhav1w[.]py'); [ \"\$n\" -gt 0 ] && { echo \"evaluators running: \$n\"; exit 1; }; P=\$PWD/ckpt/pkg_${RD}_${M}_c70; [ -f \$P/model_jit.pt ] || { echo \"missing \$P\"; exit 1; }; head -30 tools/gate_final.sh | grep -n 'Usage\|NS\|jobs\|^#' | head -12; tmux new-session -d -s claude_d7 -c \$PWD \"NS='${XT_GATE_NS:-0}' bash tools/gate_final.sh $LAB \$P/model_jit.pt > speed/d7_$LAB.log 2>&1\" && echo 'Started claude_d7'" || exit 1
fi
for i in $(seq 1 240); do
  bash mars_cmd.sh 'tmux has-session -t =claude_d7 2>/dev/null' || break
  [ $((i % 10)) -eq 0 ] && bash mars_cmd.sh "pgrep -fc 'eval_scenario_dhav1w[.]py'; tail -2 claude_stab/speed/gate_final_$LAB.txt 2>/dev/null | cut -c1-160"
  sleep 30
done
bash mars_cmd.sh "cd claude_stab; cat speed/gate_final_$LAB.txt; echo; echo '######## reference b1d_1076'; cat speed/gate_final_b1d_1076_c70.txt; tail -5 speed/d7_$LAB.log" > d7_gate_$LAB.txt 2>&1
grep -c . d7_gate_$LAB.txt
