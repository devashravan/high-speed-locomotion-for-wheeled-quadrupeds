#!/usr/bin/env bash
# the team lead 27 Nov: "choose the absolute best model of all these checkpoints, give battery score of that model too".
# Full gate (wheel gap, posture, launch, tracking, turn, transitions, battery seed 0) on a1e_919 then a1d_820, one after
# the other (10 parallel evals each, nothing else running). -> speed/gate_final_<label>.txt, speed/best_pick.txt
cd $HOME/claude_stab; C=$PWD/ckpt
: > speed/best_pick.txt
for L in a1e_919 a1d_820; do
  NS=0 bash tools/gate_final.sh ${L}_c70 $C/pkg_${L}_c70/model_jit.pt
  echo "$L gate done $(date +%H:%M) free $(df -h / | tail -1 | awk '{print $4}')" >> speed/best_pick.txt
done
echo BEST_PICK_DONE >> speed/best_pick.txt
