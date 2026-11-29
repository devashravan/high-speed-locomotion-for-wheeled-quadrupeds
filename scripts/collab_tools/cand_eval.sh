#!/usr/bin/env bash
# Mars CPU: the same suite for every candidate (the team lead 24 Nov: "best model out of everything mine, fastest + stablest").
# Per candidate: standing 100 m at command V (measured law, heading hold, seed 0) + same-side wheel gap from that trace
# (clearance_table.py); the 32-case PS suite (measured law, no heading hold); the 65-case extra seeds (ps_seeds.sh).
# Usage: cand_eval.sh <list file: "name /abs/path/to/policy_jit.pt" per line> [V=6.0] [jobs=6]
# Out: ~/claude_stab/speed/cand/<name>/..., one line per candidate in ~/claude_stab/speed/cand_gate.txt (mirrored to GPT)
set -u
LIST=$1; V=${2:-6.0}; J=${3:-6}
H=$HOME/claude_stab; S=$H/speed/cand; T=$H/tools; PY=$HOME/venvs/dhav/bin/python; G=$H/speed/cand_gate.txt
mkdir -p $S; touch $G
while read -r N P; do
  [ -z "$N" ] && continue; case "$N" in \#*) continue;; esac
  grep -q "^$N " $G && continue
  O=$S/$N; mkdir -p $O
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$P" --name d --out $O/dash --cmd-vel $V 0 0 --distance 100 --seed 0 \
      --heading-hold heading --leg-curve measured --no-plot > $O/dash.log 2>&1 )
  DASH=$($PY -c "
import json; m=json.load(open('$O/dash/metrics.json'))['metrics']
ok=m['completed'] and not m['fell'] and not m['self_collision']
print('%.2fs%s' % (m['run_time_s'], '' if ok else '(FAIL fell=%s self=%s)' % (m['fell'], m['self_collision'])))" 2>/dev/null || echo NA)
  GAP=$($PY $T/clearance_table.py $O/dash 2>/dev/null | tail -1 | tr -s ' ')
  PS_LAW=measured PS_PY=$PY PS_RITH=$H/rith bash $T/ps_suite.sh "$P" $O/ps $V $J > $O/ps.txt 2>&1
  bash $T/ps_seeds.sh "$P" $O/seeds $V $J > $O/seeds.txt 2>&1
  PS=$(grep "^GATE" $O/ps.txt | sed 's/GATE: //')
  SD=$(grep "^GATE" $O/seeds.txt | sed 's/GATE: //')
  echo "$N | 100m $DASH | PS32: $PS | seeds65: $SD | gap: $GAP" >> $G
done < $LIST
echo "CAND_DONE $(date +%H:%M)" >> $G
