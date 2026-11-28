#!/usr/bin/env bash
# Local: light sprint-turn check beside a running battery (5 workers, total evaluator processes kept <= 17):
# contact-force gait table (tools/d17_gait.py) at commands (6, +-0.5), (7, +-0.5), (6, 0), (7, 0) for the base and
# the named packages: achieved vx / wz, lifts, scrub. Usage: e_yaw.sh <out name> <label>=<package dir> [...]
cd "D:/inter iit/collab/tools"
OUT=${1:?out}; shift; SPEC="$*"
bash mars_cmd.sh "cd claude_stab; SPEC='$SPEC'; OUT=$OUT;"' n=$(pgrep -fc "eval_scenario_dhav1w[.]py"); [ $((n + 5)) -le 17 ] || { echo "too many evaluators: $n"; exit 1; }; C=$PWD/ckpt; GP="d2g_1528=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt"; for V in $SPEC; do GP="$GP ${V%%=*}=$C/${V#*=}/model_jit.pt"; done; XT_D17_CASES="6:0.5,6:-0.5,7:0.5,7:-0.5,6:0,7:0" XT_JOBS=5 PYTHONPATH=$PWD ~/venvs/dhav/bin/python -W ignore tools/d17_gait.py speed/ey_$OUT $GP; find speed/ey_$OUT -name timeseries.npz -delete' > ey_$OUT.txt 2>&1
grep -a "runs \|^ \+[0-9]\|too many" ey_$OUT.txt | cut -c1-175
