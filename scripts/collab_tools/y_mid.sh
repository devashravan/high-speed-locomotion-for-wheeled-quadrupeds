#!/usr/bin/env bash
# Local (28 Nov, Codex 169): turning at LOW / MID speed, achieved forward speed paired with achieved yaw, both signs:
# commands (1, +-0.5), (2, +-0.5), (4, +-0.5) for the named packages (tools/d17_gait.py, contact-force gait table).
# Waits for other evaluator batches. Usage: y_mid.sh <out name> <label>=<package dir> [...]   -> tools/ym_<out>.txt
cd "D:/inter iit/collab/tools"
OUT=${1:?out}; shift; SPEC="$*"
bash mars_cmd.sh "cd claude_stab; SPEC='$SPEC'; OUT=$OUT;"' while tmux has-session -t =claude_d12 2>/dev/null || tmux has-session -t =claude_p1 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done; C=$PWD/ckpt; GP=""; for V in $SPEC; do GP="$GP ${V%%=*}=$C/${V#*=}/model_jit.pt"; done; XT_D17_CASES="1:0.5,1:-0.5,2:0.5,2:-0.5,4:0.5,4:-0.5" XT_JOBS=12 PYTHONPATH=$PWD ~/venvs/dhav/bin/python -W ignore tools/d17_gait.py speed/ym_$OUT $GP; rm -rf speed/ym_$OUT' > ym_$OUT.txt 2>&1
grep -a "runs \|^ \+[0-9]" ym_$OUT.txt | cut -c1-80
