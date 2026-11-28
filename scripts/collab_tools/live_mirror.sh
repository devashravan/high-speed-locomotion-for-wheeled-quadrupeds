#!/usr/bin/env bash
# Laptop: mirror Mars results into D:/inter iit/collab/live every 5 min so GPT (Codex) can read them directly.
# live/gates/*.txt   gate logs (arm9_gate.txt, arm10_gate.txt, ...)
# live/tb/<run>.json all TensorBoard scalars of the newest 3 runs (every 5th point + last)
# live/train/<run>.tail.txt last 60 lines of each training console log
# live/STATUS.txt    time of the last sync, GPU, running sessions
set -u
L="/d/inter iit/collab/live"; mkdir -p "$L/gates" "$L/tb" "$L/train"
K=(-i ~/.ssh/mars_claude -o BatchMode=yes -o ConnectTimeout=20)
while true; do
  ssh "${K[@]}" mars@10.61.0.192 'cd ~/claude_stab; ~/venvs/dhav/bin/python tools/tb_dump.py speed/live_tb >/dev/null 2>&1;
    mkdir -p speed/live_train; for f in arm*.log; do tail -60 $f > speed/live_train/${f%.log}.tail.txt; done' 2>/dev/null
  scp -q "${K[@]}" 'mars@10.61.0.192:claude_stab/speed/*_gate.txt' "$L/gates/" 2>/dev/null
  scp -q "${K[@]}" 'mars@10.61.0.192:claude_stab/speed/live_tb/*.json' "$L/tb/" 2>/dev/null
  scp -q "${K[@]}" 'mars@10.61.0.192:claude_stab/speed/live_train/*.txt' "$L/train/" 2>/dev/null
  { date "+synced %Y-%m-%d %H:%M (laptop clock)"
    ssh "${K[@]}" mars@10.61.0.192 'nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tmux ls 2>/dev/null | grep claude_' 2>/dev/null
  } > "$L/STATUS.txt"
  sleep 300
done
