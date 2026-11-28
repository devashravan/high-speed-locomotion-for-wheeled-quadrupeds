#!/usr/bin/env bash
# Mars: last COMPLETE 25-update dashboard block of stab7m (header + row), the loaded pitch-rate term, training errors.
cd "$HOME/claude_stab"
D=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_stab7m 2>/dev/null | tail -1)
if [ -n "$D" ]; then
  ~/venvs/dhav/bin/python tools/tb_full.py "$D" 25 --last 2 2>/dev/null | sed -n '1p;2p'
  ~/venvs/dhav/bin/python - "$D" <<'EOF' 2>/dev/null
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload()
tags = set(ea.Tags()["scalars"])
def blk(tag):
    if tag not in tags:
        return "na"
    v = ea.Scalars(tag)
    if not v:
        return "na"
    n = v[-1].step; w = [e.value for e in v if e.step > n - 25]
    return f"{sum(w) / len(w):.4f}"
print("PITCH", "step", ea.Scalars("Train/mean_reward")[-1].step if "Train/mean_reward" in tags else "na",
      "loaded_pitch_rate", blk("Episode_Reward/loaded_pitch_rate"), "fell", blk("Episode_Termination/fell_over"),
      "kl", blk("Loss/kl_total"), "lr", blk("Loss/learning_rate"), "frozen", blk("Loss/actor_frozen"))
EOF
fi
grep -E "Traceback|Error|out of memory|stab7m exit" stab7m.log | tail -1 | sed "s/^/TRAIN: /"
