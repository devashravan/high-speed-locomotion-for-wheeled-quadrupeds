#!/usr/bin/env bash
# Mars: polish run dashboard. Line 1-2: tb_full header + last complete 25-update block. POLISH: the polish terms
# and per-episode launch telemetry over the last 25 updates. POOL: pooled launch statistics since the start
# (curriculums.launch_stats; runs from polish2 on). Then training errors.
# Usage: status_polish.sh <run>
RUN="${1:-polish1}"
cd "$HOME/claude_stab"
D=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_"$RUN" 2>/dev/null | tail -1)
if [ -n "$D" ]; then
  ~/venvs/dhav/bin/python tools/tb_full.py "$D" 25 --last 2 2>/dev/null | sed -n '1p;2p'
  ~/venvs/dhav/bin/python - "$D" <<'EOF' 2>/dev/null
import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(sys.argv[1], size_guidance={"scalars": 0}); ea.Reload()
tags = list(ea.Tags()["scalars"])
def series(suffix):
    t = [x for x in tags if x.endswith(suffix)]
    return ea.Scalars(t[0]) if t else []
def blk(suffix):
    v = series(suffix)
    if not v:
        return float("nan")
    n = v[-1].step; w = [e.value for e in v if e.step > n - 25]
    return sum(w) / len(w)
def last(suffix):
    v = series(suffix)
    return v[-1].value if v else float("nan")
step = max((ea.Scalars(t)[-1].step for t in tags if t.endswith("mean_reward")), default=-1)
roll = blk("twist/roll_entry_cnt")
print("POLISH step", step,
      "| onset %.4f nose %.4f strafe %.4f" % (blk("/onset_leg_accel"), blk("/launch_nose_down"), blk("/strafe_heading_error")),
      "| launches/episode step %.3f ramp %.3f roll %.3f loadC %.3f loadF %.3f" % (
          blk("twist/launch_cnt_step"), blk("twist/launch_cnt_ramp"), blk("twist/launch_cnt_roll"),
          blk("twist/launch_loaded_c_cnt"), blk("twist/launch_loaded_f_cnt")),
      "| roll entry vx %.2f" % (blk("twist/roll_entry_v_sum") / roll if roll and roll == roll and roll > 0 else float("nan")),
      "| fell %.3f kl %.4f frozen %.2f" % (blk("Termination/fell_over"), blk("/kl_total"), blk("/actor_frozen")))
if any("launch_stats/" in t for t in tags):
    parts = []
    for p in ("step", "ramp", "roll"):
        for l in ("other", "c", "f"):
            parts.append("%s_%s n %.0f term %.2f" % (p, l, last(f"launch_stats/n_{p}_{l}"), last(f"launch_stats/term_frac_{p}_{l}")))
    print("POOL", "; ".join(parts),
          "| roll entry vx other %.2f c %.2f f %.2f" % tuple(last(f"launch_stats/entry_vx_roll_{l}") for l in ("other", "c", "f")),
          "| step dash v %.2f" % last("launch_stats/dash_v_step"))
EOF
fi
grep -E "Traceback|Error|out of memory|$RUN exit" "$RUN.log" 2>/dev/null | tail -1 | sed "s/^/TRAIN: /"
