#!/usr/bin/env bash
# YS3 (26 Nov): stepping-turn distillation with the teacher clock re-anchored to the student's own gait (XT_ST_SYNC=1),
# full DAgger schedule (beta to 0), all yaw samples used. Starts when YS2 has finished.
cd $HOME/claude_stab
until grep -q "ys2 exit" ys2.log 2>/dev/null; do sleep 20; done
XT_ST_SYNC=1 bash tools/ys_run.sh ys3
