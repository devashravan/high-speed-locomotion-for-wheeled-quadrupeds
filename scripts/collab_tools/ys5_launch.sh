#!/usr/bin/env bash
# YS5 (26 Nov): YS3 recipe (from W3B-587, phase sync, teacher A3) with the protected-behaviour BC weight doubled
# (lambda_P 4 instead of 2), to test whether the obstacle-group differences of YS3 come from drift of W3B's behaviour.
cd $HOME/claude_stab
tmux new -d -s claude_ys5 "XT_ST_SYNC=1 XT_ST_LP=4.0 bash tools/ys_run.sh ys5"
sleep 2; tmux ls | grep ys5
