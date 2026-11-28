#!/usr/bin/env bash
# TQ1 smoke (26 Nov): 4 updates on 1024 envs.
cd $HOME/claude_stab
timeout 900 bash tools/tq1_run.sh 4 1024 tq1smoke
grep -m3 -A16 "Traceback" tq1smoke.log | head -40
grep -E "tq_proj|w3a_bc|w3a_beta|Learning iteration" tq1smoke.log | tail -14
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_tq1smoke
