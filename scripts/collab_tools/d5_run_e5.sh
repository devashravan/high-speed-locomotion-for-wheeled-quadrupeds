#!/usr/bin/env bash
# Local: Objective E run e5 (28 Nov): the fast teacher (rear thigh +0.08, rear knee -0.10, front thigh +0.03, front
# knee -0.03 rad, wheel bound 94 % / fade 39 as in e3) ONLY on flat tiles with an unloaded robot; on rough ground and
# with payload the sprint hold target is the unshifted parent d2g @1528 (wheel bound still on).
# Why: e3 @1846 = 6.068 / 6.098 m/s inside the 35 % rule with legal gaps, but its battery is 85 / 83 / 85 with
# obstacles 16 / 14 / 15 of 18 (base 87 / 85 / 85, 18 / 16 / 16): the trims were also learnt over obstacles.
# Continues e3 @1846; 10 warm-up + 160 actor updates; no ramp (same teacher). The flag comes from the env
# (extras["e_flat_mask"], recorded per transition); XT_D2_NOANCHOR1 keeps the old masked-anchor pass off.
# Usage: d5_run_e5.sh [smoke]
cd "D:/inter iit/collab/tools"
SRC=${XT_E5_FROM:-e3/model_1846.pt}          # <run>/<checkpoint file> to continue from
INIT=$(bash mars_cmd.sh "ls \$HOME/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$SRC" | tr -d '\r')
[ -n "$INIT" ] || { echo "start checkpoint not found: $SRC"; exit 1; }
export XT_E3_RUN=${XT_E5_RUN:-e5} XT_E3_INIT=$INIT XT_E3_ROFF=${XT_E5_ROFF:-0.08,-0.10,0.03,-0.03}
export XT_E3_S0=1.0 XT_E3_WRAMP=1 XT_E3_ITERS=${XT_E5_ITERS:-170}
export XT_D2_E_FLAT=1 XT_D2_NOANCHOR1=1
exec bash "D:/inter iit/collab/tools/d5_run_e3.sh" "$@"
