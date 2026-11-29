#!/usr/bin/env bash
# TQS6 (26 Nov, the team lead: "thighs are barely used ... can't speed be extracted from thighs?"): TQS5 (wheel cap 40 in
# training, request cost above 40, gentle torque costs, sustained cost) + reward on the REAR thighs' driving power during
# their stance (XT_TQ_WRTD). Usage: tqs6.sh <init .pt>
cd $HOME/claude_stab
INIT_CK=$1 XT_S_WREQ=1.0 XT_S_REQTH=40 XT_S_CLIP_OVR=40 XT_TQ_WRTD=${XT_TQ_WRTD:-2.0} \
XT_TQW_MS=1.0 XT_TQW_WS=1.0 XT_TQW_MV=10.0 XT_TQW_WV=10.0 XT_TQW_MR=2.0 XT_TQW_WR=2.0 XT_TQ_RUNU=0.98 XT_TQ_RUNFREE=2 \
bash tools/tqs_run.sh 200 4096 tqs6
