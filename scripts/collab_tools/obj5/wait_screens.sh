#!/usr/bin/env bash
# Laptop: wait for the qprop screen (last in the Mars queue), then pull all three screens' result files.
cd "/d/inter iit/collab/obj5"
bash wait_mars_flag.sh QPSCREEN_EXIT obj5/qpscreen.log \
  zero5_qp_m26q.json zero5_qp_m34q.json zero5_qp_m34q2.json zero5_qp_m34d.json \
  zero5_sv_m34.json zero5_sv_m26.json zero5_sv_x6.json \
  zero5_sl_rt3x.json zero5_sl_rt3s35.json zero5_sl_rt3s25.json
