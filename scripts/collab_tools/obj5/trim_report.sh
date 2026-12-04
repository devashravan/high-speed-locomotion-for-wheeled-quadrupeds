#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
for a in tr_xrt10 tr_w85 tr_w90t27 tr_w85t27; do python fail_cells.py $a | grep -v "keys\|{'W'"; done
for W in 35 34 33; do
  python dash_cmp.py dash0 $W m26_6000 x6k3b xr119b tr_xrt10 tr_w85 tr_w90t27 tr_w85t27 2>/dev/null
  python dash_cmp.py push $W m26_6000 xr119b tr_xrt10 tr_w85 tr_w90t27 tr_w85t27 2>/dev/null
  python gap_min.py $W dash0,push,brake,blocks10 m26_6000 xr119b tr_xrt10 tr_w85 tr_w90t27 tr_w85t27
done
