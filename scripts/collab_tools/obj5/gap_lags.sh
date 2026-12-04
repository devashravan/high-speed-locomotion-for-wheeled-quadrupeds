#!/usr/bin/env bash
cd "/d/inter iit/collab/obj5"
for W in 35 34 33; do python gap_min.py $W dash0,dash20,push,blocks10,brake m26_6000 x6k3b; done
for W in 34 28; do python gap_min.py $W dash10,dash30,push20,push30 fdm26 fdx6; done
python gap_min.py 28 dash0 m26f x55f t6f
