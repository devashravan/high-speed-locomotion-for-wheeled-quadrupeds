#!/usr/bin/env bash
# Speed-push step 2 / gear-3 step 1 (trot comparator), 4 Dec evening: four teachers on the STUDENT m36b @6997.
#   sp2id  = identity (pwrap with no rule: must reproduce m36b exactly)
#   sp2kr  = rear-knee swing relief: kret A 0.10 (Codex 249 settings q0 1.45 qw 0.20 v0 8 vw 2)
#   sp2ld  = rear-thigh stance-timing lead: pwrap ld=0.2,ldm=rt,ldk=2, sprint gate qg 4.0 / vg 5.6:6.4 (m5 / p1 spec)
#   sp2kl  = both (kret then pwrap)
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
PW="/d/inter iit/collab/tools/pwrap.py"
P=pk/m36b_6997
ls $P
for n in sp2id sp2kr sp2ld sp2kl sp2kr_t; do mkdir -p pk/$n; cp $P/deploy.yaml pk/$n/; done
"$PY" -W ignore "$PW" $P/final.pt pk/sp2id/final.pt "gate=0:0" | tail -2
"$PY" -W ignore kret.py $P/final.pt pk/sp2kr/final.pt 0.10 1.45 0.20 8 2 | tail -1
"$PY" -W ignore "$PW" $P/final.pt pk/sp2ld/final.pt "ld=0.2,ldm=rt,ldk=2,qg=4.0,vg=5.6:6.4" | tail -2
"$PY" -W ignore "$PW" pk/sp2kr/final.pt pk/sp2kl/final.pt "ld=0.2,ldm=rt,ldk=2,qg=4.0,vg=5.6:6.4" | tail -2
for n in sp2id sp2kr sp2ld sp2kl; do echo "m36b vs $n:"; "$PY" -W ignore cmp_jits.py $P/final.pt pk/$n/final.pt; done
rmdir pk/sp2kr_t 2>/dev/null; true
