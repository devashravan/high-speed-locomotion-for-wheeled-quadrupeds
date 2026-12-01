#!/usr/bin/env bash
# Local chain (30 Nov ~05:00, NO training): (a) make the rear-thigh lead leave OBSTACLES and PUSHES alone, (b) confirm
# the second lever, the rear-thigh STRIDE GAIN. m3 @2380, FLIPPED law.
# Plain 0.2 lead as a wrapper: obstacles 74 of 108 (m3 85; 10 cm step 3 of 18 against 12), pushes 21 of 23 on one seed.
# Shake Q on the flat sprint: m3 at most 3.1, with the lead at most 3.35; on obstacle courses p90 4.0-4.2. Gate (pwrap qg):
# the whole correction fades out as Q goes L -> 1.25 L.
# Laptop pre-screen (2 seeds, travelling speed 25-100 m): m3 6.120 | lead 6.275 | lead + rear thigh stride +10 / 20 / 30 /
# 40 / 50 % = 6.338 / 6.382 / 6.356 / 6.349 / 6.264 | stride +20 % without the lead 6.277.
#  1. 12-seed dashes 0 / 30 ms                                                        -> ps_lg.txt, lg_dash.txt
#     gb base | g40 lead + gate 4.0 | g45 gate 4.5 | s1 / s2 / s3 lead + stride 10 / 20 / 30 % + gate 4.0 |
#     s2n lead + stride 20 %, no gate | s2w = s2 + wheel cap 39.2:40
#  2. where the 10 cm step fails, noise seeds 0-5: m3, plain lead, g40, s2            -> fx_lg.txt
#  3. obstacle group, six noise seeds: g40, s2                                        -> egj_lg.txt
#  4. pushes (D) + delay / noise / gains (G), noise seeds 0 1 2: s2                   -> egj_lgd.txt
#  5. physics-rate audit at command 7: m3, g40, s2                                    -> s3_sg.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
for i in $(seq 1 400); do [ -f chain96_done.txt ] && break; sleep 15; done
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && scp -q $K mars_fx.py mars@10.61.0.192:claude_stab/tools/fx.py && break; sleep 10; done
L="ld=0.2,ldm=rt"
V="gb@gate=5:6 g40@$L,qg=4.0 g45@$L,qg=4.5 s1@$L,agrt=0.1,qg=4.0 s2@$L,agrt=0.2,qg=4.0 s3@$L,agrt=0.3,qg=4.0 s2n@$L,agrt=0.2 s2w@$L,agrt=0.2,qg=4.0,wcap=39.2:40"
C='$PWD/ckpt'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_* speed/fx_lg; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=$B bash tools/psearch.sh lg $V; XT_FX_TSEEDS=0 XT_FX_NSEEDS='0 1 2 3 4 5' XT_JOBS=14 ~/venvs/dhav/bin/python -W ignore tools/fx.py speed/fx_lg step:0.10 m3=$C/$B/model_jit.pt ld3=$C/pkg_ps_ld3/model_jit.pt g40=$C/pkg_ps_g40/model_jit.pt s2=$C/pkg_ps_s2/model_jit.pt > speed/fx_lg.txt 2>&1; rm -rf speed/fx_lg; echo FX_DONE >> speed/fx_lg.txt; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh lg g40=pkg_ps_g40 s2=pkg_ps_s2; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh lgd s2=pkg_ps_s2\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_lg fx_lg egj_lg egj_lgd; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL\|FX_DONE' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee lg_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150;; fx_*) cut -c1-170 $f.txt | tail -30;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain97_stage.txt
done
waitfree
XT_HOST=mars XT_LEG_BRAKE=mirror bash s3_sub.sh sg m3=$B g40=pkg_ps_g40 s2=pkg_ps_s2 2>&1 | tail -3
echo s3_sg >> chain97_stage.txt
echo CHAIN97_DONE > chain97_done.txt; echo CHAIN97_DONE
