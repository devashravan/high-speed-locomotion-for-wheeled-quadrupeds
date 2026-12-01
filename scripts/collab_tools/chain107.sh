#!/usr/bin/env bash
# Local chain (30 Nov ~09:20, NO training): Codex round 194 probes + front-leg timing on m5 @2420, FLIPPED law, 12 seeds.
# After the rear lead the FRONT legs carry the braking (front brake impulse -0.50 N s per stance against rear -0.18).
#  A. my wrapper on m5 (pwrap, gates qg=4.0, vg=5.6:6.4): fb base | f1 / f2 front thigh lead 0.1 / 0.2 | fk front knee
#     lead 0.2 | fm front thigh lag 0.1                                                  -> ps_fr.txt, fr_dash.txt
#  B. Codex's probes (brawl193/codex/round194_probe.py): front axle raised H mm just before touchdown on m5, H = 2, 4,
#     -2; and its lead-veto teacher on m3 (p1 + the policy's own speed estimator as a veto)   -> ps_cx.txt
#  C. obstacle group, six noise seeds 0-5, lead-veto teacher (p1 scored 91, m3 85)            -> egj_lv.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
for i in $(seq 1 400); do [ -f chain106_done.txt ] && break; sleep 15; done
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && scp -q $K "../brawl193/codex/round194_probe.py" mars@10.61.0.192:claude_stab/tools/round194_probe.py && break; sleep 10; done
PY='~/venvs/dhav/bin/python'; M3=ckpt/pkg_m3_2380_c70; M5=ckpt/pkg_m5_2420_c70
mc "cd claude_stab && for s in lv:lead-veto:0:$M3 fh2:front:2:$M5 fh4:front:4:$M5 fhm2:front:-2:$M5; do L=\${s%%:*}; r=\${s#*:}; MD=\${r%%:*}; r=\${r#*:}; H=\${r%%:*}; B=\${r#*:}; P=ckpt/pkg_ps_\$L; mkdir -p \$P; rm -rf \$P/params; cp -r \$B/params \$P/; if [ \$MD = front ]; then $PY -W ignore tools/round194_probe.py --mode front --base \$B/model_jit.pt --reference $M3/model_jit.pt --height-mm=\$H --out \$P/model_jit.pt || exit 1; else $PY -W ignore tools/round194_probe.py --mode lead-veto --base \$B/model_jit.pt --reference $M3/model_jit.pt --out \$P/model_jit.pt || exit 1; fi; done; ls -la ckpt/pkg_ps_lv/model_jit.pt ckpt/pkg_ps_fh4/model_jit.pt | awk '{print \$5, \$NF}'" | tail -3 || { echo "probe build failed"; exit 1; }
G="qg=4.0,vg=5.6:6.4"; C='$PWD/ckpt'
V="fb@gate=5:6 f1@le=0.1,lem=ft,$G f2@le=0.2,lem=ft,$G fk@le=0.2,lem=fk,$G fm@le=-0.1,lem=ft,$G"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/d1/cx_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_PS_BASE=pkg_m5_2420_c70 bash tools/psearch.sh fr $V; XT_D1_KINDS=F XT_JOBS=14 $PY -W ignore tools/d1_meas.py speed/d1 cx_lv=$C/pkg_ps_lv/model_jit.pt cx_fh2=$C/pkg_ps_fh2/model_jit.pt cx_fh4=$C/pkg_ps_fh4/model_jit.pt cx_fhm2=$C/pkg_ps_fhm2/model_jit.pt > speed/ps_cx.txt 2>&1; XT_PA_CASE=F__lat0 $PY -W ignore tools/posture_audit.py speed/d1 cx_lv cx_fh2 cx_fh4 cx_fhm2 >> speed/ps_cx.txt 2>&1; rm -rf speed/d1/cx_*; echo PS_DONE >> speed/ps_cx.txt; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh lv lv=pkg_ps_lv\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_fr ps_cx egj_lv; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_fr) python ps_table.py $f.txt | tee fr_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150;; ps_cx) grep -a "^delay\|^cruise\|^F__\|Traceback" $f.txt | cut -c1-200;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140;; esac
  echo "$f" >> chain107_stage.txt
done
echo CHAIN107_DONE > chain107_done.txt; echo CHAIN107_DONE
