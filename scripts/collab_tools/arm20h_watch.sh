#!/usr/bin/env bash
# Mars: arm 20h gates (ChatGPT round 30): short Robust3 launch BC + flat spacing guards + obstacle anchor. From 20d @370, first 15 updates (labels 375, 380, 384).
# Every checkpoint: training stats, actor drift vs @370, stance_gate.sh (official + 10 noisy dashes, 1 s and 3 s stands;
# group E noise-free + obstacle wheel-centre min), base-frame spacing of the official dash (wheel_spacing.py), and the HARD
# spacing verdict vs the parent: flat official gap_min >= 251, noisy mean >= 245 (worst trial reported), E obstacle min
# >= 179.6 mm. 395 / 420 / 444: noisy E (obs-noise 1, paired seeds; parent 18/18) and the official /93.
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm20h_gate.txt; touch $LOG
cd $H
X=$H/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml
TAGS="Loss/launch_frac,Loss/launch_err_pre,Loss/launch_err_post,Loss/launch_err_wheel,Loss/anchor2_dev,Loss/anchor2_pre_c1,Loss/anchor2_pre_c2,Loss/anchor2_pre_c3,Loss/anchor2_pre_c4,Curriculum/a20c_stats/fa_cost_when_active,Curriculum/a20c_stats/gmin_cost_when_active,Episode_Termination/fell_over"
PARENT=$H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_20-21-56_arm20d/model_370.pt
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm20h 2>/dev/null | tail -1; }
for N in 375 380 384; do
  while true; do
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm20h exit" $H/arm20h.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A20H_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    [ -f $H/STOP_watch_arm20h ] && { echo "A20H_WATCH_STOPPED" >> $LOG; exit 0; }
    sleep 15
  done
  [ -f $H/STOP_watch_arm20h ] && { echo "A20H_WATCH_STOPPED" >> $LOG; exit 0; }
  sleep 3
  L=arm20h_$N; P=$H/ckpt/pkg_${L}_cap6; mkdir -p $P; cp $R/model_${N}_jit.pt $R/model_${N}.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/
  { echo "=== $(date +%H:%M) arm20h label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    $PY tools/actor_drift.py $R/model_${N}.pt $PARENT
    bash tools/stance_gate.sh a20h_$N $P/model_${N}_jit.pt
    $PY tools/wheel_spacing.py $S/sgate_a20h_$N/dash_official 2>/dev/null | grep -E "running|fore-aft|track" | head -5 | sed "s/^/spacing /"
    $PY - $S/sgate_a20h_$N $S/deva_sweep/sgate_a20h_${N}_E_measured/E $X <<'EOF'
import glob, os, subprocess, sys
sys.argv = sys.argv; o, e, xml = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.expanduser("~/claude_stab/tools"))
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import stance_gate as sg
off = sg.metrics(os.path.join(o, "dash_official"))["gap_min"]
noisy = [sg.metrics(d)["gap_min"] for d in sorted(glob.glob(os.path.join(o, "dash_noisy_*"))) if os.path.isdir(d)]
out = subprocess.run([sys.executable, os.path.expanduser("~/claude_stab/tools/wheel_gap.py"), xml] + sorted(glob.glob(e + "/*")),
                     capture_output=True, text=True).stdout.split()
mins = [float(out[i + 1]) for i, t in enumerate(out) if t == "min"]
obs = min(mins) if mins else float("nan")
nm = sum(noisy) / max(len(noisy), 1)
ok = off >= 251.0 and nm >= 245.0 and obs >= 179.6
print(f"SPACING {'PASS' if ok else 'FAIL'}  flat official {off:.0f} (>=251)  noisy mean {nm:.0f} (>=245) worst trial {min(noisy) if noisy else float('nan'):.0f}  obstacles {obs:.1f} (>=179.6)")
EOF
    case $N in 380|384)
      XARGS="--obs-noise 1" LAW=measured bash tools/deva_sweep.sh nE_${L} $P/model_${N}_jit.pt 4 E
      $PY tools/sweep93.py speed/deva_sweep nE_${L}_measured | head -1 | sed "s/^/noisyE /"
      LAW=measured bash tools/deva_sweep.sh ${L}_off $P/model_${N}_jit.pt 5
      $PY tools/sweep93.py speed/deva_sweep ${L}_off_measured | head -1;;
    esac; } >> $LOG 2>&1
done
echo A20H_DONE >> $LOG
# paired 3-noise-seed obstacle spacing set (ChatGPT round 29) for the last label vs the parent
bash $H/tools/nE_dist.sh a20h_384 $H/ckpt/pkg_arm20h_384_cap6/model_384_jit.pt 4 >> $LOG 2>&1
$PY $H/tools/spacing_dist.py a20d_370 a20h_384 2>/dev/null | sed "s/^/pairedE /" >> $LOG
echo A20H_PAIRED_DONE >> $LOG
