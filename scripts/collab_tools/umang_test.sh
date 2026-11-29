#!/usr/bin/env bash
# First look at the teammate's model a10_200 (split-vpies, 50-frame history, declared cap 5.8) as a recovery teacher.
# -> speed/umang_a10.txt.  Compared with YS3-620 at cap 6.0 (same tests) where useful.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/umang_a10.txt; RITH=$PWD/rith
U=$C/pkg_umang_a10/model_jit.pt; Y=$C/pkg_ys3_620_c60/model_620_jit.pt
: > $OUT
echo "=== $(date +%H:%M) 100 m dash at the declared cap (teammate C 5.8, ys3 6.0), 6 seeds" >> $OUT
rm -rf speed/um_s0 speed/um_stops speed/um_push
$PY tools/s0_eval.py speed/um_s0 umang=$U ys3c60=$Y 2>&1 | tail -4 >> $OUT
$PY tools/peak_seeds.py speed/um_s0 umang ys3c60 >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8,mixed XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/um_stops umang=$U ys3c60=$Y 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "=== $(date +%H:%M) pushes at max command, sideways, 6 seeds each: force x duration -> falls, self-contact, recovered" >> $OUT
run_push() {  # run_push <label> <jit> <force> <dur>
  for s in 0 1 2 3 4 5; do
    O=speed/um_push/$1_f$3_d$4_s$s
    ( cd $RITH && PYTHONPATH=$RITH MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 $PY scripts/eval_scenario_dhav1w.py \
        --policy $2 --name p --leg-curve measured --no-plot --seed 0 --noise-seed $s --obs-noise 1 --heading-hold line \
        --cmd-vel max 0 0 --distance 100 --push-force $3 --push-dur $4 --push-count 3 --push-side alternate \
        --out $PWD/../$O > /dev/null 2>&1 ) &
  done
}
for F in "250 0.1" "350 0.1" "450 0.1" "450 0.2"; do
  set -- $F
  run_push umang $U $1 $2; run_push ys3c60 $Y $1 $2; wait
done
$PY - >> $OUT 2>&1 <<'EOF'
import glob, json, os
import numpy as np
S = os.path.expanduser("~/claude_stab/speed/um_push")
print("policy  push          | falls  self  body  completed | held    100 m  | roll peak  pushes recovered")
for lab in ("umang", "ys3c60"):
    for f, d in (("250", "0.1"), ("350", "0.1"), ("450", "0.1"), ("450", "0.2")):
        ms = [json.load(open(p))["metrics"] for p in sorted(glob.glob(f"{S}/{lab}_f{f}_d{d}_s*/metrics.json"))]
        if not ms:
            continue
        g = lambda k: float(np.nanmean([float(m.get(k) if m.get(k) is not None else np.nan) for m in ms]))
        rec = [m.get("push_recovered_frac", m.get("pushes_recovered")) for m in ms]
        print(f"{lab:7s} {f} N x {d} s | {sum(bool(m.get('fell')) for m in ms):3d}   {sum(bool(m.get('self_collision')) for m in ms):3d}  "
              f"{sum(bool(m.get('body_contact')) for m in ms):3d}    {sum(bool(m.get('completed')) for m in ms)}/{len(ms)}     | "
              f"{g('vx_held'):5.2f}  {g('dash_time_s'):6.2f} | {max(abs(float(m.get('roll_peak_deg') or 0)) for m in ms):6.1f}     {rec}")
EOF
echo "=== $(date +%H:%M) air time (dash, all-wheel force < 5 N)" >> $OUT
$PY - >> $OUT 2>&1 <<'EOF'
import glob, json, os
import numpy as np
S = os.path.expanduser("~/claude_stab/speed/um_stops")
for lab in ("umang", "ys3c60"):
    r = []
    for d in sorted(glob.glob(f"{S}/{lab}_dash0_d0_s*")):
        m = json.load(open(f"{d}/metrics.json"))["metrics"]; z = np.load(f"{d}/timeseries.npz")
        st = z["vx"] >= 0.9 * float(m["vx_held"])
        r.append(float((z["grf_total"][st] < 5.0).mean()))
    print(f"{lab}: all-wheel flight {100 * np.mean(r):.1f} % of the steady sprint")
EOF
echo "=== $(date +%H:%M) wheel gap gate" >> $OUT
bash tools/stance_gate.sh umang_a10 $U 2>&1 | grep -E "^stance (s1 (official|noisy n)|E)" | cut -c1-330 >> $OUT
echo "=== $(date +%H:%M) turn in place" >> $OUT
PYTHONPATH=$PWD $PY tools/yaw_gate.py speed/y_gate umang_a10=$U 2>/dev/null | tail -7 >> $OUT
echo "UMANG_DONE $(date +%H:%M)" >> $OUT
cat $OUT
