#!/usr/bin/env bash
# Mars CPU (GPT round 71): signed speed at the exam commands. Standing start, flat, measured law, heading hold off,
# seed 0, 10 s; mean signed forward speed over 4-8 s (settled, like the exam), minus the command.
# Usage: signed_track.sh <jobs> <label> <policy_jit.pt> [<label> <policy_jit.pt> ...]
# Out: ~/claude_stab/speed/signed_track_gate.txt (mirrored to collab/live/gates)
set -u
J=$1; shift
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; S=$H/speed/signed; G=$H/speed/signed_track_gate.txt; mkdir -p $S
one() {
  L=$1; P=$2; c=$3; out=$S/${L}_${c/./}
  ( cd $H/rith && CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 $PY \
      scripts/eval_scenario_dhav1w.py --policy "$P" --name d --out "$out" --cmd-vel $c 0 0 --duration 10 --seed 0 \
      --heading-hold off --leg-curve measured --no-plot > "$out.log" 2>&1 )
}
export -f one; export H PY S
while [ $# -ge 2 ]; do L=$1; P=$2; shift 2; for c in 4.0 4.25 4.5 5.0 5.5; do echo "$L $P $c"; done; done | xargs -P $J -L 1 bash -c 'one "$@"' _
$PY - $S >> $G <<'EOF'
import glob, os, sys
import numpy as np
rows = {}
for d in sorted(glob.glob(os.path.join(sys.argv[1], "*"))):
    if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "timeseries.npz")):
        continue
    z = np.load(os.path.join(d, "timeseries.npz"))
    t, vx, cmd = z["t"], z["vx"], z["cmd_vx"]
    on = t[int(np.argmax(cmd > 0.05))]
    w = (t >= on + 4) & (t <= on + 8)
    lab, c = os.path.basename(d).rsplit("_", 1)
    c = float(c[0] + "." + c[1:])
    rows.setdefault(lab, {})[c] = float(vx[w].mean()) - c if w.any() else float("nan")
cmds = sorted({c for r in rows.values() for c in r})
print("signed speed error (mean vx over 4-8 s minus command), m/s; + = overshoot")
print(f"{'policy':16s} " + " ".join(f"{c:>7.2f}" for c in cmds))
for lab, r in rows.items():
    print(f"{lab:16s} " + " ".join(f"{r.get(c, float('nan')):+7.2f}" for c in cmds))
EOF
