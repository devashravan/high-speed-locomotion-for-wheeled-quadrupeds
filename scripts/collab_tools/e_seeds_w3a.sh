#!/usr/bin/env bash
# Obstacle-group distribution (25 Nov, W2A fall diagnosis): group E only, measured law, obs-noise 1, noise seeds 3-9, for
# @395, the static calibration map and W2A @469. -> speed/deva_sweep/e_<label>_n<s>_measured, summary in speed/e_seeds.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/e_seeds_w3a.txt; touch $LOG
P=ckpt/pkg_w3a_528_c55; mkdir -p $P; cp ckpt/pkg_w3a_528_c60/model_528_jit.pt $P/; rm -rf $P/params; cp -r ckpt/pkg_a20g_c55/params $P/
for s in 0 1 2 3 4 5 6 7 8 9; do
  for L in w3a:ckpt/pkg_w3a_528_c55/model_528_jit.pt; do
    N=${L%%:*}; J=$HOME/claude_stab/${L#*:}
    XARGS="--obs-noise 1 --noise-seed $s" LAW=measured bash tools/deva_sweep.sh e_${N}_n$s $J 6 E
  done
done
for N in w3a; do
  $PY - "$N" >> $LOG <<'EOF'
import csv, glob, sys
n = sys.argv[1]
fall = col = tot = 0
traj = set()
for f in sorted(glob.glob(f"speed/deva_sweep/e_{n}_n*_measured/summary.csv")):
    s = f.split("_n")[-1].split("_")[0]
    for r in csv.DictReader(open(f)):
        tot += 1
        if "fell" in r["reason"]:
            fall += 1
            traj.add((s, r["name"], r["reason"].split("at ")[-1].split(";")[0]))
        if "self-collision" in r["reason"]:
            col += 1
print(f"{n:5s} E runs {tot}: falls {fall} (distinct trajectories {len(traj)}), self-collision {col} | "
      + ", ".join(f"n{a}:{b}@{c}" for a, b, c in sorted(traj)))
EOF
done
echo E_SEEDS_W3A_DONE >> $LOG
