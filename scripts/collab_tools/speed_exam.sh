#!/usr/bin/env bash
# Mars: Codex r29/r31 external forward-speed exam for one checkpoint at cap C. 40 draws per leg law (seeds 0-39,
# wheel friction 0.60 + 0.01*seed, observation noise 1x the training noise), standing start, (C, 0, 0) for 8 s,
# unloaded, no pushes, flat track. Pass = the full 8 s ran, no fall / self-contact, |lateral| stayed <= 2 m, finite
# samples, and mean |1 s window mean forward speed - C| over seconds 4-8 <= 0.30 m/s.
# Prints "<pass_linear> <pass_measured> valid_lin <n> valid_meas <n> median_err_lin <e> median_err_meas <e>".
# Usage: speed_exam.sh <jit> <out_dir> <cap> [jobs=14]
set -u
P="$1"; O="$2"; C="$3"; J="${4:-14}"; mkdir -p "$O"
cd "$HOME/claude_stab/rith"
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1
PY="$HOME/venvs/dhav/bin/python"
for L in linear measured; do for s in $(seq 0 39); do
  n="${L}_s$s"; mu=$("$PY" -c "print(round(0.60 + 0.01*$s, 2))")
  while [ "$(jobs -rp | wc -l)" -ge "$J" ]; do wait -n; done
  # Codex r34-35: reuse a record only when BOTH files exist AND load (a crashed write must rerun)
  { [ -f "$O/$n/timeseries.npz" ] && [ -f "$O/$n/metrics.json" ] && "$PY" -c "
import json, sys, numpy as np
z = np.load(sys.argv[1]); json.load(open(sys.argv[2]))['metrics']
assert all(k in z.files for k in ('t', 'vx', 'cmd_vx'))" "$O/$n/timeseries.npz" "$O/$n/metrics.json" 2>/dev/null; } || "$PY" scripts/eval_scenario_dhav1w.py --policy "$P" --name "$n" --out "$O/$n" \
      --cmd-vel "$C" 0 0 --duration 8 --seed "$s" --friction "$mu" --obs-noise 1.0 --heading-hold off \
      --leg-curve "$L" --no-plot > "$O/$n.log" 2>&1 &
done; done
wait
"$PY" - "$O" "$C" <<'EOF'
import json, os, sys
import numpy as np
O, C = sys.argv[1], float(sys.argv[2])
res = {}
for L in ("linear", "measured"):
    ok = valid = 0; errs = []; rej = 0      # rej: fall / self-contact / short / lane / bad samples (Codex r34)
    for s in range(40):
        d = os.path.join(O, f"{L}_s{s}")
        try:
            m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
            z = np.load(os.path.join(d, "timeseries.npz"))
        except Exception:
            continue                       # missing record: not valid (r31), not a failure
        valid += 1
        if m.get("fell") or m.get("self_collision"):
            rej += 1; continue
        if (m.get("run_time_s") or 0) < 7.9 or abs(m.get("lateral_peak_m") or 0.0) > 2.0:
            rej += 1; continue             # full command coverage, stayed in the lane (r31)
        t, vx, cmd = z["t"], z["vx"], z["cmd_vx"]
        on = cmd > 0.1
        if not on.any():
            rej += 1; continue
        t0 = t[on][0]
        w = [vx[(t >= t0 + a) & (t < t0 + a + 1)] for a in (4, 5, 6, 7)]
        if any(len(x) < 40 or not np.all(np.isfinite(x)) for x in w):
            rej += 1; continue
        e = float(np.mean(np.abs(np.array([x.mean() for x in w]) - C))); errs.append(e)
        ok += e <= 0.30
    res[L] = (ok, valid, float(np.median(errs)) if errs else float("nan"), rej)
print(f"{res['linear'][0]} {res['measured'][0]} valid_lin {res['linear'][1]} valid_meas {res['measured'][1]} "
      f"median_err_lin {res['linear'][2]:.3f} median_err_meas {res['measured'][2]:.3f} "
      f"rejected_lin {res['linear'][3]} rejected_meas {res['measured'][3]}")
EOF
