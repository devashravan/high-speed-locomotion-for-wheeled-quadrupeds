#!/usr/bin/env bash
# Laptop (4 Dec, m28 plan step A, team lead: "Port it yourself"): W-aware teachers on m22, one package per (teacher, W).
#   t0 = view x 40/W (friend's ww1 teacher, reference)   t1 = ramped view (0.80-0.95 of W)
#   t2 = t1 + effort mapped to the real wheel             t2c = t2 with rho <= 0.94     t3 = t1 + drive <= 0.94 x limit
# Cells: dash0 at W 34 / 30 / 26 (seeds 0-1), cmd2 / cmd3 at W 33 / 28 (seed 0); t0 only dash W 34 + cmd2 W 28.
# Then physics-step logs at W 34 seed 0 for the motor rules.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
P="D:/inter iit/collab/obj5/pk"
mk() {  # name W mode r0 r1 k
  mkdir -p pk/$1_w$2; cp pk/id/deploy.yaml pk/$1_w$2/
  "$PY" -W ignore wteach.py pk/id/final.pt pk/$1_w$2/final.pt $2 $3 $4 $5 $6 > /dev/null
}
for W in 34 33 30 28 26; do
  mk t0 $W 0 0.80 0.95 0; mk t1 $W 1 0.80 0.95 0; mk t2 $W 2 0.80 0.95 0; mk t2c $W 2 0.80 0.95 0.94; mk t3 $W 3 0.80 0.95 0.94
done
export Z5_JOBS=2
for W in 34 30 26; do
  args=(); for t in t1 t2 t2c t3; do args+=("${t}_w$W=$P/${t}_w$W"); done
  [ $W = 34 ] && args+=("t0_w34=$P/t0_w34")
  Z5_CELLS=dash0 "$PY" -W ignore zero5.py run "${args[@]}" 0-1 $W
done
for W in 33 28; do
  args=(); for t in t1 t2 t2c t3; do args+=("${t}_w$W=$P/${t}_w$W"); done
  [ $W = 28 ] && args+=("t0_w28=$P/t0_w28")
  Z5_CELLS=cmd2,cmd3 "$PY" -W ignore zero5.py run "${args[@]}" 0-0 $W
done
"$PY" z5_partial.py t0_w34 t0_w28 t1_w34 t1_w30 t1_w26 t1_w33 t1_w28 t2_w34 t2_w30 t2_w26 t2_w33 t2_w28 \
  t2c_w34 t2c_w30 t2c_w26 t2c_w33 t2c_w28 t3_w34 t3_w30 t3_w26 t3_w33 t3_w28
source rt_run.sh
run subon t1_w34 34 0 0 & run subon t2_w34 34 0 0; wait
run subon t2c_w34 34 0 0 & run subon t3_w34 34 0 0; wait
"$PY" - << 'EOF'
import os, numpy as np
B = r"D:\inter iit\collab\obj5\rt_runs"
G = {"thigh": [1, 5, 9, 13], "knee": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}
for a in ("t1_w34", "t2_w34", "t2c_w34", "t3_w34"):
    p = os.path.join(B, a, "subon_w34_l0_s0", "sub.npz")
    if not os.path.exists(p):
        print(a, "missing"); continue
    z = np.load(p)
    b = np.where(z["tau"] >= 0, z["tau_hi"], -z["tau_lo"])
    u = np.where(np.abs(z["tau"]) < 1e-9, 0.0, np.abs(z["tau"]) / np.maximum(b, 1e-9))
    sh = (u >= 0.95).mean(0)
    w = np.abs(z["dq"][:, G["wheel"]])
    print(f"{a:8s} worst at >= 95 %: thigh {100*sh[G['thigh']].max():.1f} knee {100*sh[G['knee']].max():.1f} wheel {100*sh[G['wheel']].max():.1f} | any wheel > 35 rad/s {100*(w > 35).any(1).mean():.1f} %")
EOF
echo WTEACH_DONE
