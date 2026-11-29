#!/usr/bin/env bash
# Higher declared caps (25 Nov, the team lead): W3A @528, W2A @469 and Arm20g @395 with deploy.yaml lin_vel_x max 6.5 and 7.0
# (nothing else changed); 100 m dash at max command, measured law, 6 noise seeds (launch_eval) -> speed/cap_up.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/cap_up.txt; : > $LOG
A=""
for cap in 6.5 7.0; do
  for L in w3a:ckpt/pkg_w3a_528_c60/model_528_jit.pt w2a:ckpt/pkg_w2a_469_c60/model_469_jit.pt a395:ckpt/pkg_arm20g_395_cap6/model_395_jit.pt; do
    N=${L%%:*}; J=${L#*:}; T=$(echo $cap | tr -d .); P=ckpt/pkg_capup_${N}_c$T
    mkdir -p $P; cp $J $P/model_jit.pt; rm -rf $P/params; cp -r ckpt/pkg_w2a_469_c60/params $P/
    sed -i "s/$//" $P/params/deploy.yaml; sed -i "/^twist_command:/,/lin_vel_y/ s/^  - 6.0$/  - $cap/" $P/params/deploy.yaml
    grep -A3 "^twist_command:" $P/params/deploy.yaml | tr '\n' ' ' >> $LOG; echo " <- $P" >> $LOG
    A="$A ${N}_c$T=$HOME/claude_stab/$P/model_jit.pt"
  done
done
$PY tools/launch_eval.py speed/cap_up2 $A >> $LOG 2>&1
echo CAPUP_DONE >> $LOG
$PY - >> $LOG <<'PYEOF'
import glob, json, os
import numpy as np
rows = {}
for f in glob.glob("speed/cap_up2/*/metrics.json"):
    lab = os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0]
    m = json.load(open(f))["metrics"]
    rows.setdefault(lab, []).append((m.get("vx_held") or np.nan, m.get("vx_peak") or np.nan, m.get("dash_time_s") or np.nan))
print("label      held   peak   100 m  (mean of 6 noisy dashes)")
for lab in sorted(rows):
    a = np.array(rows[lab], dtype=float)
    print(f"{lab:10s} {np.nanmean(a[:, 0]):5.2f}  {np.nanmax(a[:, 1]):5.2f}  {np.nanmean(a[:, 2]):6.2f}")
PYEOF
echo CAPUP2_DONE >> $LOG
