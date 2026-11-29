#!/usr/bin/env bash
# Planning fact 4 (Mars, no training): (a) deploy contract of teammate B's package vs ours; (b) loaded-bars success vs
# COMMAND for the student c2a_1200, the always-on wrapper on 1185 and teammate B: 10 kg c0 and x+7, bars 10 cm, 3 seeds.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
O=$H/speed/m1cmd; OUT=$H/speed/m1_cmd.txt; : > $OUT
$PY - >> $OUT 2>&1 <<'EOF'
import yaml
a = yaml.safe_load(open("ckpt/pkg_arpit_c4/params/deploy.yaml"))
b = yaml.safe_load(open("ckpt/pkg_b1d_1076_c70/params/deploy.yaml"))
print("--- deploy.yaml: teammate B vs b1d_1076")
for k in sorted(set(a) | set(b)):
    if k in ("twist_command",):
        print(f"{k}: teammate B {a.get(k)} | ours {b.get(k)}"); continue
    same = a.get(k) == b.get(k)
    if k == "observations":
        na = [(o.get("name"), o.get("scale")) for o in a.get(k, [])]; nb = [(o.get("name"), o.get("scale")) for o in b.get(k, [])]
        print(f"observations same names/scales: {na == nb}");
        if na != nb: print("   teammate B", na); print("   ours ", nb)
        continue
    if k == "actions":
        sa = {n: (v.get("kind"), v.get("scale")) for n, v in a.get(k, {}).items()}; sb = {n: (v.get("kind"), v.get("scale")) for n, v in b.get(k, {}).items()}
        print(f"actions same kinds/scales: {sa == sb}")
        if sa != sb: print("   teammate B", sa); print("   ours ", sb)
        continue
    print(f"{k}: {'SAME' if same else 'DIFFERENT'}" + ("" if same else f"\n   teammate B {a.get(k)}\n   ours  {b.get(k)}"))
EOF
declare -A POL=( [arpit_c4]=$C/pkg_arpit_c4/model_jit.pt [c2a_1200]=$C/pkg_2026-11-27_18-04-07_c2a_1200_c70/model_jit.pt [w1185_FX7g0.5]=$C/ow_p1185_FX7g0.5/model_jit.pt )
run() {
  local L="$1" n="$2"; shift 2
  mkdir -p $O/$L
  [ -f "$O/$L/$n/metrics.json" ] && [ -f "$O/$L/$n/timeseries.npz" ] && return
  ( cd $H/rith && XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONUTF8=1 \
      $PY scripts/eval_scenario_dhav1w.py --policy ${POL[$L]} --name c --out "$O/$L/$n" --heading-hold line \
      --leg-curve measured --no-plot --obs-noise 1 --distance 100 --duration 90 --terrain bars --terrain-height 0.10 "$@" > /dev/null 2>&1 ) &
  while [ "$(jobs -rp | wc -l)" -ge 16 ]; do wait -n; done
}
C0="--payload-kg 10 --com-shift 0 0 0.14"; XF="--payload-kg 10 --com-shift 0.07 0 0.14"
for s in 0 1 2; do
  for c in 2.0 3.0 5.0 6.0; do
    run c2a_1200 "P__c0__cmd${c}__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 $C0
    run c2a_1200 "P__x+7__cmd${c}__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 $XF
    run w1185_FX7g0.5 "P__x+7__cmd${c}__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 $XF
  done
  for c in 2.0 3.0; do
    run arpit_c4 "P__c0__cmd${c}__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 $C0
    run arpit_c4 "P__x+7__cmd${c}__s$s" --seed $s --noise-seed $s --cmd-vel $c 0 0 $XF
  done
done
wait
$PY -W ignore tools/ow_sum.py $O 2>&1 | cut -c1-70 >> $OUT
echo M1CMD_DONE >> $OUT
