#!/usr/bin/env bash
# 27 Nov night (the team lead: "if mars runs out of storage just clear it"): remove tonight's raw per-run test folders; tables
# (speed/*.txt), summaries, packages and training runs stay.
cd $HOME/claude_stab/speed
echo "before: $(df -h / | tail -1)"
rm -rf b1_ft b2_ft b2_push b3_ft b1_lpf b1_delay b1_diag h_abl um_push a1_s0 a1_stops s0_sweep/b1* s0_sweep/b2* 2>/dev/null
for d in deva_sweep/gh_*; do
  [ -d "$d" ] || continue
  b=$(basename $d); for f in summary.md summary.csv; do [ -f $d/$f ] && cp $d/$f summaries/${b}_$f; done; rm -rf "$d"
done
echo "after:  $(df -h / | tail -1)"
