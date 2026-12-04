#!/usr/bin/env bash
# Mars: key lines of the m30 smoke log (setup, termination shares and the failure cost per iteration).
cd ~/claude_stab/m16p
tr '\r' '\n' < m30smoke.log > /tmp/m30smk.txt
grep -a "INFO\] m30\|full resume\|posture teacher\|Traceback\|Error" /tmp/m30smk.txt | head -12
echo "--- per iteration"
for k in "c1_calf_hip:" "b1_contact:" "b1_contact_fail:" "m30_flex:" "limb_contact:" "d2_frac_pteach" "m30_flex_over_share" "m30_flex_excess"; do
  echo "$k $(grep -a "$k" /tmp/m30smk.txt | awk '{printf " %s", $NF}')"
done
