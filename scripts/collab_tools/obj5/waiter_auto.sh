#!/usr/bin/env bash
# Laptop (autopilot): print each pending checkpoint's Mars gates (vs m35 @6698) and laptop motor rules as they land:
# m36a 6900, 6996; m36b 6800, 6900, 6997.
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
echo "armed $(date +%H:%M:%S)"
JOBS="m36b:6900:M36B m36b:6997:M36B m36c:7100:M36C m36c:7200:M36C m36c:7295:M36C"
done_g=""; done_r=""
while true; do
  left=0
  for j in $JOBS; do
    r=${j%%:*}; rest=${j#*:}; it=${rest%%:*}; tag=${rest#*:}
    if [[ "$done_g" != *"$r$it "* ]]; then
      left=1
      if ssh -i "$K" -o ConnectTimeout=10 $M "grep -q ${tag}_C${it}_EXIT claude_stab/obj5/${r}_c$it.log" 2>/dev/null; then
        scp -q -i "$K" $M:claude_stab/obj5/zero5_${r}_$it.json .
        echo "=== GATES $r @$it vs m35 @6698 $(date +%H:%M)"; XT_LABEL=${r}_$it "$PYV" m36_gates.py $it m35_6698x | grep -v "^  PASS"
        done_g="$done_g$r$it "
      fi
    fi
    if [[ "$done_r" != *"$r$it "* ]]; then
      left=1
      if grep -q "${tag}R_${it}_DONE" ${r}_rules$it.txt 2>/dev/null; then
        echo "=== MOTOR RULES $r @$it"; grep "PASS\|FAIL\|100 m" ${r}_rules$it.txt | sed 's/any wheel.*//' | cut -c1-120
        done_r="$done_r$r$it "
      fi
    fi
  done
  for it in 7100 7200 7295; do if [[ "$done_x" != *"$it "* ]] && ssh -i "$K" $M "grep -q EXT_EXIT claude_stab/obj5/ext_m36c_$it.log" 2>/dev/null; then scp -q -i "$K" $M:claude_stab/obj5/zero5_x_m36c_$it.json .; echo "=== 108-run blocks / push m36c @$it"; "$PYV" ext_report.py "m35@6698=m35_6698:x_m35_6698" "m36a@6996=m36a_6996:x_m36a_6996" "m36c@$it=m36c_$it:x_m36c_$it"; done_x="$done_x$it "; fi; done
  [ $left = 0 ] && [[ "$done_x" == *"7295 "* ]] && break
  sleep 60
done
echo AUTO_WAITER_DONE
