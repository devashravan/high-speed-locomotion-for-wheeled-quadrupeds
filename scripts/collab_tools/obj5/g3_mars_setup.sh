#!/usr/bin/env bash
# Laptop -> Mars: evaluator copy rith_g3 (= rith_slope + gear-3 hook), g3_takeover.py, pattern, CMA script; smoke test.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" $M "cd ~/claude_stab && rm -rf rith_g3 && cp -r rith_slope rith_g3 && mkdir -p obj5/g3/tmp"
scp -q -i "$K" "/d/inter iit/rith-eval-local/scripts/g3_takeover.py" $M:claude_stab/rith_g3/scripts/
scp -q -i "$K" patch_g3_mars.py g3_cma.py $M:claude_stab/obj5/
scp -q -i "$K" g3/m36b_w34.json $M:claude_stab/obj5/g3/
ssh -T -i "$K" $M "cd ~/claude_stab/obj5 && ~/venvs/dhav/bin/python patch_g3_mars.py ~/claude_stab/rith_g3/scripts && \
  ~/venvs/dhav/bin/python -c 'import ast; ast.parse(open(\"/home/mars/claude_stab/rith_g3/scripts/eval_obj4.py\").read()); print(\"parses\")' && \
  timeout 900 ~/venvs/dhav/bin/python g3_cma.py smoke A 0.57 1 2 0 && cat g3/smoke.log"
