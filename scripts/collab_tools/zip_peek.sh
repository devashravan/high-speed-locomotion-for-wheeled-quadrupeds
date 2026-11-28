#!/usr/bin/env bash
# Local, read-only: is the teammate zip on the Desktop the one tested on 27 Nov, and is the Desktop eval script the one
# my runnable copy (collab/evalhs) was built from?
D="/c/Users/acer/Desktop"
sha256sum "$D/a10_200.zip" "$D/umang-eval/a10_200.zip" 2>&1 | cut -c1-110
ls -la --time-style=long-iso "$D/a10_200.zip" "$D/umang-eval/a10_200.zip" 2>&1 | cut -c1-140
unzip -l "$D/a10_200.zip" | tail -25
echo "--- eval script vs collab/evalhs copy"
ls -la --time-style=long-iso "$D/eval_policy_dhav1w.py" "$D/eval_hs_dhav1w.sh" "/d/inter iit/collab/evalhs/scripts/eval_policy_dhav1w.py" | cut -c1-150
diff <(tr -d '\r' < "$D/eval_policy_dhav1w.py") <(tr -d '\r' < "/d/inter iit/collab/evalhs/scripts/eval_policy_dhav1w.py") | head -40
echo "diff lines: $(diff <(tr -d '\r' < "$D/eval_policy_dhav1w.py") <(tr -d '\r' < "/d/inter iit/collab/evalhs/scripts/eval_policy_dhav1w.py") | wc -l)"
grep -n "leg-curve\|over95\|0\.95\|98" "$D/eval_policy_dhav1w.py" | head -20
