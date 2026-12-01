#!/usr/bin/env bash
# Local chain (30 Nov, NO training): chain66's gate parts were served from cache (same label), so redo the whole gate of
# s3d @2270 under the flipped braking law with a fresh label: package copy pkg_s3dm_2270_c70 (same files), label s3dm_2270.
# Outputs: p1_s3dm_2270.txt, ey_s3dm_2270.txt, night_d12_s3dm_2270.txt, s3g_ym_d70m.txt, s3g_brake_d70m.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && rm -rf ckpt/pkg_s3dm_2270_c70 && cp -r ckpt/pkg_s3d_2270_c70 ckpt/pkg_s3dm_2270_c70 && cmp ckpt/pkg_s3d_2270_c70/model_jit.pt ckpt/pkg_s3dm_2270_c70/model_jit.pt && echo mirror > LEG_BRAKE_DEFAULT && echo package+flag ok" || exit 1
bash s3_gate.sh s3dm 2270 > /dev/null 2>&1
for f in ym brake; do cp s3g_$f.txt s3g_${f}_d70m.txt; done
XT_HOST=mars bash mars_cmd.sh "rm -f claude_stab/LEG_BRAKE_DEFAULT; grep -l 'XT_LEG_BRAKE=mirror' -r claude_stab/speed --include=*.log 2>/dev/null | grep -c s3dm; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
grep -a "measured\|fails:\|over all\|selfcol" night_d12_s3dm_2270.txt | cut -c1-200
echo CHAIN67_DONE > chain67_done.txt; echo CHAIN67_DONE
