#!/usr/bin/env bash
# Laptop: launch m36a on Mars (team lead 4 Dec ~16:10: "on 10 cm blocks current speed is okay, just minimise the falls").
# Resume m36 @6797; teacher rt3r25 on ALL unloaded rough rows at full weight (no release); rough cohort 3.5-7; 200 updates.
# Gate batteries at 6900 and the final 6996 (m36a_check.sh), laptop motor rules (m36a_rules.sh).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
sed -e 's/_m36/_m36a/g; s/m36_\$IT/m36a_$IT/g; s/m36_\${IT}/m36a_${IT}/g; s/pkg_m36_/pkg_m36a_/g; s/M36_C/M36A_C/g; s/m36_c\$IT/m36a_c$IT/g; s/m36\.log/m36a.log/g' m36_check.sh > m36a_check.sh
sed -e 's/_m36/_m36a/g; s/A=m36_\$IT/A=m36a_$IT/; s/M36R_/M36AR_/' m36_rules.sh > m36a_rules.sh
grep -n "m36" m36a_check.sh | head -8
scp -q -i "$K" m36_setup.sh m36a_check.sh zero5.py $M:claude_stab/obj5/
cat > /tmp/m36ago.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; cd $H/m16p
mkdir -p checkpoints/m36
cp -n logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_15-48-33_m36/model_6797.pt checkpoints/m36/model_6797.pt
md5sum logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_15-48-33_m36/model_6797.pt checkpoints/m36/model_6797.pt
df -Pm / | tail -1
bash $H/obj5/m36_setup.sh go m36a checkpoints/m36/model_6797.pt $H/ckpt/pkg_rt3r25/final.pt "random_rough:19,obstacles:19" "" "" "3.5,7.0" 200 "" 2>&1 | grep -v "^[<>]\|^---" | tail -8
cd $H/obj5
tmux new -d -s claude_m36achk "cd $H/obj5; until grep -q M36_C6797_EXIT m36_c6797.log 2>/dev/null; do sleep 30; done; for it in 6900 6996; do bash m36a_check.sh \$it; done"
tmux ls | grep claude
EOF
scp -q -i "$K" /tmp/m36ago.sh $M:claude_stab/obj5/m36ago.sh
ssh -T -i "$K" $M "bash \$HOME/claude_stab/obj5/m36ago.sh"
(bash m36a_rules.sh 6900 > m36a_rules6900.txt 2>&1; bash m36a_rules.sh 6996 > m36a_rules6996.txt 2>&1) &
sleep 1; echo laptop rules queued
