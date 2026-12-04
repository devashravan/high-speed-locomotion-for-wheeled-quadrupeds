#!/usr/bin/env bash
# Laptop (autopilot 4 Dec ~16:40, team lead: "give me a good checkpoint without these weaknesses"): m36b = m36a's recipe
# straight from m35 @6698 (no m36 release detour): teacher rt3r25 on ALL unloaded rough rows at full weight, rough cohort
# 3.5-7, 300 updates (6700, 6800, 6900, final 6997). Checks at 6800 / 6900 / 6997 after m36a's checks finish.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
sed -e 's/_m36a/_m36b/g; s/m36a_/m36b_/g; s/M36A_C/M36B_C/g; s/m36a\.log/m36b.log/g' m36a_check.sh > m36b_check.sh
sed -e 's/_m36a/_m36b/g; s/A=m36a_/A=m36b_/; s/M36AR_/M36BR_/' m36a_rules.sh > m36b_rules.sh
grep -c m36b m36b_check.sh m36b_rules.sh
scp -q -i "$K" m36b_check.sh $M:claude_stab/obj5/
cat > /tmp/m36bgo.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; cd $H/m16p
df -Pm / | tail -1
bash $H/obj5/m36_setup.sh go m36b checkpoints/m35/model_6698.pt $H/ckpt/pkg_rt3r25/final.pt "random_rough:19,obstacles:19" "" "" "3.5,7.0" 300 "" 2>&1 | grep -v "^[<>]\|^---" | tail -4
grep -n "STAGE_RESUME\|STAGE_ITERS\|XT_M36_REL\|XT_M36_ROUGH_W" train/stages/m36b.env
cd $H/obj5
tmux new -d -s claude_m36bchk "cd $H/obj5; until grep -q M36A_C6996_EXIT m36a_c6996.log 2>/dev/null; do sleep 30; done; for it in 6800 6900 6997; do bash m36b_check.sh \$it; done"
tmux ls | grep claude
EOF
scp -q -i "$K" /tmp/m36bgo.sh $M:claude_stab/obj5/m36bgo.sh
ssh -T -i "$K" $M "bash \$HOME/claude_stab/obj5/m36bgo.sh"
