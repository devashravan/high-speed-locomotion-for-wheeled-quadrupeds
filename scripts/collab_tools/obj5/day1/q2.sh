R=~/claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
for r in m37a m38 m39 m40 m40k; do d=$(ls -d $R/*_$r | tail -1); echo "## $d"; ls $d | tr '\n' ' '; echo; du -sh $d; ls $d/params 2>/dev/null | tr '\n' ' '; echo; done
ls ~/claude_stab/m16p/train/stages/ | grep -E "m37|m38|m39|m40" | tr '\n' ' '; echo
ls ~/claude_stab/m16p/checkpoints/teachers/ | tr '\n' ' '; echo
cd ~/claude_stab/obj5/hw2; ls -la --time-style=+%m-%d *.jsonl | awk '$6=="12-05"{s+=$5; n++} END {print n" jsonl today, "s/1e6" MB"}'
ls --time-style=+%m-%d -la *.jsonl | awk '$6=="12-05"{print $7}' | tr '\n' ' '; echo
ls ~/claude_stab/ckpt | grep -E "m36b_ff04|m36b_g04|m37a|m38|m39|m40|d1b|m36b_f0|m36b_j" | tr '\n' ' '; echo
ls ~/claude_stab/obj5/zero5_*.json | xargs ls -la --time-style=+%m-%d | awk '$6=="12-05"{print $7}' | tr '\n' ' '; echo
md5sum ~/claude_stab/m16p/xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py ~/claude_stab/m16p/xterra_loco/mjlab/rl/joint_bc.py ~/claude_stab/m16p/xterra_loco/mjlab/actuator/measured_leg.py
ls ~/claude_stab/obj5/day1 | tr '\n' ' '
