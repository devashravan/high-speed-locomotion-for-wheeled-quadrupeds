#!/usr/bin/env bash
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
$PY tools/b1_pairs.py speed/b1_ft 30 b1a_920 b1a_940 b1a_958
$PY tools/b1_pairs.py speed/b1_ft 20 b1a_920 b1a_958
echo "##### training env: what is a self-contact / what terminates (b1a.log)"
grep -a -i "contact\|illegal\|fell\|bad_orientation\|time_out" b1a.log | grep -a "Episode_Termination\|Episode_Reward" | sort | uniq -c | sort -rn | head -5
echo "--- last iteration: terminations and contact-related reward terms"
N=$(grep -a -n "Learning iteration" b1a.log | tail -1 | cut -d: -f1)
tail -n +$N b1a.log | grep -a -i "Episode_Termination\|contact\|collision\|wheel_gap\|gap\|clearance" | head -40
echo "##### sensors / terms in the config"
grep -rn "self_contact\|wheel_gap\|wheel_wheel\|same_side\|ContactSensorCfg(" xterra_loco/mjlab/tasks/velocity/config/dhav1w/*.py xterra_loco/mjlab/tasks/velocity/mdp/*.py | cut -c1-230 | head -60
