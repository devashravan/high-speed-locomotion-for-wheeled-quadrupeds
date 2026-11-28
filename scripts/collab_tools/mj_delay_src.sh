#!/usr/bin/env bash
# read-only: how does Mars's mjlab implement actuator delay?
M=$(~/venvs/dhav/bin/python -c "import mjlab, os; print(os.path.dirname(mjlab.__file__))")
echo "mjlab at $M"
grep -rn "delay_update_period\|delay_min_lag\|delay_max_lag\|delay_hold_prob\|delay_per_env" $M --include=*.py | cut -c1-220
echo "=== files"
F=$(grep -rl "delay_min_lag" $M --include=*.py | head -3)
echo $F
for f in $F; do echo "##### $f"; grep -n "delay" $f | head -80; done
D=$(grep -rl "class DelayBuffer" $M --include=*.py | head -1)
echo "##### DelayBuffer: $D"
[ -n "$D" ] && sed -n '1,200p' $D
echo "=== sim dt / decimation in the env"
grep -rn "timestep\|decimation" ~/claude_stab/xterra_loco/mjlab/tasks/velocity/config/dhav1w/env_cfgs.py | head
