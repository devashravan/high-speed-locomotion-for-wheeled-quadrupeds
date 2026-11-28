#!/usr/bin/env bash
M=$(~/venvs/dhav/bin/python -c "import mjlab, os; print(os.path.dirname(mjlab.__file__))")
sed -n '196,300p' $M/utils/buffers/delay_buffer.py
echo "##### actuator.py 300-430"
sed -n '300,430p' $M/actuator/actuator.py
echo "##### entity: actuators / reset"
grep -n "def reset\|actuators\|_custom_actuators\|def write_ctrl\|apply_delay\|\.reset(" $M/entity/entity.py | head -40
echo "##### env reset order"
grep -n "def _reset_idx" -A 40 $M/envs/manager_based_rl_env.py | head -70
