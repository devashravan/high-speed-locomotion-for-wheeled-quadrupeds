#!/usr/bin/env bash
# Local: stop MY running D2 training on Mars (tmux claude_d5, run name given) and confirm its process is gone.
# Only the process whose command line carries "--run_name <run>" under ~/claude_stab is touched. Usage: d5_stop.sh <run>
cd "D:/inter iit/collab/tools"
RN=${1:?run}
bash mars_cmd.sh "tmux kill-session -t =claude_d5 2>/dev/null; sleep 3; for p in \$(pgrep -u \$USER -f 'train[.]py.*--run_name $RN( |\$)'); do echo \"killing \$p\"; kill \$p; done; sleep 3; pgrep -u \$USER -af 'train[.]py.*--run_name $RN( |\$)' | cut -c1-120; echo \"left: \$(pgrep -u \$USER -fc 'train[.]py.*--run_name $RN( |\$)')\"; grep -ac 'Learning iteration' claude_stab/$RN.log; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader"
