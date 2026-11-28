#!/usr/bin/env bash
# Local chain: free Mars space (tonight's intermediate checkpoints of screened / parked runs + cached dash traces of
# labels other than the base; tables are on the laptop and the traces can be regenerated), then screen e1's late
# checkpoints, then wrapper batch w5. One evaluator batch at a time.
cd "D:/inter iit/collab/tools"
bash mars_space.sh prune 2>&1 | tail -6
bash mars_cmd.sh 'cd claude_stab/speed; find d1 -name timeseries.npz ! -path "*d2g013509_1528*" -delete; find d1 d2 -name "*.log" -size -300k -delete 2>/dev/null; df -Pm / | awk "NR==2 {print \$4 \" MB free after traces\"}"'
XT_JOBS=8 bash e_screen.sh e1 1700 1770 > night_es_e1_late.txt 2>&1; cp es_e1.txt es_e1_late.txt; cat night_es_e1_late.txt
bash ws_w5.sh
