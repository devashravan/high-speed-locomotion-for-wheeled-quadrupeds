#!/usr/bin/env bash
# Local: copy the eval plots + tables of the named audit labels from Mars into Desktop\torque_study\<model>\ (the team lead's
# master folder: one sub-folder per model) and write the limit table. Usage: p0_fetch.sh <label> [...]  (labels as on
# Mars under speed/hs_measured, e.g. p0_d2g_1528; the leading "p0_" is dropped in the folder name)
cd "D:/inter iit/collab/tools"
DST="/c/Users/acer/Desktop/torque_study"; mkdir -p "$DST"
LABS="$*"; [ -n "$LABS" ] || { echo "no labels"; exit 1; }
bash mars_cmd.sh "cd claude_stab/speed/hs_measured && tar czf /tmp/claude_p0.tgz \$(for L in $LABS; do find \$L -name '*.png' -o -name '*.csv'; done) \$(for L in $LABS; do echo \$L.log; done) && ls -la /tmp/claude_p0.tgz | cut -c20-60" || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes mars@10.61.0.192:/tmp/claude_p0.tgz /tmp/claude_p0.tgz || exit 1
rm -rf /tmp/claude_p0x; mkdir -p /tmp/claude_p0x; tar xzf /tmp/claude_p0.tgz -C /tmp/claude_p0x
for L in $LABS; do M=${L#p0_}; rm -rf "$DST/$M"; mkdir -p "$DST/$M"; cp -r /tmp/claude_p0x/$L/. "$DST/$M/"; cp /tmp/claude_p0x/$L.log "$DST/$M/eval_log.txt"; echo "$M: $(find "$DST/$M" -name '*.png' | wc -l) plots"; done
OUT=${XT_P0_OUT:-p0_over95.txt}
bash mars_cmd.sh "rm -f /tmp/claude_p0.tgz; cd claude_stab; ~/venvs/dhav/bin/python evalhs/over95_table.py speed/hs_measured $LABS" > $OUT 2>&1
cp $OUT "$DST/limit_table_${OUT%.txt}.txt"
grep -c . $OUT
find "$DST" -maxdepth 3 -type d | head -30
