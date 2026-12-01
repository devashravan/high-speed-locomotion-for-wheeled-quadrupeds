#!/usr/bin/env bash
# Local, read-only on Mars: fetch the evaluator sources that produced every Mars number of 26-30 Nov
# (~/claude_stab/evalhs/scripts/*.py and *.sh) into collab/tools/mars_evalsrc/, and show where the motor law lives.
# Nothing is written on Mars except one tar in /tmp (removed again).
D="/d/inter iit/collab/tools"; cd "$D" || exit 1
SSH="ssh -i $HOME/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30 mars@10.61.0.192"
$SSH 'cd ~/claude_stab/evalhs/scripts && ls -la *.py *.sh 2>/dev/null | awk "{print \$5, \$6, \$7, \$8, \$9}" | head -40; echo "--- LEG_BRAKE / leg-curve:"; grep -n "LEG_BRAKE\|leg-curve\|leg_curve" *.py | cut -c1-170 | head -30; tar czf /tmp/claude_evalsrc.tgz *.py *.sh 2>/dev/null; ls -la /tmp/claude_evalsrc.tgz | awk "{print \$5}"'
rm -rf mars_evalsrc; mkdir -p mars_evalsrc
scp -q -i "$HOME/.ssh/mars_claude" -o BatchMode=yes mars@10.61.0.192:/tmp/claude_evalsrc.tgz mars_evalsrc/src.tgz || { echo "SCP FAILED"; exit 1; }
$SSH 'rm -f /tmp/claude_evalsrc.tgz'
( cd mars_evalsrc && tar xzf src.tgz && rm -f src.tgz && ls | wc -l )
echo "--- differs from the local collab/evalhs copy:"
for f in mars_evalsrc/*.py; do b=$(basename "$f"); [ -f "../evalhs/scripts/$b" ] && { cmp -s "$f" "../evalhs/scripts/$b" || echo "DIFF $b"; } || echo "ONLY-MARS $b"; done
echo "--- differs from own-fast/scripts:"
for f in mars_evalsrc/*.py; do b=$(basename "$f"); [ -f "/d/inter iit/own-fast/scripts/$b" ] && { cmp -s "$f" "/d/inter iit/own-fast/scripts/$b" && echo "SAME $b" || echo "DIFF $b"; } || echo "NOT-IN-OWN-FAST $b"; done
echo EVALSRC_DONE
