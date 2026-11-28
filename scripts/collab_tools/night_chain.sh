#!/usr/bin/env bash
# Run step 1f then the donor audit, one after the other; then print both.
cd $HOME/claude_stab
bash tools/y4_step1f.sh
bash tools/donor_audit.sh
echo CHAIN_DONE > speed/night_chain.done
