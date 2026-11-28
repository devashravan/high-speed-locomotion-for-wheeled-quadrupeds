#!/usr/bin/env bash
# Local chain: free my own evaluation leftovers on Mars, then wrapper batch w3.
cd "D:/inter iit/collab/tools"
bash mars_clean_night.sh 2>&1 | tail -12
bash ws_w3.sh
