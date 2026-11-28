#!/usr/bin/env bash
# Local: run e6 = e5 continued from its cleaner checkpoint 1940 with the SMALLER front trim of the fine search
# (tools/ws_w6.txt f2c2r8c10 on 1528: rear thigh +0.08, rear knee -0.10, front thigh +0.02, front knee -0.02 rad:
# peak 6.099 / 6.128, gaps 269.9 / 200.7 mm, no self-contact), still only on flat tiles with an unloaded robot.
# Why: e5 (front 0.03) reached 6.066-6.071 / 6.121-6.127 but its flat wheel gap fell to 260.0-260.9 mm (base 262.0)
# and the last checkpoint had 1 self-contact of 12 at 30 ms. 10 warm-up + 100 actor updates.
cd "D:/inter iit/collab/tools"
export XT_E5_RUN=e6 XT_E5_FROM=e5/model_1940.pt XT_E5_ROFF=0.08,-0.10,0.02,-0.02 XT_E5_ITERS=110
bash d5_run_e5.sh
