"""rl_ownfast stage r7t (1 Dec 2026): r6's teachers plus r5's per-delay mid-speed teacher, recalibrated on the new base.

Owner: r6a2 @70 still tracks 3 - 5.5 m/s commands 0.25 - 0.45 m/s slow at 0 ms delay (and 0.4 fast at 5.5 with 15 - 30
ms). r6 did not re-apply r5t's labels because its anchor was r5t; here the anchor is r6a2 @70 and the table
(XT_R5_CAL) is measured on r6a2 @70, so the teacher is again "the base at the command at which the base itself runs
the requested speed, for this env's delay". Settings that differ from r5t are set by the launcher: band 2.75 - 6.0
including sprint-set rows (XT_R5_SPRINT=1), row weight XT_R5_W.

Label order per row (R6 -> R5 -> R3): r3 labels, then the mid-speed teacher on straight settled rows (r5_bc), then the
lateral / reverse teachers on their own rows and the hip hold added on top (r6_bc). Mid rows are straight and lateral
rows are not, so the two teachers never meet on one row.
"""

from __future__ import annotations

from xterra_loco.mjlab.rl.r5_bc import R5BCPPO
from xterra_loco.mjlab.rl.r6_bc import R6BCPPO


class R7BCPPO(R6BCPPO, R5BCPPO):
    pass
