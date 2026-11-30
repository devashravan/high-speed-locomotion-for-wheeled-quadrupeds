"""rl_ownfast stage r9s (1 Dec 2026, night): dash speed from r7t2 @70 (plans/rl_ownfast/29_*.md, 30_*.md).

R6BCPPO (r7t2's lateral teacher, hip hold off by the launcher) plus R4BCPPO's sprint teacher: a stateless wrapper of
the base (XT_R4_SPRINT_JIT, e.g. the stride gain or the launch boost measured in the no-training probes) is the label
on flat, unloaded, straight rows whose six history frames all command more than XT_R4_CX (6.5 here, i.e. the dash
commands of the sprint cohort only). No mid-speed teacher (r5): the anchor r7t2 @70 already carries that tracking,
as in r8s / r8l. MRO: R9s -> R6 -> R4 -> R3, so the sprint labels are set before r6's lateral rows (never straight).
"""

from __future__ import annotations

import os

from xterra_loco.mjlab.rl.r4_bc import R4BCPPO
from xterra_loco.mjlab.rl.r6_bc import R6BCPPO
from xterra_loco.mjlab.rl.r7_bc import R7BCPPO


class R9sBCPPO(R6BCPPO, R4BCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._r9_w = float(os.environ.get("XT_R9_W", "1.0"))      # sprint row weight (R4 sets 1.0); plan 30 arm B: 3
        print(f"[INFO] R9sBCPPO: sprint row weight {self._r9_w}")

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        rows = sets.get("r4_sprint_teach")
        if rows is not None and self._r9_w != 1.0 and bool(rows.any()):
            W = W.clone()
            W[rows] = W[rows] * self._r9_w
        self._r9_frac = float(rows.float().mean()) if rows is not None else 0.0
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        self._r9_frac = float("nan")
        out = super().update()
        out["r9s_sprint_rows"] = self._r9_frac          # share of rows with the sprint label, last minibatch
        return out


class R9tBCPPO(R7BCPPO, R4BCPPO):
    """r9t (plan 30, round 2): r7t2's own trainer (r6 lateral teacher + r5 per-delay mid-speed teacher, same table) plus
    the r4 sprint teacher. r9s dropped r5 and the mid-speed rms drifted (0.068 / 0.037 -> 0.077 / 0.049 at 15 / 20 ms,
    the same drift as r8s, which has no sprint teacher), so the mid rows keep r7t2's labels here. MRO R7 -> R6 -> R5 ->
    R4 -> R3: R5's rows (newest command < 6.5) and R4's (all six frames > XT_R4_CX = 6.49) are disjoint."""

    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._r9_w = float(os.environ.get("XT_R9_W", "1.0"))
        print(f"[INFO] R9tBCPPO: sprint row weight {self._r9_w}")

    def _r1_weights(self, obs):
        W, tgt, sets = super()._r1_weights(obs)
        rows = sets.get("r4_sprint_teach")
        if rows is not None and self._r9_w != 1.0 and bool(rows.any()):
            W = W.clone()
            W[rows] = W[rows] * self._r9_w
        self._r9_frac = float(rows.float().mean()) if rows is not None else 0.0
        return W, tgt, sets

    def update(self) -> dict[str, float]:
        self._r9_frac = float("nan")
        out = super().update()
        out["r9s_sprint_rows"] = self._r9_frac
        return out
