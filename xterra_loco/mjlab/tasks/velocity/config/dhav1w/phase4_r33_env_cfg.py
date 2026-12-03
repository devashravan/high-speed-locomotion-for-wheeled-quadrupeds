"""Plan 39 R33 (4 Dec 2026): r14d @89 adapted to the organisers' 33-35 rad/s wheel.

r14d's own task (phase4_r9_env_cfg.r9_env_cfg, the R14 trainer) plus the ``wheel_plant`` reset event at the endpoint
from the first update (no ramp; Codex round 2: r14d already runs at 33-35 rad/s, a short run must train there): free
spin W in [33, 35], damping / weaker-motor split as in W33, XT_W33_HEDGE of the robots in (35, 40].
"""

from __future__ import annotations

import os

from mjlab.managers import EventTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import wheel_plant

from .phase4_r9_env_cfg import r9_env_cfg, r14_runner_cfg


def r33_env_cfg(play: bool = False):
    cfg = r9_env_cfg(play)
    if play:
        return cfg
    cfg.events["wheel_plant"] = EventTermCfg(
        func=wheel_plant,
        mode="reset",
        params={"w_start": (33.0, 35.0), "w_end": (33.0, 35.0), "ramp_iters": 1, "steps_per_iter": 48,
                "hedge_frac": float(os.environ.get("XT_W33_HEDGE", "0.15")), "hedge_range": (35.0, 40.0)},
    )
    return cfg


def r33_runner_cfg():
    cfg = r14_runner_cfg()
    cfg.run_name = "r33"
    return cfg
