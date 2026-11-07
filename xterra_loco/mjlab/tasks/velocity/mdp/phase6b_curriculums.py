"""Phase6b speed curriculum: Phase6's grid exam plus an optional per-cell ceiling.

During DAgger distillation the student is trained on the teacher's actions,
which are only trustworthy up to the speeds the teacher itself earned. The
Phase6b runner stores the teacher's grid as ``env._xt_speed_ceiling`` for the
distillation run; this wrapper keeps every cell at or below it. The student's
own exam can still LOWER a cell (early DAgger falls) and raise it back, but
never past the teacher. The fine-tune runs without a ceiling (up to 9 m/s).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .phase6_curriculums import speed_grid_from_tracking

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def speed_grid_with_ceiling(env: "ManagerBasedRlEnv", env_ids: torch.Tensor, command_name: str,
                            num_bins: int = 4, x_reverse: float = 1.0, **kwargs) -> dict[str, torch.Tensor]:
    out = speed_grid_from_tracking(env, env_ids, command_name, num_bins=num_bins, x_reverse=x_reverse, **kwargs)
    ceil = getattr(env, "_xt_speed_ceiling", None)
    grid_l = env._xt_speed_grid
    if ceil is None or len(ceil) != len(grid_l):
        return out
    g = [min(a, b) for a, b in zip(grid_l, ceil)]
    if g != grid_l:
        env._xt_speed_grid = g
        grid = torch.tensor(g).view(-1, num_bins)
        fleet = float(grid.max())
        env._xt_speed_cap_x = fleet
        term = env.command_manager.get_term(command_name)
        term.cfg.ranges.lin_vel_x = (-min(x_reverse, fleet), fleet)
        term.set_cap_grid(grid)
        gen = env.scene.terrain.cfg.terrain_generator if env.scene.terrain is not None else None
        names = list(gen.sub_terrains.keys()) if gen is not None else ["flat"]
        out["speed_cap_x"] = torch.tensor(fleet)
        for c, n in enumerate(names):
            out[f"cap/{n}/easy"] = torch.tensor(float(grid[c, 0]))
            out[f"cap/{n}/hard"] = torch.tensor(float(grid[c, -1]))
    out["ceiling_max"] = torch.tensor(float(max(ceil)))
    return out
