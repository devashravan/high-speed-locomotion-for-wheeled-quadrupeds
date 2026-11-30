"""Phase16e checks (CPU, no simulation): config, rough-tile lift reference, speed floors.

    python scripts/test_phase16e.py

1. The Phase16e env / runner configs build: blocks speed floor 3 m/s, blocks share 0.14, blocks payload
   0.15, full terrain mix from iteration 0, 11 cm rough-tile lift in the gait / knee terms, leg speed
   reserve -3 from 0.8; 1000 iterations.
2. ``lifted_reference``: an 11 cm lift raises the swing foot (calf folds more) vs 6 cm, stance unchanged.
3. ``_apply_floors``: a 0.8 m/s blocks limit is lifted to the floor, other tiles untouched.
Prints PASS as the last line.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def check_cfg() -> None:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import phase3_stage
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16e_env_cfg import dhav1w_phase16e_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16e_rl_cfg import dhav1w_phase16e_runner_cfg

    cfg = dhav1w_phase16e_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    assert R["gait_imitation"].func.__name__ == "gait_imitation16e" and R["gait_imitation"].params["lift_rough"] == 0.11
    assert R["knee_imitation"].func.__name__ == "knee_imitation16e"
    assert R["leg_speed_reserve"].weight == -3.0 and R["leg_speed_reserve"].params["u0"] == 0.8
    sp = cfg.curriculum["speed_levels"]
    assert sp.func.__name__ == "speed_cells16e" and sp.params["floor_by_terrain"] == {"blocks": 3.0}
    ts = cfg.curriculum["terrain_sampler"].params
    assert abs(ts["base_shares"]["blocks"] - 0.14) < 1e-9 and ts["sprint_shares"] is None
    assert cfg.events["sweep_payload"].params["prob_by_terrain"]["blocks"] == 0.15
    for k in ("yaw_follow", "walk_track", "support_centre", "knee_activity"):     # Phase16d kept
        assert k in R, k
    rl = dhav1w_phase16e_runner_cfg(stage=phase3_stage())
    import os
    assert rl.max_iterations == int(os.environ.get("XT16E_ITERS", 1000)) and rl.actor.class_name.endswith("BackWalkCapMirrorModel")
    print(f"[16e] config ok: {len(R)} terms, blocks floor 3.0, share {ts['base_shares']['blocks']} "
          f"(flat {ts['base_shares']['flat']:.2f}), payload on blocks 0.15, {rl.max_iterations} iterations")


def check_lift() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase8 import leg_fk
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16e import lifted_reference

    q0 = torch.tensor([0.65, 0.65, 0.87, 0.87]), torch.tensor([-1.33, -1.33, -1.33, -1.33])
    x0, z0 = leg_fk(*q0)
    legs = {"x0": x0, "z0": z0, "hip0": torch.zeros(4), "offsets": torch.tensor([0.0, 0.5, 0.5, 0.0])}
    term = SimpleNamespace(_legs=lambda: legs, cfg=SimpleNamespace(duty=0.5, stride_max=0.40, swing_lift=0.05))
    v = torch.tensor([4.0, 4.0])
    f = torch.tensor([2.5, 2.5])
    vw = torch.tensor([3.27, 3.27])
    ph_swing = torch.full((2,), 2 * torch.pi * 0.75)       # leg 0 mid-swing
    lo = lifted_reference(term, v, ph_swing, f, 0.08, torch.tensor([0.06, 0.06]), 1.0, vw)
    hi = lifted_reference(term, v, ph_swing, f, 0.08, torch.tensor([0.11, 0.11]), 1.0, vw)
    _, z_lo = leg_fk(lo[0, 0, 1], lo[0, 0, 2])
    _, z_hi = leg_fk(hi[0, 0, 1], hi[0, 0, 2])
    assert float(z_hi - z_lo) > 0.04, (float(z_lo), float(z_hi))
    ph_st = torch.full((2,), 2 * torch.pi * 0.25)            # leg 0 mid-stance
    a = lifted_reference(term, v, ph_st, f, 0.08, torch.tensor([0.06, 0.06]), 1.0, vw)
    b = lifted_reference(term, v, ph_st, f, 0.08, torch.tensor([0.11, 0.11]), 1.0, vw)
    assert torch.allclose(a[:, 0], b[:, 0])
    print(f"[16e] lift ok: mid-swing foot {float(z_hi - z_lo) * 100:.1f} cm higher with the rough lift; stance unchanged")


def check_floor() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16e import _apply_floors

    env = SimpleNamespace(_xt_speed_grid=[6.25, 0.8, 4.0])
    ch = _apply_floors(env, ["flat", "blocks", "steps"], {"blocks": 3.0})
    assert ch and env._xt_speed_grid == [6.25, 3.0, 4.0], env._xt_speed_grid
    print(f"[16e] floor ok: {env._xt_speed_grid}")


def main() -> None:
    check_cfg()
    check_lift()
    check_floor()
    print("PASS")


if __name__ == "__main__":
    main()
