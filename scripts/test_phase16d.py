"""Phase16d checks (CPU, no simulation): config, signed walking wheel cap, export.

    python scripts/test_phase16d.py [--jit logs/.../model_N_jit.pt]

1. The Phase16d env / runner configs build: backward lane, line-hold lane, yaw_follow, walk tracking, support centre, knee terms,
   7 m/s ceiling on every terrain, wheel cost from 36 / CaT 38.5, BackWalkCapMirrorModel.
2. The cap: 4 rad/s up to 1.5 m/s, 38 from 3.0 m/s, >= 15 rad/s backward.
3. With ``--jit``: wheel targets stay under the cap for the COMMANDED vx written into the observation
   (-1, 1, 2, 3, 5 m/s), and backward may use >= 10 rad/s.
Prints PASS as the last line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def check_cfg() -> None:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import phase3_stage
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16d_env_cfg import dhav1w_phase16d_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16d_rl_cfg import dhav1w_phase16d_runner_cfg

    cfg = dhav1w_phase16d_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    for k in ("yaw_follow", "straight_line_hold", "walk_track", "support_centre", "knee_activity", "knee_imitation", "wheel_walk_excess",
              "gait_imitation", "behind_hip", "front_support", "wheel_overspeed", "wheel_cat"):
        assert k in R, k
    assert R["gait_imitation"].func.__name__ == "gait_imitation16d"
    assert R["wheel_walk_excess"].func.__name__ == "wheel_walk_excess16d"
    assert R["behind_hip"].params["rear_back"] <= 0.08 + 1e-9
    assert R["wheel_overspeed"].params["soft"] == 36.0 and R["wheel_cat"].params["hard"] == 38.5
    sp = cfg.curriculum["speed_levels"].params
    assert sp["x_max_by_terrain"] == {"*": 7.0}, sp["x_max_by_terrain"]
    tw = cfg.commands["twist"]
    assert type(tw).__name__ == "Phase16dVelocityCommandCfg" and tw.rel_back_envs > 0.0
    assert tw.rel_line_envs > 0.0 and tw.line_wz_max == 1.0 and tw.turn_vx_max >= 4.0
    rl = dhav1w_phase16d_runner_cfg(stage=phase3_stage())
    assert rl.actor.class_name.endswith("BackWalkCapMirrorModel"), rl.actor.class_name
    assert rl.actor.walk_wheel == 4.0 and rl.actor.walk_v0 == 1.5 and rl.actor.walk_v1 == 3.0
    print(f"[16d] config ok: {len(R)} terms, x_max {sp['x_max_by_terrain']}, back lane {tw.rel_back_envs}, "
          f"line lane {tw.rel_line_envs}, turn lane to {tw.turn_vx_max} m/s, "
          f"rear_back {R['behind_hip'].params['rear_back']}, {rl.max_iterations} iterations")


def cap_np(vx: float) -> float:
    r = min(max((abs(vx) - 1.5) / 1.5, 0.0), 1.0)
    c = 4.0 + 34.0 * r
    return max(c, 15.0) if vx < 0 else c


def check_cap() -> None:
    from xterra_loco.mjlab.rl.phase16d_model import walk_cap_signed
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16d import walk_cap16d

    v = torch.tensor([-2.0, -1.0, 0.0, 1.0, 1.5, 2.25, 3.0, 6.0])
    want = torch.tensor([cap_np(x) for x in v.tolist()])
    c_model = walk_cap_signed(v, 38.0, 4.0, 1.5, 3.0, 15.0, torch.tensor(1.0))
    c_env = walk_cap16d(v)
    assert torch.allclose(c_model, want) and torch.allclose(c_env, want), (c_model, c_env, want)
    print(f"[16d] cap ok: {dict(zip(v.tolist(), [round(x, 1) for x in want.tolist()]))} rad/s")


def check_jit(path: str) -> None:
    m = torch.jit.load(path, map_location="cpu").eval()
    col = int(m.policy_idx[int(m.cmd_cols[0])])
    torch.manual_seed(0)
    worst = {}
    for vx in (-1.0, 1.0, 2.0, 3.0, 5.0):
        cap = cap_np(vx)
        hi = 0.0
        for _ in range(50):
            x = torch.randn(1, int(m.m_obs_idx.numel())) * 0.5
            x[0, col] = vx
            with torch.no_grad():
                a = m(x)
            hi = max(hi, float(a[0, [3, 7, 11, 15]].abs().max()) * 5.0)
        assert hi <= cap + 1e-3, (vx, hi, cap)
        worst[vx] = (round(hi, 1), round(cap, 1))
    print(f"[16d] jit ok: commanded vx -> (worst wheel target, cap) rad/s {worst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jit", default=None)
    a = ap.parse_args()
    check_cfg()
    check_cap()
    if a.jit:
        check_jit(a.jit)
    print("PASS")


if __name__ == "__main__":
    main()
