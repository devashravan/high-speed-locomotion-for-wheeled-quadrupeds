"""Phase16c checks (CPU, no simulation): config, walking wheel cap, export.

    python scripts/test_phase16c.py [--jit logs/.../model_N_jit.pt]

1. The Phase16c env / runner configs build: walking terms, 6.5 m/s ceiling on every terrain,
   low-speed lane, WalkCapMirrorModel + WalkPPO.
2. The walking cap: 3 rad/s up to 2 m/s, 38 rad/s from 3.5 m/s, blended by walk_mix.
3. With ``--jit`` (an export whose walk_mix is 1, e.g. a run past the ramp): wheel targets stay
   under the cap for the COMMANDED speed written into the observation (1, 2, 3, 5 m/s).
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
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16c_env_cfg import dhav1w_phase16c_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16c_rl_cfg import dhav1w_phase16c_runner_cfg

    cfg = dhav1w_phase16c_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    for k in ("wheel_walk_excess", "gait_imitation", "gait_clock_contact", "wheel_air_time", "wheel_overspeed",
              "pitch_band", "hip_abs", "nose_cat", "wheel_cat", "turn_shake"):
        assert k in R, k
    assert R["gait_imitation"].func.__name__ == "gait_imitation16c"
    assert R["wheel_air_time"].params["v0"] <= 0.3
    xm = cfg.curriculum["speed_levels"].params["x_max_by_terrain"]
    assert xm == {"*": 6.5}, xm
    tw = cfg.commands["twist"]
    assert tw.rel_lowspeed_envs >= 0.2 and tw.lowspeed_range[1] >= 2.0
    rl = dhav1w_phase16c_runner_cfg(stage=phase3_stage())
    assert rl.actor.class_name.endswith("WalkCapMirrorModel") and rl.algorithm.class_name.endswith("WalkPPO")
    print(f"[16c] config ok: {len(R)} terms, x_max {xm}, low-speed lane {tw.rel_lowspeed_envs} "
          f"{tw.lowspeed_range}, walk ramp {rl.algorithm.walk_ramp_updates} updates")


def check_cap() -> None:
    from xterra_loco.mjlab.rl.phase16c_model import walk_cap

    mix1, mix0 = torch.tensor(1.0), torch.tensor(0.0)
    v = torch.tensor([0.0, 1.0, 2.0, 2.75, 3.5, 6.0])
    c1 = walk_cap(v, 38.0, 3.0, 2.0, 3.5, mix1)
    c0 = walk_cap(v, 38.0, 3.0, 2.0, 3.5, mix0)
    assert torch.allclose(c1, torch.tensor([3.0, 3.0, 3.0, 20.5, 38.0, 38.0])), c1
    assert torch.allclose(c0, torch.full_like(c0, 38.0)), c0
    print(f"[16c] walk cap ok: {dict(zip(v.tolist(), [round(x, 1) for x in c1.tolist()]))} rad/s at mix 1, 38 at mix 0")


def check_jit(path: str) -> None:
    m = torch.jit.load(path, map_location="cpu").eval()
    mix = float(m.walk_mix)
    col = int(m.policy_idx[int(m.cmd_cols[0])])
    torch.manual_seed(0)
    worst = {}
    for vx in (1.0, 2.0, 3.0, 5.0):
        cap = float(walk_cap_np(vx, mix))
        hi = 0.0
        for _ in range(50):
            x = torch.randn(1, int(m.m_obs_idx.numel())) * 0.5
            x[0, col] = vx
            with torch.no_grad():
                a = m(x)
            hi = max(hi, float(a[0, [3, 7, 11, 15]].abs().max()) * 5.0)
        assert hi <= cap + 1e-3, (vx, hi, cap)
        worst[vx] = (round(hi, 1), round(cap, 1))
    print(f"[16c] jit ok (walk_mix {mix:.2f}): commanded vx -> (worst wheel target, cap) rad/s {worst}")


def walk_cap_np(vx: float, mix: float) -> float:
    r = min(max((abs(vx) - 2.0) / 1.5, 0.0), 1.0)
    c = 3.0 + (38.0 - 3.0) * r
    return 38.0 + mix * (c - 38.0)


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
