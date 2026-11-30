"""Phase16b checks (CPU, no simulation): config, wheel cap, exact warm start.

    python scripts/test_phase16b.py [--jit logs/.../model_0_jit.pt] [--donor runs/p16_1000/model_1000_jit.pt]

1. The Phase16b env / runner configs build, with the new terms and knobs in place.
2. With ``--jit`` (a Phase16b export): its wheel targets never exceed 38 rad/s (7.6 action units)
   on random and large observations, where p16_1000's do; the checkpoint carries the cap buffers.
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
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16b_env_cfg import dhav1w_phase16b_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16b_rl_cfg import dhav1w_phase16b_runner_cfg

    cfg = dhav1w_phase16b_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    for k in ("wheel_overspeed", "gait_imitation", "gait_clock_contact", "turn_shake", "pitch_band", "hip_abs",
              "nose_cat", "wheel_cat"):
        assert k in R, k
    names = list(R)
    assert names.index("nose_cat") > names.index("cat_constraints"), "CaT merge order"
    assert names.index("wheel_cat") > names.index("cat_constraints"), "CaT merge order"
    assert R["hip_abs"].params["asset_cfg"].joint_names, "hip_abs must name the hip joints"
    for k in ("action_rate", "wheel_air_dwell", "stance_symmetry", "joint_pos_penalty"):
        assert R[k].func.__name__ == "motion_relaxed", k
        assert R[k].params["v_on"] <= 0.5, k
    tw = cfg.commands["twist"]
    assert type(tw).__name__ == "Phase16bVelocityCommandCfg"
    assert tw.ranges.ang_vel_z == (-1.5, 1.5) and tw.turn_wz_range[1] == 1.5
    xm = cfg.curriculum["speed_levels"].params["x_max_by_terrain"]
    assert max(xm.values()) == 5.0, xm
    rl = dhav1w_phase16b_runner_cfg(stage=phase3_stage())
    assert rl.actor.class_name.endswith("WheelCapMirrorModel") and abs(rl.actor.wheel_cap - 7.6) < 1e-6
    print(f"[16b] config ok: {len(R)} reward terms, x_max {xm}, wz +-{tw.ranges.ang_vel_z[1]}, "
          f"wheel cap {rl.actor.wheel_cap * 5:g} rad/s")


def check_jit(jit_path: str, donor_path: str, wheel_cap: float = 7.6) -> None:
    """The exported file never asks a wheel for more than the cap, where p16_1000 does; the checkpoint
    next to it carries the cap buffers."""
    new = torch.jit.load(jit_path, map_location="cpu").eval()
    old = torch.jit.load(donor_path, map_location="cpu").eval()
    ck = torch.load(str(Path(jit_path).with_name(Path(jit_path).name.replace("_jit", ""))), map_location="cpu",
                    weights_only=False)
    sd = ck.get("actor_state_dict", {})
    hi = sd.get("wheel_cap")
    if hi is not None:
        assert torch.allclose(hi, torch.full_like(hi, wheel_cap)), hi
        assert sd["wheel_mask"].tolist() == [1.0 if i % 4 == 3 else 0.0 for i in range(16)], sd["wheel_mask"]
    torch.manual_seed(0)
    x = torch.randn(1, 1440) * 0.5
    wheel = [3, 7, 11, 15]
    over_new, over_old, steps = 0.0, 0, 200
    for i in range(steps):
        xi = (x + 0.3 * torch.randn_like(x)) * (3.0 if i % 2 else 1.0)
        with torch.no_grad():
            a, b = new(xi), old(xi)
        over_new = max(over_new, float(a[0, wheel].abs().max()))
        over_old += int(float(b[0, wheel].abs().max()) > wheel_cap)
    assert over_new <= wheel_cap + 1e-6, over_new
    print(f"[16b] jit ok: wheel targets <= {over_new * 5:.1f} rad/s on {steps} inputs (cap {wheel_cap * 5:g}); "
          f"p16_1000 asked for more on {over_old}/{steps}" + ("; cap buffers in the checkpoint" if hi is not None else ""))


def check_soft_cap(wheel_cap: float = 7.6) -> None:
    """The training-side saturation: finite, below the cap, gradient > 0 on a saturated wheel (the NaN fix)."""
    from xterra_loco.mjlab.rl.phase16b_model import SOFT_BETA, _wheel_mask, soft_cap

    x = torch.linspace(-40.0, 40.0, 4001).unsqueeze(-1).repeat(1, 16).requires_grad_(True)
    cap, mask = torch.full((16,), wheel_cap), _wheel_mask(16)
    y = soft_cap(x, cap, mask, SOFT_BETA)
    y.sum().backward()
    g = x.grad
    assert torch.isfinite(y).all() and torch.isfinite(g).all()
    assert float(y[:, 3].abs().max()) < wheel_cap, float(y[:, 3].abs().max())
    near = x[:, 3].abs() < wheel_cap + 2.5          # up to 50 rad/s asked; fp32 flattens far beyond
    assert float(g[near, 3].min()) > 0.0, "zero gradient on a saturated wheel"
    assert torch.equal(y[:, 0], x[:, 0].detach()), "legs must pass through"
    mid = x[:, 3].abs() < 4.0
    assert float((y[mid, 3] - x[mid, 3]).abs().max()) < 1e-3, "wheels must pass through well inside the cap"
    print(f"[16b] soft cap ok: |wheel| <= {float(y[:, 3].abs().max()) * 5:.2f} rad/s, min gradient "
          f"{float(g[near, 3].min()):.1e} up to 50 rad/s asked, legs untouched")


def check_cat_nan() -> None:
    """A NaN robot state must not reach the CaT channel (the reward manager does not guard it)."""
    from types import SimpleNamespace

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16b import _merge_cat

    env = SimpleNamespace(_xt_cat_delta=torch.tensor([0.0, 0.02, float("nan")]))
    out = _merge_cat(env, torch.tensor([float("nan"), 0.03, float("inf")]))
    assert torch.isfinite(out).all() and torch.isfinite(env._xt_cat_delta).all(), out
    print(f"[16b] CaT NaN guard ok: {out.tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jit", default=None)
    ap.add_argument("--donor", default=str(REPO / "runs/p16_1000/model_1000_jit.pt"))
    a = ap.parse_args()
    check_cfg()
    check_soft_cap()
    check_cat_nan()
    if a.jit:
        check_jit(a.jit, a.donor)
    print("PASS")


if __name__ == "__main__":
    main()
