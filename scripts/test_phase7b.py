"""Phase7b checks on a live env (CPU is fine).

    python scripts/test_phase7b.py
    python scripts/test_phase7b.py --device cuda:0 --num_envs 64

1. gait clock: phi_{k+1} = phi_k + 2 pi f(vx_observed) dt, 0 at episode start; obs = [sin, cos]
2. full-stick lane never on the flat column
3. heading envs: wz = clip(gain_env * heading_error), gains spread over the range
4. narrow CaT: leg-contact and torque rules off; bound / yaw-integral rewards finite, in [0, 1]
5. exported TorchScript (own clock) == model with the env clock, step by step, env 0
6. speed-exam kwargs are accepted by exam_decision
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FAIL: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=80)
    args = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.phase7b_model import PhaseAdaptiveModel
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7b_env_cfg import EXAM_7B, dhav1w_phase7b_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7b_rl_cfg import dhav1w_phase7b_runner_cfg
    from xterra_loco.mjlab.tasks.velocity.mdp import phase7b as p7b
    from xterra_loco.mjlab.tasks.velocity.mdp.phase6_curriculums import exam_decision

    print("6. exam kwargs")
    exam_decision(4.0, 0.2, 0.5, 0.01, **EXAM_7B)
    check(True, "exam_decision accepts EXAM_7B")

    cfg = dhav1w_phase7b_env_cfg(stage=7)
    cfg.scene.num_envs = args.num_envs
    cfg.commands["twist"].rel_fullstick_envs = 0.8
    cfg.commands["twist"].rel_heading_envs = 0.5
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    twist = env.command_manager.get_term("twist")
    twist.cfg.ranges.lin_vel_x = (-1.0, 4.0)
    twist._resample(torch.arange(env.num_envs, device=env.device))

    # model + export, driven on the env (deterministic actions from the model)
    rcfg = dhav1w_phase7b_runner_cfg()
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[env.num_envs])
    n_act = env.action_manager.total_action_dim
    model = PhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    with torch.no_grad():                   # make the phase columns matter
        model.mlp[0].weight[:, -2:].normal_(0.0, 0.5)
    jit = torch.jit.script(model.as_jit().to(env.device))
    # One step so the observation reflects the resampled command, then sync the clocks.
    obs, *_ = env.step(torch.zeros(env.num_envs, n_act, device=env.device))
    jit.phase.copy_(twist.gait_phase[0:1])

    phase_ok, obs_ok, parity_ok, worst = True, True, True, 0.0
    dt = float(env.step_dt)
    for k in range(args.steps):
        td = TensorDict({kk: v for kk, v in obs.items()}, batch_size=[env.num_envs])
        with torch.no_grad():
            a = model(td)
            a_jit = jit(td["actor"][0:1])
        worst = max(worst, float((a[0] - a_jit[0]).abs().max()))
        if not torch.allclose(a[0], a_jit[0], atol=1e-4):
            parity_ok = False
        ph_before = twist.gait_phase.clone()
        vx_obs = twist.command[:, 0].clone()
        obs, _, term, trunc, _ = env.step(a)
        done = term | trunc
        expect = torch.remainder(ph_before + 2 * math.pi * p7b.gait_frequency(vx_obs) * dt, 2 * math.pi)
        live = ~done
        if not torch.allclose(twist.gait_phase[live], expect[live], atol=1e-4):
            phase_ok = False
        if bool(done.any()) and not bool((twist.gait_phase[done] == 0).all()):
            phase_ok = False
        g = obs["gait_phase"]
        if not torch.allclose(g, torch.stack((twist.gait_phase.sin(), twist.gait_phase.cos()), -1), atol=1e-5):
            obs_ok = False
        if bool(done[0]):
            jit.reset()

    print("1. gait clock")
    check(phase_ok, "phase advances by 2 pi f(vx_obs) dt and resets to 0")
    check(obs_ok, "gait_phase obs == [sin, cos] of the clock")
    print("5. export")
    check(parity_ok, f"TorchScript (own clock) == model (env clock), {args.steps} steps, max |da| {worst:.2e}")

    print("2. full-stick lane off flat")
    flat_col = list(cfg.scene.terrain.terrain_generator.sub_terrains).index("flat")
    on_flat = env.scene.terrain.terrain_types.long() == flat_col
    check(not bool((twist.is_fullstick_env & on_flat).any()),
          f"no full-stick env on flat ({int(on_flat.sum())} flat envs, {int(twist.is_fullstick_env.sum())} lane envs)")

    print("3. heading")
    h = twist.is_heading_env
    if bool(h.any()):
        want = torch.clip(twist.heading_gain[h] * twist.heading_error[h], *twist.cfg.ranges.ang_vel_z)
        check(torch.allclose(twist.vel_command_b[h, 2], want, atol=1e-5), "heading envs use their own gain")
    lo, hi = twist.cfg.heading_gain_range
    check(float(twist.heading_gain.min()) >= lo and float(twist.heading_gain.max()) <= hi
          and float(twist.heading_gain.std()) > 0.05, "per-env gains spread over the range")

    print("4. rewards")
    cp = cfg.rewards["cat_constraints"].params
    check(cp["p_leg"] == 0.0 and cp["p_torque"] == 0.0, "CaT: leg-contact and torque rules off")
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7_env_cfg import TARGET
    b = p7b.bound_gait_clock(env, target_command=TARGET)
    y = p7b.yaw_integral_tracking(env, command_name=TARGET)
    for name, r in (("bound_gait_clock", b), ("yaw_integral_tracking", y)):
        check(bool(torch.isfinite(r).all()) and float(r.min()) >= 0 and float(r.max()) <= 1 + 1e-6,
              f"{name} finite in [0, 1] (mean {float(r.mean()):.3f})")
    w = p7b._smooth_window(torch.tensor([0.1, 0.5, 0.9]), 0.35)
    check(float(w[0]) > 0.9 and float(w[1]) < 0.1 and float(w[2]) < 0.1, "swing window shape")

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
