"""Phase7 checks on a live env (CPU is fine, a few envs).

    python scripts/test_phase7.py                 # 16 envs on cpu
    python scripts/test_phase7.py --device cuda:0 --num_envs 256

1. full-stick lane: observed forward command >= target, target = env cap, fraction ~ cfg
2. every reward/event that used "twist" reads "twist_target"; actor obs still reads "twist"
3. CaT: env._xt_cat_delta exists, in [0, cat_max], finite; rises on a tilted robot
4. lateral load transfer: finite, >= 0
5. leg actuator DR: Kp, Kd, saturation differ across envs; wheel actuator untouched
6. extrinsics obs group present and finite; AdaptiveModel builds, exports to
   TorchScript, and the export matches the model's deterministic action
7. AdaptivePPO soft-done return: with delta = 1 everywhere, returns == rewards
"""

from __future__ import annotations

import argparse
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
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7_env_cfg import TARGET, dhav1w_phase7_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7_rl_cfg import dhav1w_phase7_runner_cfg

    cfg = dhav1w_phase7_env_cfg(stage=7)
    cfg.scene.num_envs = args.num_envs
    cfg.commands["twist"].rel_fullstick_envs = 0.5     # make the lane visible in a small fleet
    cfg.commands["twist"].rel_sweep_envs = 0.5
    cfg.rewards["cat_constraints"].params["ramp_steps"] = 0
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)

    print("2. command routing")
    check(all((t.params or {}).get("command_name") != "twist" for t in cfg.rewards.values()),
          "no reward reads the observed 'twist' command")
    check(cfg.observations["actor"].terms["command"].params.get("command_name") == "twist",
          "actor observes 'twist' (deploy contract)")

    obs, _ = env.reset()
    twist = env.command_manager.get_term("twist")
    # Pretend the curriculum earned 4 m/s so the lane has room.
    twist.cfg.ranges.lin_vel_x = (-1.0, 4.0)
    ids = torch.arange(env.num_envs, device=env.device)
    twist._resample(ids)
    n_act = env.action_manager.total_action_dim
    deltas = []
    for _ in range(args.steps):
        obs, rew, term, trunc, extras = env.step(torch.zeros(env.num_envs, n_act, device=env.device))
        deltas.append(env._xt_cat_delta.clone())

    print("1. full-stick lane")
    fs = twist.is_fullstick_env
    obs_cmd, tgt = twist.command, env.command_manager.get_command(TARGET)
    check(bool((obs_cmd[:, 0] >= tgt[:, 0] - 1e-5).all()), "observed forward >= target everywhere")
    check(bool((obs_cmd[~fs] == tgt[~fs]).all()), "outside the lane observed == target")
    if bool(fs.any()):
        cap = twist.env_caps_x()[fs]
        check(bool(torch.allclose(tgt[fs, 0], cap)), "lane target == env cap")
        check(bool((obs_cmd[fs, 0] <= 4.0 + 0.5 + 1e-5).all()), "lane observed <= fleet cap + margin")
    print(f"       lane share {float(fs.float().mean()):.2f} (cfg 0.5, only forward non-world segments enter)")

    print("3. CaT")
    d = torch.stack(deltas)
    check(bool(torch.isfinite(d).all()) and float(d.min()) >= 0.0 and float(d.max()) <= 0.5 + 1e-6,
          f"delta finite, in [0, 0.5] (mean {float(d.mean()):.4f}, max {float(d.max()):.3f})")
    robot = env.scene["robot"]
    from xterra_loco.mjlab.tasks.velocity.mdp.phase7_rewards import cat_constraints
    g = robot.data.projected_gravity_b.clone()
    tilted = torch.tensor([math.sin(1.2), 0.0, -math.cos(1.2)], device=env.device)
    orig = type(robot.data).projected_gravity_b
    try:
        type(robot.data).projected_gravity_b = property(lambda self: tilted.expand_as(g))
        dt = cat_constraints(env, ramp_steps=0, leg_sensor_name=None)
    finally:
        type(robot.data).projected_gravity_b = orig
    check(bool((dt > 0.2).all()), f"69 deg tilt gives delta {float(dt.mean()):.2f} > 0.2")

    print("4. lateral load transfer")
    from xterra_loco.mjlab.tasks.velocity.mdp.phase7_rewards import lateral_load_transfer
    ltr = lateral_load_transfer(env, command_name=TARGET)
    check(bool(torch.isfinite(ltr).all()) and float(ltr.min()) >= 0.0, f"ltr finite, >= 0 (max {float(ltr.max()):.3f})")

    print("5. leg actuator DR")
    for act in robot.actuators:
        names = " ".join(act.cfg.target_names_expr)
        kp = getattr(act, "stiffness", None)
        sat = getattr(act, "saturation_effort", None)
        if kp is None:
            continue
        spread = float(kp.std(0).mean()) if kp.shape[0] > 1 else 0.0
        sspread = float(sat.std(0).mean()) if isinstance(sat, torch.Tensor) and sat.shape[0] > 1 else 0.0
        if "wheel" in names:
            check(spread < 1e-9 and sspread < 1e-9, f"wheel actuator untouched ({names})")
        else:
            check(spread > 0.0 and sspread > 0.0, f"{names}: Kp spread {spread:.3f}, saturation spread {sspread:.3f}")

    print("6. extrinsics + model export")
    ext = obs["extrinsics"]
    check(bool(torch.isfinite(ext).all()), f"extrinsics group finite, width {ext.shape[-1]}")
    from tensordict import TensorDict
    from xterra_loco.mjlab.rl.phase7_adaptive import AdaptiveModel
    rcfg = dhav1w_phase7_runner_cfg()
    import dataclasses
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[env.num_envs])
    model = AdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    loss, per_dim = model.extrinsics_loss(td)
    check(bool(torch.isfinite(loss)), f"extrinsics loss finite ({float(loss):.3f})")
    jit = torch.jit.script(model.as_jit().to(env.device))
    a_model = model(td)
    a_jit = jit(td["actor"])
    check(bool(torch.allclose(a_model, a_jit, atol=1e-5)), "TorchScript export == model deterministic action")

    print("7. CaT soft-done return")
    from xterra_loco.mjlab.rl.phase7_adaptive import AdaptivePPO

    class _St:  # minimal storage stand-in
        pass
    T, N = 5, 3
    st = _St()
    st.num_transitions_per_env, st.num_envs = T, N
    st.rewards = torch.rand(T, N, 1)
    st.values = torch.rand(T, N, 1)
    st.dones = torch.zeros(T, N, 1, dtype=torch.uint8)
    st.returns = torch.zeros(T, N, 1)
    alg = AdaptivePPO.__new__(AdaptivePPO)
    alg.storage, alg.gamma, alg.lam, alg.cat_enabled = st, 0.99, 0.95, True
    alg.normalize_advantage_per_mini_batch = True
    alg._cat = torch.ones(T, N, 1)

    class _Critic:
        def get_hidden_state(self): return None
        def reset(self, hidden_state=None): pass
        def __call__(self, obs): return torch.rand(N, 1)
    alg.critic = _Critic()
    alg.compute_returns(None)
    check(bool(torch.allclose(st.returns, st.rewards)), "delta = 1 cuts every bootstrap: returns == rewards")

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
