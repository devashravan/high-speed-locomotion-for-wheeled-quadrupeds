"""Acceptance probe (Round 51, after the failed pilot cs1_pilot): at a forward command, moving toward it must pay more
than standing still. For each command c, the curriculum is set to a flat cap of max(c, 1) (so the Round-51 reward
schedule of that stage applies), every robot gets (c, 0, 0), legs at zero action, all four wheels at g * c / r for g in
GAINS, plus a COMPENSATED gain that reaches about c (the wheel loop under-tracks) and an OVERSPEED one (1.4 x that).
Mean reward per second (weighted, all terms) of robots spawned on the flat column, 1.5-8 s after a fresh reset, falls
included. Gates (ChatGPT, Round 51):
  0.5 m/s: compensated beats standing by >= 0.5;  1.0 m/s: by >= 1.0;  partial rolling at those commands: reward
  rises with speed;  2 and 3 m/s: compensated beats standing;  overspeed never beats compensated;  zero command:
  standing beats rolling at 1 m/s by >= 1.0.
Usage (Mars): cs_order_probe.py [num_envs=1024]"""
import importlib
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
CMDS, GAINS = (0.5, 1.0, 2.0, 3.0), (0.0, 0.25, 0.5, 0.75, 1.0)
MARGIN = {0.5: 0.5, 1.0: 1.0, 2.0: 0.0, 3.0: 0.0}
R, SCALE, STEPS, SKIP = 0.086, 5.0, 400, 75

cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 11
cfg.scene.num_envs = N
cfg.scene.terrain.terrain_generator.num_rows = 3
cfg.commands["twist"].resampling_time_range = (1000.0, 1000.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
tw = env.command_manager.get_term("twist")
names = list(env.reward_manager.active_terms)
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
none = torch.zeros(0, dtype=torch.long, device=env.device)


def stage(cap):
    env._xt_speed_cs = None
    st = cs.cs_state(env)
    for k in cs.CLASSES:
        st["exams"][k]["cap"] = cap
    st["peak"] = cap
    cs.cs_speed(env, none)                                  # writes the stage's settings and reward schedule


def run(c, wheel_v):
    env.reset()
    tw.stand_until[:] = 0.0
    tw.hold[:] = False
    tw.is_standing_env[:] = False
    tw.is_heading_env[:] = False
    flat = env.scene.terrain.terrain_types == tw.flat_col
    tot = torch.zeros(len(names), device=env.device)
    n = vx = falls = 0.0
    for k in range(STEPS):
        tw.request[:] = torch.tensor([c, 0.0, 0.0], device=env.device)
        act.zero_()
        act[:, [3, 7, 11, 15]] = wheel_v / R / SCALE
        env.step(act)
        if k >= SKIP:
            falls += float((env.termination_manager.terminated & flat).sum())
            tot += env.reward_manager._step_reward[flat].sum(0)
            n += float(flat.sum())
            vx += float(env.scene["robot"].data.root_link_lin_vel_b[flat, 0].sum())
    per = tot / max(n, 1.0)
    return {"R": float(per.sum()), "vx": vx / max(n, 1.0), "per": per, "falls": falls}


ok = True
for c in CMDS:
    stage(max(c, 1.0))
    rows = [run(c, g * c) for g in GAINS]
    comp = min(max(c / max(rows[-1]["vx"], 1e-3), 1.0), 2.5)          # wheel gain that reaches about c
    rows.append(run(c, comp * c))
    rows.append(run(c, 1.4 * comp * c))
    labels = [f"g{g:.2f}" for g in GAINS] + [f"comp{comp:.2f}", "over"]
    stand, full, over = rows[0], rows[-2], rows[-1]
    gates = {"comp beats stand": full["R"] - stand["R"] >= MARGIN[c] and full["R"] > stand["R"],
             "overspeed not paid": over["R"] <= full["R"] + 0.02}
    if c <= 1.0:
        seq = [r["R"] for r in rows[:-1]]
        gates["rises with speed"] = all(b > a for a, b in zip(seq, seq[1:]))
    good = all(gates.values())
    ok &= good
    print(f"command {c:.1f} m/s (cap {max(c, 1.0):.1f}, spacing x{cs.spacing_mult(max(c, 1.0)):.2f}, "
          f"sigma_min {cs.tracking_relief(max(c, 1.0))[0]:.2f}): {'PASS' if good else 'FAIL'} {gates}")
    print("   " + "  ".join(f"{lb} vx {r['vx']:+.2f} R {r['R']:+.2f}" for lb, r in zip(labels, rows))
          + f"   falls {sum(r['falls'] for r in rows):.0f}")
    d = full["per"] - stand["per"]
    order = torch.argsort(d)
    print("   moving costs:  " + ", ".join(f"{names[i]} {float(d[i]):+.2f}" for i in order[:5].tolist()))
    print("   moving earns:  " + ", ".join(f"{names[i]} {float(d[i]):+.2f}" for i in order[-5:].flip(0).tolist()))
stage(1.0)
still, roll = run(0.0, 0.0), run(0.0, 1.0 / 0.67)
good = still["R"] - roll["R"] >= 1.0
ok &= good
print(f"zero command: stand R {still['R']:+.2f}, rolling at {roll['vx']:+.2f} m/s R {roll['R']:+.2f}: {'PASS' if good else 'FAIL'}")
print("ORDER PROBE", "PASS" if ok else "FAIL")
env.close()
