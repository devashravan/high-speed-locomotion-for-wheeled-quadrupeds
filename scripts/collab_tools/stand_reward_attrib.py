"""Which reward terms pay for the standing crouch? (Claude round 21 diagnostic, training env, no training.)
Rolls a policy in the Arm20c env (half the unloaded fast flat sprinters stand 0.5-3 s at zero command before their dash).
mode natural: the policy acts while standing. mode forced: while standing, all 16 raw actions are 0 (leg targets = the
default pose, wheel velocity 0), i.e. a PD hold of the default pose; the policy acts again after the stand.
For standing envs only, prints each reward term's mean weighted step reward under both modes and the difference
(forced - natural; negative = the term prefers the natural crouch), plus mean base height and |vx| while standing.
Usage: stand_reward_attrib.py <policy jit> [num_envs=2048] [steps=200]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20a_env_cfg as a

policy = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 200
results = {}
crouch_act = None
for mode in ("natural", "forced", "blend", "crouch_hold"):
    torch.manual_seed(0)
    cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20c")
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    pol = torch.jit.load(policy, map_location="cuda:0").eval()
    obs, _ = env.reset()
    rm = env.reward_manager
    names = list(rm.active_terms)
    tot = torch.zeros(len(names), device=env.device)
    cnt = 0
    h_sum, v_sum = 0.0, 0.0
    act_sum, act_n = None, 0
    t_stand = None
    with torch.no_grad():
        for _ in range(steps):
            act = pol(obs["actor"])
            st = a._standing(env)
            t = env.episode_length_buf.float() * env.step_dt
            if mode == "natural" and st.any():
                s_ = act[st].sum(dim=0)
                act_sum = s_ if act_sum is None else act_sum + s_
                act_n += int(st.sum())
            if mode == "forced":                       # S1: PD hold at the default pose (raw action 0)
                act = torch.where(st[:, None], torch.zeros_like(act), act)
            elif mode == "blend":                      # S2: policy action blended to 0 over the first 0.5 s of the stand
                w = (1.0 - t / 0.5).clamp(0.0, 1.0)[:, None]
                act = torch.where(st[:, None], w * act, act)
            elif mode == "crouch_hold":                # S3: PD hold at the mean natural standing action (the crouch)
                act = torch.where(st[:, None], crouch_act.expand_as(act), act)
            obs, *_ = env.step(act)
            st = a._standing(env)
            if st.any():
                tot += rm._step_reward[st].sum(dim=0)
                cnt += int(st.sum())
                h_sum += float(env.scene["robot"].data.root_link_pos_w[st, 2].sum())
                v_sum += float(env.scene["robot"].data.root_link_lin_vel_b[st, 0].abs().sum())
    results[mode] = ({k: float(v) / max(cnt, 1) for k, v in zip(names, tot)}, h_sum / max(cnt, 1), v_sum / max(cnt, 1), cnt)
    if mode == "natural":
        crouch_act = (act_sum / max(act_n, 1))[None, :]
    env.close()
    del env
for m_, (_, h, v, c) in results.items():
    print(f"STAND {m_:12s} standing env-steps {c:6d}  mean height {h:.3f} m  mean |vx| {v:.3f} m/s")
modes = list(results)
nat = results["natural"][0]
print("ATTR " + f"{'term':28s}" + "".join(f"{m_:>13s}" for m_ in modes) + f"{'S1-S0':>10s}")
for k in sorted(nat, key=lambda k: results["forced"][0][k] - nat[k]):
    vals = [results[m_][0][k] for m_ in modes]
    if any(abs(x) > 1e-6 for x in vals):
        print("ATTR " + f"{k:28s}" + "".join(f"{x:+13.4f}" for x in vals) + f"{results['forced'][0][k] - nat[k]:+10.4f}")
print("ATTR " + f"{'TOTAL':28s}" + "".join(f"{sum(results[m_][0].values()):+13.4f}" for m_ in modes))
