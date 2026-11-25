"""Roll a policy export (no training) inside a training env and count endings by subgroup.

    python scripts/mjlab/donor_replay.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Fast \
        --policy <model_jit.pt> --num_envs 128 --steps 600 [--disable leg_motor_law payload_full_cases ...]

Reports per subgroup (leg law linear / measured, derated or not, dash or not): ended episodes per 1000
env-steps by termination term, mean forward speed of dash envs. ``--disable`` removes reset events,
``--zero_reward_terms`` is irrelevant here (no learning).
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--disable", nargs="*", default=[])
    ap.add_argument("--law", choices=("mix", "linear", "measured"), default="mix")
    ap.add_argument("--no_derate", action="store_true")
    a = ap.parse_args()

    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers tasks)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator

    cfg = load_env_cfg(a.task)
    cfg.scene.num_envs = a.num_envs
    for name in a.disable:
        cfg.events.pop(name)
    if "leg_motor_law" in cfg.events:
        p = cfg.events["leg_motor_law"].params
        if a.law != "mix":
            p["measured_frac"] = 1.0 if a.law == "measured" else 0.0
        if a.no_derate:
            p["derate_frac"] = 0.0
    env = ManagerBasedRlEnv(cfg, device=a.device)
    pol = torch.jit.load(a.policy, map_location=a.device).eval()
    obs, _ = env.reset()
    legs = [x for x in env.scene["robot"].actuators if isinstance(x, MeasuredLegActuator)]
    tm = env.termination_manager
    names = list(tm.active_terms)
    ends = defaultdict(lambda: defaultdict(float))
    steps = defaultdict(float)
    vdash, ndash = 0.0, 0
    twist = env.command_manager.get_term("twist")
    with torch.no_grad():
        for _ in range(a.steps):
            law = legs[0].law_measured[:, 0] > 0.5 if legs else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            der = legs[0].derate_kp[:, 0] < 1.0 if legs else torch.zeros_like(law)
            dash = twist.is_dash_env.clone()
            groups = {"linear": ~law, "measured": law, "derated": der, "dash": dash}
            act = pol(obs["actor"])
            obs, rew, term, trunc, extras = env.step(act)
            vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
            vdash += float(vx[dash].sum()); ndash += int(dash.sum())
            for g, m in groups.items():
                steps[g] += float(m.sum())
                for n in names:
                    hit = tm.get_term(n) & m
                    ends[g][n] += float(hit.sum())
    print(f"task {a.task}  policy {Path(a.policy).name}  envs {a.num_envs} x {a.steps} steps  law {a.law}  disabled {a.disable}")
    for g in ("linear", "measured", "derated", "dash"):
        s = max(steps[g], 1.0)
        parts = ", ".join(f"{n} {1000 * ends[g][n] / s:.2f}" for n in names if ends[g][n] > 0)
        print(f"  {g:9s} ({steps[g]:.0f} env-steps): endings per 1000 steps: {parts or 'none'}")
    print(f"  dash envs mean forward speed {vdash / max(ndash, 1):.2f} m/s over {ndash} env-steps")
    env.close()


if __name__ == "__main__":
    main()
