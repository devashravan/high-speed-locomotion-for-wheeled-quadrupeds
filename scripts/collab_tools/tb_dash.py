"""Progress of an own-fast run from its TensorBoard file.

    python tb_dash.py <run_dir> [every]

Per logged iteration (every N): dash forward speed (twist/dash_v_sum / twist/dash_cnt), learning rate,
value loss, mean reward, episode length, fell_over / base_contact terminations, and the three new speed
terms (motor_operating_region, touchdown_rim_match, wheel_brake) plus limb_contact.
"""
import glob
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run = sys.argv[1]
every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
f = sorted(glob.glob(run + "/events.*"))[-1]
ea = EventAccumulator(f, size_guidance={"scalars": 0})
ea.Reload()
tags = set(ea.Tags()["scalars"])


def series(tag):
    return {e.step: e.value for e in ea.Scalars(tag)} if tag in tags else {}


def find(suffix):
    for t in tags:
        if t.endswith(suffix):
            return t
    return None


cols = {
    "dash": None,
    "lr": "Loss/learning_rate",
    "vloss": "Loss/value",
    "rew": "Train/mean_reward",
    "eplen": "Train/mean_episode_length",
    "fell": "Episode_Termination/fell_over",
    "base": "Episode_Termination/base_contact",
    "mor": "Episode_Reward/motor_operating_region",
    "rim": "Episode_Reward/touchdown_rim_match",
    "brake": "Episode_Reward/wheel_brake",
    "limb": "Episode_Reward/limb_contact",
}
dv, dc = series(find("twist/dash_v_sum")), series(find("twist/dash_cnt"))
data = {k: series(v) for k, v in cols.items() if v}
kl = {k: series(f"Loss/{k}") for k in ("kl_pre", "kl_ppo", "kl_total") if f"Loss/{k}" in tags}
steps = sorted(dv)
print(f"{'it':>5} {'dash':>6} {'lr':>8} {'vloss':>7} {'rew':>7} {'eplen':>6} {'fell':>5} {'base':>5} {'mor':>7} {'rim':>7} {'brake':>7} {'limb':>7}")
for i, s in enumerate(steps):
    if i % every and i != len(steps) - 1:
        continue
    d = dv[s] / dc[s] if dc.get(s) else float("nan")
    g = lambda k, fmt: format(data[k].get(s, float("nan")), fmt) if k in data else "-"
    kls = " ".join(f"{k} {kl[k].get(s, float('nan')):.4f}" for k in kl)
    print(f"{s:5d} {d:6.2f} {g('lr', '8.1e')} {g('vloss', '7.3f')} {g('rew', '7.2f')} {g('eplen', '6.0f')} "
          f"{g('fell', '5.2f')} {g('base', '5.2f')} {g('mor', '7.3f')} {g('rim', '7.3f')} {g('brake', '7.3f')} {g('limb', '7.3f')}  {kls}")
