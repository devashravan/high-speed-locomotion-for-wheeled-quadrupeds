"""Objective B1b (27 Nov, the team lead "Yes, build it"; Codex 117): B1 + the episode ENDS on the first leg-leg contact.
Idempotent patch of the training repo (apply after patch_objb1.py).

Adds to phase4_arm21s_env_cfg.py:
  _b1b_contact      termination: any of the latched leg-pair sensors (leg_contact_rl = FL/FR/RR subtree vs RL subtree,
                    leg_contact_rr = FL/FR vs RR, leg_contact_fr = FL vs FR; wheels and calves are inside the
                    subtrees) touched at ANY physics substep of this policy step. The termination manager runs before
                    the reward manager, so it reads the latch before the limb_contact reward clears it. Flat tiles only
                    unless XT_B_TERM_ALL=1. It is an ordinary (non-timeout) termination, so the env's existing
                    termination cost applies and the value bootstrap is cut.
  _b1b_stats        per log interval: contact terminations by NEAREST wheel pair (which pair it most likely was), by
                    lag, and the share that happened in the first 3 s of the episode.
  arm21b1b_env_cfg  = arm21b1_env_cfg + the termination + the stats.
and registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1b (runner = arm21b1_runner_cfg).
Usage: patch_objb1b.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ENV = '''

# ===================== Objective B1b (27 Nov): B1 + the first leg-leg contact ends the episode =====================
B1B_ALL = os.environ.get("XT_B_TERM_ALL", "0") == "1"
B1B_SENSORS = ("leg_contact_rl", "leg_contact_rr", "leg_contact_fr")
# wheel geom order of phase4_arm20a_env_cfg._wheel_ids: FL, RL, FR, RR
B1B_PAIRS = ((0, 1, "fl_rl"), (2, 3, "fr_rr"), (0, 2, "fl_fr"), (1, 3, "rl_rr"), (0, 3, "fl_rr"), (1, 2, "rl_fr"))


def _b1b_contact(env):
    from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensor

    from .phase4_arm20a_env_cfg import _wheel_ids
    from .phase4_arm20g_env_cfg import _flat_tile
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for n in B1B_SENSORS:
        s = env.scene[n]
        assert isinstance(s, EpisodeContactSensor), n
        hit |= s.touched
    hit &= env.episode_length_buf > 1
    if not B1B_ALL:
        hit &= _flat_tile(env)
    if bool(hit.any()):
        st = env.__dict__.setdefault("_xt_b1b", {})
        pos = env.scene["robot"].data.geom_pos_w[:, _wheel_ids(env)][hit]
        dist = torch.stack([(pos[:, i] - pos[:, j]).norm(dim=1) for i, j, _ in B1B_PAIRS], dim=1)
        near = dist.argmin(dim=1)
        for k, (_, _, name) in enumerate(B1B_PAIRS):
            st[name] = st.get(name, 0.0) + float((near == k).sum())
        st["gap_sum"] = st.get("gap_sum", 0.0) + float(dist.min(dim=1).values.sum())
        lag = getattr(env, "_xt_b1_lag", None)
        if lag is not None:
            for v in B1_LAGS:
                st[f"lag{v}"] = st.get(f"lag{v}", 0.0) + float((lag[hit] == v).sum())
        early = env.episode_length_buf[hit].float() * float(env.step_dt) < 3.0
        st["early"] = st.get("early", 0.0) + float(early.sum())
        st["n"] = st.get("n", 0.0) + float(hit.sum())
    return hit


def _b1b_stats(env, env_ids):
    st = getattr(env, "_xt_b1b", None)
    names = [p[2] for p in B1B_PAIRS] + [f"lag{v}" for v in B1_LAGS] + ["early"]
    out = {"b1b_contact_terms": 0.0}
    if st:
        n = max(st.get("n", 0.0), 1.0)
        out["b1b_contact_terms"] = st.get("n", 0.0)
        out["b1b_nearest_gap_mm"] = 1000.0 * st.get("gap_sum", 0.0) / n
        for k in names:
            out[f"b1b_{k}_frac"] = st.get(k, 0.0) / n
        st.clear()
    return out


def arm21b1b_env_cfg(play=False):
    cfg = arm21b1_env_cfg(play)
    if play:
        return cfg
    names = {s.name for s in cfg.scene.sensors}
    assert set(B1B_SENSORS) <= names, sorted(names)
    assert "limb_contact" in cfg.rewards
    cfg.terminations["b1_contact"] = TerminationTermCfg(func=_b1b_contact)
    cfg.curriculum["b1b_stats"] = CurriculumTermCfg(func=_b1b_stats)
    return cfg
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b1b_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1b",
    env_cfg=arm21b1b_env_cfg(),
    play_env_cfg=arm21b1b_env_cfg(play=True),
    rl_cfg=arm21b1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

# The env has NO termination cost of its own (reward table of b1a.log: 56 terms, none on termination), so the contact
# termination only cut the future reward. Explicit cost: -XT_B_FAIL (default 100; x step_dt 0.02 = -2 per event).
FAIL = '''

B1B_FAIL = float(os.environ.get("XT_B_FAIL", 100.0))


def _b1b_fail(env):
    return env.termination_manager.get_term("b1_contact").float()


_arm21b1b_base_cfg = arm21b1b_env_cfg


def arm21b1b_env_cfg(play=False):  # noqa: F811
    cfg = _arm21b1b_base_cfg(play)
    if play or B1B_FAIL <= 0.0:
        return cfg
    cfg.rewards["b1_contact_fail"] = RewardTermCfg(func=_b1b_fail, weight=-B1B_FAIL)
    return cfg
'''

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b1b_env_cfg"), ("__init__.py", REG, "Phase4-ObjB1b"),
                         ("phase4_arm21s_env_cfg.py", FAIL, "def _b1b_fail")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    assert ("def arm21b1_env_cfg" in s) or name == "__init__.py", "apply patch_objb1.py first"
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)
