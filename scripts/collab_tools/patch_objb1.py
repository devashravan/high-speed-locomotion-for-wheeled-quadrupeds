"""Objective B1 (27 Nov, the team lead "Build the fine-tune"; Codex 115 option A): PPO fine-tune of a1e_919 with a FIXED
whole-episode actuator delay on all 16 targets. Idempotent patch of the training repo.

Adds to tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py:
  arm21b1_env_cfg   = Arm21S1 env (YS3's env + sprint cohort) with every actuator group (hip/thigh, knee, wheels)
                      given a delay buffer of 0-7 physics steps (5 ms each) that never resamples on its own
                      (update period 1e8), and a reset event that sets ONE lag per env on all groups, drawn from
                      XT_B_LAGS (default "0,2,4,6" = 0 / 10 / 20 / 30 ms) with weights XT_B_LAGP ("0.2,0.2,0.3,0.3").
                      mjlab resets the buffers (lag 0) in scene.reset, then runs the reset events, so the lag holds for
                      the whole episode. A curriculum term logs the lag shares and checks the buffers really carry them.
  arm21b1_runner_cfg = joint PPO (rl/joint_bc.py JointBCPPO): fixed LR XT_B_LR (default 1e-5), critic warm-up 10
                      updates, BC weight from XT_Y_BC (0 = no anchor; the anchor checkpoint is still loaded for the
                      drift diagnostics), checkpoints every 10.
and registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1 in __init__.py.
Usage: patch_objb1.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ENV = '''

# ===================== Objective B1 (27 Nov): fixed whole-episode actuator delay, PPO fine-tune =====================
B1_LAGS = tuple(int(v) for v in os.environ.get("XT_B_LAGS", "0,2,4,6").split(","))
B1_LAGP = tuple(float(v) for v in os.environ.get("XT_B_LAGP", "0.2,0.2,0.3,0.3").split(","))
B1_MAX_LAG = 7
assert len(B1_LAGS) == len(B1_LAGP) and all(0 <= v <= B1_MAX_LAG for v in B1_LAGS), (B1_LAGS, B1_LAGP)


def _b1_set_lag(env, env_ids):
    """Reset event: one lag (physics steps) per env, the same on every actuator group, held for the episode."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "_xt_b1_lag"):
        env._xt_b1_lag = torch.zeros(n, dtype=torch.long, device=dev)
        env._xt_b1_choices = torch.tensor(B1_LAGS, dtype=torch.long, device=dev)
        env._xt_b1_p = torch.tensor(B1_LAGP, dtype=torch.float, device=dev)
    if env_ids is None:
        env_ids = torch.arange(n, device=dev)
    k = torch.multinomial(env._xt_b1_p, int(len(env_ids)), replacement=True)
    lag = env._xt_b1_choices[k]
    env._xt_b1_lag[env_ids] = lag
    for a in env.scene["robot"].actuators:
        a.set_lags(lag, env_ids)


def _b1_stats(env, env_ids):
    """Logged every reset: share of envs per lag, and the worst mismatch between the intended lag and what each
    actuator's delay buffer holds (must stay 0: a non-zero value means a buffer resampled or was never set)."""
    lag = getattr(env, "_xt_b1_lag", None)
    if lag is None:
        return {}
    out = {f"b1_lag{v}_frac": float((lag == v).float().mean()) for v in B1_LAGS}
    bad, nbuf = 0.0, 0
    for a in env.scene["robot"].actuators:
        buf = getattr(a, "_delay_buffer", None)
        if buf is None:
            continue
        nbuf += 1
        bad = max(bad, float((buf.current_lags - lag).abs().max()))
    out["b1_lag_mismatch"] = bad
    out["b1_delay_buffers"] = float(nbuf)
    return out


def arm21b1_env_cfg(play=False):
    import dataclasses

    from mjlab.managers.event_manager import EventTermCfg
    cfg = arm21s1_env_cfg(play)
    if play:
        return cfg
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    # hold_prob 1.0 (Codex 116): even if a buffer's own refresh fires mid-episode it keeps the lag set by the event
    acts = tuple(dataclasses.replace(a, delay_min_lag=0, delay_max_lag=B1_MAX_LAG, delay_hold_prob=1.0,
                                     delay_update_period=100_000_000, delay_per_env_phase=True)
                 for a in art.actuators)
    assert len(acts) == 3, [type(a) for a in acts]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=acts))
    cfg.events["b1_set_lag"] = EventTermCfg(func=_b1_set_lag, mode="reset")
    cfg.curriculum["b1_stats"] = CurriculumTermCfg(func=_b1_stats)
    return cfg


def arm21b1_runner_cfg():
    """Objective B1: joint PPO from a1e_919 (rl/joint_bc.py), fixed LR XT_B_LR, critic warm-up 10, BC weight XT_Y_BC."""
    cfg = arm21y_runner_cfg("arm21b1")
    cfg.algorithm.learning_rate = float(os.environ.get("XT_B_LR", 1e-5))
    cfg.save_interval = 10
    cfg.max_iterations = 40
    return cfg
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b1_env_cfg, arm21b1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1",
    env_cfg=arm21b1_env_cfg(),
    play_env_cfg=arm21b1_env_cfg(play=True),
    rl_cfg=arm21b1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

# Codex 116 fixes for a tree patched with the first version, and the std freeze in rl/joint_bc.py
p = os.path.join(d, "phase4_arm21s_env_cfg.py")
s = open(p, encoding="utf-8", newline="").read()
old = "delay_max_lag=B1_MAX_LAG, delay_hold_prob=0.0,"
if old in s:
    open(p, "w", encoding="utf-8", newline="").write(s.replace(old, "delay_max_lag=B1_MAX_LAG, delay_hold_prob=1.0,"))
    print("fixed: hold_prob 1.0")
p = os.path.join(root, "xterra_loco", "mjlab", "rl", "joint_bc.py")
s = open(p, encoding="utf-8", newline="").read()
if "XT_STD_KEEP" not in s:
    eol = "\r\n" if "\r\n" in s else "\n"
    anchor = "        return super().act(obs)"
    assert s.count(anchor) == 1
    add = ('        # Objective B1 (Codex 116): XT_STD_KEEP=1 freezes the per-action std exactly as loaded (no overwrite)\n'
           '        if os.environ.get("XT_STD_KEEP", "0") == "1" and not getattr(self, "_std_kept", False):\n'
           '            self._std_kept = True\n'
           '            for name, p in self._raw_actor.named_parameters():\n'
           '                if "std" in name:\n'
           '                    p.requires_grad_(False)\n'
           '                    print(f"[INFO] action std {name} frozen as loaded: "\n'
           '                          f"{[round(float(v), 4) for v in p.detach().flatten()]}")\n').replace("\n", eol)
    open(p, "w", encoding="utf-8", newline="").write(s.replace(anchor, add + anchor))
    print("patched: joint_bc.py (XT_STD_KEEP)")

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b1_env_cfg"), ("__init__.py", REG, "Phase4-ObjB1")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)
