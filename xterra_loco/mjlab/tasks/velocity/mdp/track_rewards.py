"""Phase4-Cruise: hold the commanded speed between the wheel wall and the sprint (Claude + Codex rounds 47-48).

Stab2-250 on the evaluator, measured leg law, constant forward command, speed held over the second half of 60 m:

    command      3.0   4.0   4.5   5.0   5.5   6.0
    unloaded     3.03  4.65  5.43  5.94  6.11  6.18
    10 kg on top 3.16  4.20  4.86  5.34   -    5.77

Its velocity estimator is right to 0.05 m/s in all of these (``collab/tools/est_probe.py``), so the actor is told
its speed and does not act on it: above the wheels' own top speed (3.07 m/s) it plays a gait indexed by the
command, and the payload decides how fast that gait runs. Training never held an intermediate speed long enough
to make closing that loop worth learning: half of the flat resets hold 5.5-6.5 m/s to the end of the episode,
everything else is resampled every 4.5 s and a launch to 4.5 m/s takes 2-2.5 s of them.

``cruise_speed_error`` is Codex's term (round 47) with a settling time: the 1 s average of the speed along the
heading against the command, both signs (a loaded robot runs slow, an unloaded one fast), on straight flat
forward targets; full weight from 3.5 to 5.5 m/s, fading to nothing at 3.0 (the wheels track there already) and
at 6.0 (the sprint is judged by its own gates); charged only from ``settle_s`` after the command began, fading
in over ``settle_ramp_s``, so it judges the cruise, not the launch.
"""

from __future__ import annotations

import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .gait_rewards import heading_speed, on_flat


class cruise_speed_error(ManagerTermBase):
    """``w(cmd) * |EMA(v_heading) - cmd_x|`` [m/s], clipped at ``clip``, from ``settle_s`` after the command
    began; see the module docstring. ``w`` ramps 0 -> 1 over ``zero[0]..full[0]`` and 1 -> 0 over
    ``full[1]..zero[1]``. Only robots of the cruise lane are charged (``cruise_only``, Codex round 49: ordinary
    commands live 4.5 s and half of the sprint range sits inside the upper fade). The clock and the average
    restart at an episode reset, when the target moved ``retarget`` m/s from the command's first value, and when
    a robot becomes eligible again (back on flat ground, command straight again)."""

    def __init__(self, cfg, env):
        super().__init__(env)
        n, dev = env.num_envs, env.device
        self.ema = torch.zeros(n, device=dev)
        self.cmd0 = torch.zeros(n, device=dev)
        self.t = torch.zeros(n, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.was_ok = torch.zeros(n, dtype=torch.bool, device=dev)
        self._step = None
        self._value = None

    def reset(self, env_ids=None):
        i = slice(None) if env_ids is None else env_ids
        self.fresh[i] = True
        self.was_ok[i] = False
        self.t[i] = 0.0
        self._step = None                                  # the cached value is stale for these robots

    def __call__(self, env, command_name: str = "twist_target", window_s: float = 1.0, settle_s: float = 2.5,
                 settle_ramp_s: float = 1.0, full: tuple[float, float] = (3.5, 5.5), zero: tuple[float, float] = (3.0, 6.0),
                 retarget: float = 0.3, tol: float = 0.05, clip: float = 2.0, flat_name: str | None = "flat",
                 cruise_only: bool = True, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        step = getattr(env, "common_step_counter", None)
        if step is not None and self._step == int(step):
            return self._value
        cmd = env.command_manager.get_command(command_name)
        goal = cmd[:, 0]
        v = heading_speed(env, asset_cfg)
        ok = (cmd[:, 1].abs() <= tol) & (cmd[:, 2].abs() <= tol)
        flat = on_flat(env, command_name, flat_name)
        if flat is not None:
            ok = ok & flat
        if cruise_only:
            ok = ok & env.command_manager.get_term(command_name).is_cruise_env
        new = self.fresh | ((goal - self.cmd0).abs() >= retarget) | (ok & ~self.was_ok)
        self.was_ok = ok.clone()
        self.t = torch.where(new, torch.zeros_like(self.t), self.t + env.step_dt)
        self.cmd0 = torch.where(new, goal, self.cmd0)
        alpha = min(float(env.step_dt) / max(float(window_s), 1e-3), 1.0)
        self.ema = torch.where(new, v, (1.0 - alpha) * self.ema + alpha * v)
        self.fresh = torch.zeros_like(self.fresh)
        w = (((goal - zero[0]) / (full[0] - zero[0])).clamp(0.0, 1.0)
             * ((zero[1] - goal) / (zero[1] - full[1])).clamp(0.0, 1.0))
        # fades in over settle_ramp_s after settle_s (Codex round 48): the launch still sits in the 1 s average
        w = w * ((self.t - settle_s) / max(float(settle_ramp_s), 1e-6)).clamp(0.0, 1.0)
        self._value = (self.ema - goal).abs().clamp(max=clip) * w * ok.to(w.dtype)
        self._step = None if step is None else int(step)
        return self._value
