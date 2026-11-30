"""Phase13 runner config: Phase11's mirror-symmetric adaptive PPO, warm-started from ``p8_4400_mirror``.

* actor: ``MirrorPhaseAdaptiveModel`` with the Phase11 clock (to 5.2 Hz); the export carries it.
* exploration (fixes Phase12's stuck noise): the std cap is a clamp, and a clamp passes no
  gradient above its bound, so a raw std above the cap could never come down (Phase12: legs
  0.8 for 8000 iterations; p8_4400_mirror's wheels sit at 0.85-1.03 against a 0.4 cap). Every
  raw std is put INSIDE its cap at the start (legs 0.30-0.45 under a 0.5 cap, wheels <= 0.36
  under 0.4), so PPO can lower it.
* PPO: learning rate 1e-4 (warm start), adaptive KL, entropy 0.002.
* speed limits start from ``SEED_13`` (the warm-start checkpoint's 13 x 4 grid does not match
  the 8 Phase13 terrain types).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase11_rl_cfg import Phase11ModelCfg, Phase11Runner, dhav1w_phase11_runner_cfg
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def std_caps13() -> tuple[float, float]:
    return _f("XT13_STD_LEG", 0.5), _f("XT13_STD_WHEEL", 0.4)


def std_inside_caps(p: torch.Tensor, leg_cap: float, wheel_cap: float, leg_min: float | None,
                    margin: float = 0.9) -> torch.Tensor:
    """Raw std per action dim moved inside its cap (x ``margin``); legs raised to ``leg_min`` if given.
    Order: FL, FR, RL, RR x (hip, thigh, calf, wheel)."""
    wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
    wheel[3::4] = True
    hi = torch.where(wheel, torch.full_like(p, wheel_cap * margin), torch.full_like(p, leg_cap * margin))
    out = torch.minimum(p, hi)
    if leg_min is not None:
        out = torch.where(wheel, out, out.clamp(min=min(leg_min, leg_cap * margin)))
    return out


@dataclass
class Phase13ModelCfg(Phase11ModelCfg):
    pass


class Phase13Runner(Phase11Runner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        warm = os.environ.get("XTERRA_WARM_START")
        resume = os.environ.get("XTERRA_RESUME_FROM")
        print("[INFO] Phase13: " + (f"resumed {resume}" if resume else f"warm start {warm}" if warm
                                    else "random initial weights (no warm start given)"))

    def _carry_limits(self, path: str) -> None:
        print("[INFO] Phase13: speed limits from SEED_13 (warm-start grid not carried)")

    def _exploration(self, warm: bool) -> None:
        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        leg_cap, wheel_cap = std_caps13()
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True
        hi = torch.where(wheel, torch.full_like(p, wheel_cap), torch.full_like(p, leg_cap)).detach()
        dist.std_range = [torch.full_like(hi, 1e-6), hi]
        with torch.no_grad():
            p.copy_(std_inside_caps(p.detach(), leg_cap, wheel_cap,
                                    _f("XT13_STD_LEG_INIT", 0.30) if warm else None))
        print(f"[INFO] Phase13 exploration: std cap legs {leg_cap}, wheels {wheel_cap}; "
              f"start legs {float(p[~wheel].mean()):.3f}, wheels {float(p[wheel].mean()):.3f} (inside the caps)")

    def _restore_terrain(self, state: dict) -> None:
        # rl/runner.py reads "speed_cap_x" from the speed curriculum; speed_cells11 logs it as "fleet_cap".
        uenv = getattr(self.env, "unwrapped", self.env)
        term = (uenv.cfg.curriculum or {}).get("speed_levels")
        if term is None:
            return super()._restore_terrain(state)
        func = term.func

        def _with_cap(*a, **kw):
            out = func(*a, **kw)
            if isinstance(out, dict) and "speed_cap_x" not in out and "fleet_cap" in out:
                out = {**out, "speed_cap_x": out["fleet_cap"]}
            return out

        term.func = _with_cap
        try:
            super()._restore_terrain(state)
        finally:
            term.func = func


def dhav1w_phase13_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase11_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase13ModelCfg, cfg.actor)
    leg_cap, wheel_cap = std_caps13()
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, max(leg_cap, wheel_cap))}
    cfg.algorithm.entropy_coef = _f("XT13_ENTROPY", 0.002)
    cfg.algorithm.learning_rate = _f("XT13_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT13_ITERS", 5000))
    cfg.save_interval = int(os.environ.get("XT13_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase13"
    return cfg
