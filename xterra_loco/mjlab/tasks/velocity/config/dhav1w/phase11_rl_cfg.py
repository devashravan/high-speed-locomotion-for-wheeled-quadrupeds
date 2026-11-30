"""Phase11 runner config: Phase10's mirror-symmetric adaptive PPO, reopened for exploration.

* actor: ``MirrorPhaseAdaptiveModel`` with the Phase11 clock (to 5.2 Hz); the export carries it.
* exploration: leg action std may grow to 0.8 (was 0.4), wheel std stays capped at 0.4
  (a per-dimension cap, set by the runner); warm-started leg std raised to at least 0.45;
  entropy 0.004 (was 0.001); adaptive-KL learning rate starts at 1e-4 (was 1e-5).
* curriculum: Phase6's carry-over is replaced. The warm-start checkpoint's speed grid
  is read (a Phase11 grid as is, a 4-bin Phase6-10 grid at medium difficulty); its
  terrain rows are not (Phase11 has one difficulty and its own spawn shares).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase6_rl_cfg import CURRICULUM_FROM_ENV
from .phase10_rl_cfg import Phase10ModelCfg, Phase10Runner, dhav1w_phase10_runner_cfg
from .phase11_env_cfg import gait_freq11
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase11ModelCfg(Phase10ModelCfg):
    pass


class Phase11Runner(Phase10Runner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        src = os.environ.get(CURRICULUM_FROM_ENV)
        if src is None:
            src = os.environ.get("XTERRA_WARM_START")
        before = os.environ.get(CURRICULUM_FROM_ENV)
        os.environ[CURRICULUM_FROM_ENV] = "none"      # no Phase6 carry-over (4-bin grid, 20-row terrain)
        try:
            super().__init__(env, train_cfg, log_dir, device, **kwargs)
        finally:
            if before is None:
                os.environ.pop(CURRICULUM_FROM_ENV, None)
            else:
                os.environ[CURRICULUM_FROM_ENV] = before
        resume = bool(os.environ.get("XTERRA_RESUME_FROM"))
        if not resume and src and src.lower() != "none" and os.path.isfile(src):
            self._carry_limits(src)
        self._exploration(warm=not resume)

    def _carry_limits(self, path: str) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        term = (uenv.cfg.curriculum or {}).get("speed_levels")
        if term is None:
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        if grid is None:
            print(f"[INFO] Phase11: {path} has no speed grid; limits from the seed")
            return
        uenv._xt_speed_grid = [float(v) for v in grid]
        uenv._xt_speed11_last = None                  # re-derive the limits from this grid
        term.func(uenv, torch.zeros(0, dtype=torch.long, device=uenv.device), **term.params)

    def _exploration(self, warm: bool) -> None:
        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True                            # FL, FR, RL, RR x (hip, thigh, calf, wheel)
        leg_cap, wheel_cap = _f("XT11_STD_LEG", 0.8), _f("XT11_STD_WHEEL", 0.4)
        hi = torch.where(wheel, torch.full_like(p, wheel_cap), torch.full_like(p, leg_cap)).detach()
        dist.std_range = [torch.full_like(hi, 1e-6), hi]
        if warm:
            with torch.no_grad():
                p[~wheel] = p[~wheel].clamp(min=_f("XT11_STD_LEG_INIT", 0.45))
        eff = p.detach().clamp(dist.std_range[0], dist.std_range[1])
        print(f"[INFO] Phase11 exploration: std cap legs {leg_cap}, wheels {wheel_cap}; "
              f"effective std legs {float(eff[~wheel].mean()):.3f}, wheels {float(eff[wheel].mean()):.3f}")


def dhav1w_phase11_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase10_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase11ModelCfg, cfg.actor, gait_freq=gait_freq11())
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg,
                                  "std_range": (1e-6, max(_f("XT11_STD_LEG", 0.8), _f("XT11_STD_WHEEL", 0.4)))}
    cfg.algorithm.entropy_coef = _f("XT11_ENTROPY", 0.004)
    cfg.algorithm.learning_rate = _f("XT11_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT11_ITERS", 5000))
    cfg.experiment_name = "mjlab/dhav1w_phase11"
    return cfg
