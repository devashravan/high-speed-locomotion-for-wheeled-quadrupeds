"""Phase12 runner config: Phase11's mirror-symmetric adaptive PPO, trained from random weights.

* actor: ``MirrorPhaseAdaptiveModel`` (history encoder -> latent + velocity estimate +
  extrinsics regression, gait clock, left/right mirror) with the Phase12 clock (to 6 Hz);
  the TorchScript export carries the clock and the mirror.
* no warm start: ``--warm_start`` is refused unless ``XT12_ALLOW_WARM=1``. ``--resume_from``
  of a Phase12 checkpoint works and restores the curriculum (speed limits, open rows,
  learning progress, iteration clock).
* PPO from scratch: learning rate 1e-3 with the adaptive-KL schedule (desired KL 0.01),
  entropy 0.005, action std capped at 0.8 (legs) / 0.4 (wheels).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase11_rl_cfg import Phase11ModelCfg, Phase11Runner, dhav1w_phase11_runner_cfg
from .phase12_env_cfg import gait_freq12
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase12ModelCfg(Phase11ModelCfg):
    pass


class Phase12Runner(Phase11Runner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        warm = os.environ.get("XTERRA_WARM_START")
        if warm and os.environ.get("XT12_ALLOW_WARM", "0") != "1":
            raise SystemExit(f"[ERROR] Phase12 trains from scratch; --warm_start {warm} refused "
                             "(set XT12_ALLOW_WARM=1 to override, or use --resume_from for a Phase12 run)")
        saved = {k: os.environ.get(k) for k in ("XT_CURRICULUM_FROM", "XTERRA_TEACHER")}
        os.environ["XT_CURRICULUM_FROM"] = "none"
        os.environ.pop("XTERRA_TEACHER", None)
        try:
            super().__init__(env, train_cfg, log_dir, device, **kwargs)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        print("[INFO] Phase12: " + ("resumed run" if os.environ.get("XTERRA_RESUME_FROM")
                                     else "random initial weights (no warm start)"))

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


def dhav1w_phase12_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase11_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase12ModelCfg, cfg.actor, gait_freq=gait_freq12())
    cfg.algorithm.entropy_coef = _f("XT12_ENTROPY", 0.005)
    cfg.algorithm.learning_rate = _f("XT12_LR", 1.0e-3)
    cfg.max_iterations = int(os.environ.get("XT12_ITERS", 12000))
    cfg.save_interval = int(os.environ.get("XT12_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase12"
    return cfg
