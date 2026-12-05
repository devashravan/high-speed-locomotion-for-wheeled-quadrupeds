"""Copy stage on a slower wheel (4 Dec wheel change): TrackBCPPO whose TEACHER sees the wheel speeds rescaled
to the parent's 40 rad/s wheel.

Each env runs with its own top wheel speed W (event ``wheel_max_speed``). A parent trained on the 40 rad/s wheel
launches its sprint gait only once the wheels pass a speed it learned on that wheel, so on a W = 34 wheel it never
gets there and stays rolling (m22: 3.96 m/s at W 34). Shown the wheel speeds times 40 / W, the same parent keeps
its sprint (m22 wrapped: 6.59 / 6.53 / 6.46 / 6.32 m/s at W 35 / 34 / 33 / 31, no falls).

Here the copy targets (parent anchor, posture / turn teacher jits, and the row sets built from the observation)
are all computed on that rescaled view; the student acts on, and is scored against, the TRUE observation. The
scale comes from the extra observation group ``xt_wscale`` ([N, 1] = 40 / W, privileged, not in the actor or
critic groups) that the rollout storage keeps with every transition, so it is aligned with its own observation.
The student cannot read W: across envs with different W it has to tell from its own wheel-speed history when the
wheels stop gaining, rather than from a fixed wheel-speed threshold.

Env var XT_WW_TEACH (default 1): 0 = plain TrackBCPPO targets (teacher on the true observation), for an A/B run.
"""
from __future__ import annotations

import os

import torch

from .estimator import ONE_STEP_WIDTH
from .joint_bc import WHEELS, TrackBCPPO

WSCALE_KEY = "xt_wscale"
JOINT_VEL_TERM_START = 25      # actor terms 3 3 3 16 16 16 3 (per frame): joint_vel starts at 25 x history


def wheel_view(actor_obs: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Copy of the term-major actor observation with every frame's wheel velocities multiplied by ``scale``
    ([n] or [n, 1])."""
    h = actor_obs.shape[-1] // ONE_STEP_WIDTH
    cols = torch.tensor([JOINT_VEL_TERM_START * h + 16 * f + w for f in range(h) for w in WHEELS],
                        device=actor_obs.device)
    y = actor_obs.clone()
    y[:, cols] = y[:, cols] * scale.reshape(-1, 1).to(y.dtype)
    return y


class WheelTrackBCPPO(TrackBCPPO):
    def __init__(self, actor, critic, storage, **kw) -> None:
        super().__init__(actor, critic, storage, **kw)
        self._ww_teach = os.environ.get("XT_WW_TEACH", "1") == "1"
        print(f"[INFO] WheelTrackBCPPO: teacher wheel view {'ON (x 40 / W)' if self._ww_teach else 'OFF'}")

    def _d2_target(self, obs):
        if not self._ww_teach or WSCALE_KEY not in obs.keys():
            return super()._d2_target(obs)
        view = obs.clone()
        view["actor"] = wheel_view(obs["actor"], obs[WSCALE_KEY])
        return super()._d2_target(view)

    def update(self) -> dict[str, float]:
        out = super().update()
        if WSCALE_KEY in self.storage.observations.keys():
            w = 40.0 / self.storage.observations[WSCALE_KEY].flatten()
            out["ww_wheel_max_mean"] = float(w.mean())
            out["ww_wheel_max_min"] = float(w.min())
            out["ww_wheel_max_max"] = float(w.max())
        return out
