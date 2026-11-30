"""Yaw-rate correction of the actor's command: the teacher for the yaw drift fix (Phase 4a).

The teacher is the trained actor fed a corrected yaw command. Everything it uses
is in the actor observation (the commanded and the measured yaw rate, 20 frames),
so a student fed the raw observation can learn the same action:

    w_bar_k = mean of the gyro yaw rate over frames max(0, k - window + 1) .. k
    wz'_k   = wz_k + gate_k * clamp(gain * (wz_k - w_bar_k), -max_corr, max_corr)

for every history frame k (each with its own window). The gate leaves turns and
standing alone: 1 for |wz_k| <= wz_full, 0 for |wz_k| >= wz_zero, and likewise
0 below speed_zero and 1 above speed_full of |(vx_k, vy_k)|, linear in between.
Every other observation value is passed through.

Observation layout (deploy.yaml): term-major, oldest frame first. The command
term (vx, vy, wz) is the first block, the gyro (scaled by ``gyro_scale``) the
second; both are 3 values per frame.
"""

from __future__ import annotations

import torch
from torch import nn


class YawCommandCorrection(nn.Module):
    """Corrects the yaw command in a term-major actor observation (see module docstring)."""

    def __init__(
        self,
        gain: float,
        window: int,
        max_corr: float,
        history: int = 20,
        gyro_scale: float = 0.25,
        wz_full: float = 0.15,
        wz_zero: float = 0.30,
        speed_zero: float = 0.10,
        speed_full: float = 0.20,
    ) -> None:
        super().__init__()
        if window < 1 or window > history:
            raise ValueError(f"window {window} must be in [1, {history}]")
        self.gain = float(gain)
        self.window = int(window)
        self.max_corr = float(max_corr)
        self.history = int(history)
        self.gyro_scale = float(gyro_scale)
        self.wz_full = float(wz_full)
        self.wz_zero = float(wz_zero)
        self.speed_zero = float(speed_zero)
        self.speed_full = float(speed_full)

    def correction(self, obs: torch.Tensor) -> torch.Tensor:
        """Per-frame yaw command correction [B, history] (rad/s), gate included."""
        h = self.history
        cmd = obs[:, : 3 * h].reshape(-1, h, 3)
        gyro_z = obs[:, 3 * h : 6 * h].reshape(-1, h, 3)[:, :, 2] / self.gyro_scale
        # Trailing mean over the window, shorter for the oldest frames.
        cs = torch.cumsum(gyro_z, dim=1)
        lag = torch.zeros_like(cs)
        if self.window < h:
            lag[:, self.window :] = cs[:, : h - self.window]
        idx = torch.arange(h, device=obs.device)
        n = torch.clamp(idx + 1, max=self.window).to(obs.dtype)
        w_bar = (cs - lag) / n
        wz = cmd[:, :, 2]
        speed = torch.sqrt(cmd[:, :, 0] ** 2 + cmd[:, :, 1] ** 2)
        g_turn = torch.clamp((self.wz_zero - wz.abs()) / (self.wz_zero - self.wz_full), 0.0, 1.0)
        g_move = torch.clamp((speed - self.speed_zero) / (self.speed_full - self.speed_zero), 0.0, 1.0)
        corr = torch.clamp(self.gain * (wz - w_bar), -self.max_corr, self.max_corr)
        return g_turn * g_move * corr

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.history
        out = obs.clone()
        cols = torch.arange(2, 3 * h, 3, device=obs.device)
        out[:, cols] = obs[:, cols] + self.correction(obs)
        return out


class YawTeacher(nn.Module):
    """A policy fed :class:`YawCommandCorrection`'s observation."""

    def __init__(self, policy: nn.Module, correction: YawCommandCorrection) -> None:
        super().__init__()
        self.policy = policy
        self.correction = correction

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy(self.correction(obs))
