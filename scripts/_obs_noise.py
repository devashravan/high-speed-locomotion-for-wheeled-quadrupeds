"""Training-style sensor model for the MuJoCo eval scripts (off by default).

Two parts, each switched on by its own flag:

  --encoder-bias B   a fixed offset U(-B, B) rad per leg joint, drawn at every
                     reset (training: the ``encoder_bias`` DR event, +-0.015).
                     The encoder reads q + b, so the policy sees the biased
                     position AND the onboard PD acts on it: the motor drives
                     the true joint to target - b.
  --obs-noise        per-step uniform noise on the actor terms, ranges read
                     from deploy.yaml's ``observations[*].noise`` (the ones
                     the policy was trained with).

Logs and metrics keep the true state; only what the policy sees and what the
PD loop tracks change.
"""

from __future__ import annotations

import argparse

import numpy as np
import yaml

# deploy.yaml term name -> argument of ObsNoise.observe
_TERMS = {
    "joint_pos_rel": "jpos",
    "joint_vel_rel": "jvel",
    "base_ang_vel": "ang_vel",
    "projected_gravity": "grav",
}


def add_obs_noise_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("sensor model (off by default)")
    g.add_argument("--encoder-bias", type=float, default=0.0, metavar="RAD",
                   help="Per-leg-joint encoder offset U(-RAD, RAD), redrawn each reset "
                        "(training uses 0.015). 0 = off.")
    g.add_argument("--obs-noise", action="store_true",
                   help="Add the training observation noise from deploy.yaml to the "
                        "policy's IMU and joint readings.")
    g.add_argument("--noise-seed", type=int, default=0,
                   help="Seed for the encoder bias and observation noise.")


class ObsNoise:
    def __init__(self, leg_cols, num_joints: int, encoder_bias: float = 0.0,
                 ranges: dict | None = None, seed: int = 0):
        self.leg_cols = np.asarray(list(leg_cols), dtype=int)
        self.num_joints = int(num_joints)
        self.encoder_bias = float(encoder_bias)
        self.ranges = dict(ranges or {})  # observe-arg -> (n_min, n_max)
        self.rng = np.random.default_rng(seed)
        self.bias = np.zeros(self.num_joints, dtype=np.float32)

    @classmethod
    def from_args(cls, args, leg_cols, num_joints: int, deploy_cfg_path=None) -> "ObsNoise":
        ranges = {}
        if getattr(args, "obs_noise", False):
            if deploy_cfg_path is None:
                raise SystemExit("--obs-noise needs a deploy.yaml next to the policy (or --deploy-cfg)")
            if isinstance(deploy_cfg_path, dict):  # already parsed
                deploy = deploy_cfg_path
            else:
                with open(deploy_cfg_path, encoding="utf-8") as f:
                    deploy = yaml.safe_load(f)
            for term in deploy.get("observations", []):
                key = _TERMS.get(term.get("name"))
                noise = term.get("noise")
                if key and noise and noise.get("type") == "UniformNoiseCfg":
                    ranges[key] = (float(noise["n_min"]), float(noise["n_max"]))
        return cls(leg_cols, num_joints, getattr(args, "encoder_bias", 0.0), ranges,
                   getattr(args, "noise_seed", 0))

    @property
    def active(self) -> bool:
        return self.encoder_bias > 0.0 or bool(self.ranges)

    def describe(self) -> str:
        if not self.active:
            return "off (exact simulator readings)"
        parts = []
        if self.encoder_bias > 0.0:
            parts.append(f"encoder bias U(+-{self.encoder_bias:g}) rad on leg joints")
        for k, (lo, hi) in self.ranges.items():
            parts.append(f"{k} U({lo:g}, {hi:g})")
        return ", ".join(parts)

    def reset(self) -> None:
        self.bias[:] = 0.0
        if self.encoder_bias > 0.0:
            self.bias[self.leg_cols] = self.rng.uniform(
                -self.encoder_bias, self.encoder_bias, len(self.leg_cols))

    def pd_target(self, targets: np.ndarray) -> np.ndarray:
        """Target the PD loop drives the TRUE joint to (encoder reads q + b)."""
        if self.encoder_bias <= 0.0:
            return targets
        out = np.array(targets, dtype=np.float64, copy=True)
        out[self.leg_cols] -= self.bias[self.leg_cols]
        return out

    def _u(self, key: str, x: np.ndarray, cols=None) -> np.ndarray:
        r = self.ranges.get(key)
        if r is None:
            return x
        x = np.array(x, dtype=np.float32, copy=True)
        if cols is None:
            x += self.rng.uniform(r[0], r[1], x.shape).astype(np.float32)
        else:
            x[cols] += self.rng.uniform(r[0], r[1], len(cols)).astype(np.float32)
        return x

    def observe(self, jpos_rel, jvel, ang_vel, grav):
        """What the policy sees. Wheel position entries stay 0 (not observed)."""
        jpos = np.array(jpos_rel, dtype=np.float32, copy=True)
        jpos[self.leg_cols] += self.bias[self.leg_cols]
        jpos = self._u("jpos", jpos, self.leg_cols)
        return jpos, self._u("jvel", jvel), self._u("ang_vel", ang_vel), self._u("grav", grav)
