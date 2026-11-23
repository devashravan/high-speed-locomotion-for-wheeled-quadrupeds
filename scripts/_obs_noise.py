"""Training-style sensor noise for the sim2sim recorders.

Off by default: the drivers feed the policy exact simulator readings unless
asked. Two independent pieces, matching the training env (same flag names and
meaning as ``eval_scenario_dhav1w.py``):

* **Encoder bias** (``--encoder-bias B``): one constant offset per leg joint,
  ``U(-B, B)`` rad, drawn at every rollout reset (training: 0.015). Same
  semantics as mjlab's ``dr.encoder_bias``: the actor sees ``q + bias``
  (``joint_pos_biased``) and ``JointPositionAction`` subtracts the bias from
  the target, so the PD loop runs in the encoder frame. Use
  :meth:`ObsNoise.observe` for the obs and :meth:`ObsNoise.pd_target` for the
  PD loop. Wheels get none (zeroed in the obs, velocity-controlled).
* **Per-step noise** (``--obs-noise K``): fresh uniform noise on the raw
  (pre-clip, pre-scale) actor terms every policy step, at K times the levels in
  the checkpoint's ``deploy.yaml`` (1 = training).

Both draw from one seeded RNG (``--noise-seed``), so a run is repeatable.
"""

from __future__ import annotations

import argparse

import numpy as np

# Raw half-widths used when deploy.yaml has no noise block (pre-v2 descriptors).
_FALLBACK_NOISE = {
    "base_ang_vel": 0.2,        # rad/s
    "projected_gravity": 0.05,
    "joint_pos_rel": 0.01,      # rad, all 16 slots (wheel slots too, after zeroing)
    "joint_vel_rel": 0.5,       # rad/s
}


def add_obs_noise_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("sensor noise (off by default)")
    g.add_argument(
        "--encoder-bias", type=float, default=0.0, metavar="B",
        help="Per-leg-joint encoder offset U(-B, B) rad, drawn per rollout and applied "
             "to the obs and the PD target like training (training: 0.015).")
    g.add_argument(
        "--obs-noise", type=float, default=0.0, metavar="K",
        help="Per-step actor obs noise as a multiple of the training noise in "
             "deploy.yaml (1 = same, 0 = off).")
    g.add_argument(
        "--noise-seed", type=int, default=0,
        help="Seed for the encoder bias and obs noise draws.")


def noise_levels_from_deploy(deploy_cfg: dict | None) -> dict:
    """Raw uniform half-widths per actor term: deploy.yaml, else the fallback table."""
    levels = dict(_FALLBACK_NOISE)
    for term in (deploy_cfg or {}).get("observations") or []:
        nz = term.get("noise") or {}
        if term.get("name") in levels and "n_min" in nz and "n_max" in nz:
            levels[term["name"]] = 0.5 * (float(nz["n_max"]) - float(nz["n_min"]))
    return levels


class ObsNoise:
    """Encoder bias + per-step actor obs noise, over the 16 policy joints."""

    def __init__(self, leg_cols, num_joints: int, encoder_bias: float = 0.0,
                 obs_noise: float = 0.0, levels: dict | None = None, seed: int = 0) -> None:
        self.leg_cols = np.asarray(leg_cols, dtype=int)
        self.num_joints = int(num_joints)
        self.encoder_bias = float(encoder_bias)
        self.scale = float(obs_noise)
        self.levels = dict(levels or _FALLBACK_NOISE)
        self.rng = np.random.default_rng(seed)
        self.bias = np.zeros(self.num_joints, dtype=np.float32)

    @classmethod
    def from_args(cls, args, leg_cols, num_joints: int, deploy_cfg: dict | None) -> "ObsNoise":
        return cls(leg_cols, num_joints,
                   encoder_bias=getattr(args, "encoder_bias", 0.0),
                   obs_noise=getattr(args, "obs_noise", 0.0),
                   levels=noise_levels_from_deploy(deploy_cfg),
                   seed=getattr(args, "noise_seed", 0))

    def describe(self) -> str:
        parts = []
        if self.encoder_bias > 0.0:
            parts.append(f"encoder bias U(+-{self.encoder_bias:g}) rad per rollout")
        if self.scale > 0.0:
            lv = ", ".join(f"{k} +-{self.scale * v:g}" for k, v in self.levels.items())
            parts.append(f"obs noise x{self.scale:g} ({lv})")
        return "; ".join(parts) if parts else "off (exact simulator readings)"

    def reset(self) -> np.ndarray:
        """Draw a new encoder bias (call once per rollout). Returns it."""
        self.bias = np.zeros(self.num_joints, dtype=np.float32)
        if self.encoder_bias > 0.0:
            self.bias[self.leg_cols] = self.rng.uniform(
                -self.encoder_bias, self.encoder_bias, len(self.leg_cols))
        return self.bias

    def _u(self, term: str, n: int) -> np.ndarray:
        w = self.scale * self.levels[term]
        return self.rng.uniform(-w, w, n).astype(np.float32)

    def observe(self, joint_pos_rel, jvel, ang_vel, proj_grav):
        """Noisy copies of the raw actor terms; the inputs are left untouched.

        ``joint_pos_rel`` must already have its wheel slots zeroed (training
        zeroes them in the term function, then adds noise on top).
        """
        joint_pos_rel = joint_pos_rel + self.bias
        if self.scale <= 0.0:
            return joint_pos_rel, jvel, ang_vel, proj_grav
        return (joint_pos_rel + self._u("joint_pos_rel", len(joint_pos_rel)),
                jvel + self._u("joint_vel_rel", len(jvel)),
                ang_vel + self._u("base_ang_vel", 3),
                proj_grav + self._u("projected_gravity", 3))

    def pd_target(self, targets: np.ndarray) -> np.ndarray:
        """Targets in the true joint frame (target - bias); wheel entries unchanged."""
        return targets - self.bias
