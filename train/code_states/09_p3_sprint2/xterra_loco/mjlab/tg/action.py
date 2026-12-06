"""``GaitTGAction``: the TG teacher's mjlab action term (spec 3C, teacher env only).

The policy emits a 20-d residual (dphi 4 | dp 12 | dv 4, raw units, see ``tg.decoder``). Once per
control step ``process_actions`` runs the stateless ``GaitTGDecoder`` on the state the policy
observed (the ``gait_clock`` command term, the twist command, the robot's TRUE projected gravity and
TRUE forward base velocity) and stores 12 leg joint targets, 4 wheel velocity targets and the decoded 16-d action ``r16`` in
the stock deploy order and units (``Pos_FL, Vel_FL, ...``: what the student's eight stock terms
would have to output to produce the same targets). ``apply_actions`` (every physics substep) writes
those targets exactly as the stock ``JointPositionAction`` / ``JointVelocityAction`` do: position
targets on the leg joints minus the encoder bias, velocity targets on the wheels; the leg velocity
and effort channels stay zero because the 16-d student cannot set them.

Read by:

- ``raw_action`` -> ``r16`` [B, 16]: the actor / critic ``actions`` observation term
  (``mdp.last_action(action_name="tg")``), so the 360-d actor layout is unchanged.
- ``r16`` / ``r16_prev`` / ``r16_prev_prev``: decoded-action history (diagnostics,
  ``rewards.decoded_action_rate_l2``). They shift in place at every ``process_actions``, the same
  timing as the ActionManager's own history, and are zeroed by ``reset`` as the ActionManager
  zeroes its rows.
- ``residual_action`` [B, 20]: the residual L1 penalties; with ``residual_prev`` /
  ``residual_prev_prev`` (same shift and reset as ``r16``) the action-rate family
  (``rewards.residual_action_rate_l2`` / ``residual_smoothness``, spec 5 v2.4). (The
  ActionManager's ``action`` holds the same values; nothing stock reads it in the teacher env.)

Every buffer is allocated in ``__init__`` and written in place (rollouts run under
``torch.inference_mode()``). The decoder computes in float64 internally; it is never cast.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from xterra_loco.mjlab.tg.decoder import (
    DEPLOY_JOINT_NAMES, LEG_COLS, WHEEL_COLS, GaitTGDecoder, default_q16,
)
from xterra_loco.mjlab.tg.profiles import DEFAULT_TABLE_PATH

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

RESIDUAL_DIM = 20


class GaitTGAction(ActionTerm):
    """Residual -> TG -> IK -> PD targets (see the module docstring)."""

    cfg: "GaitTGActionCfg"

    def __init__(self, cfg: "GaitTGActionCfg", env: "ManagerBasedRlEnv") -> None:
        super().__init__(cfg, env)
        ent, dev, n = self._entity, self.device, self.num_envs
        ids, names = ent.find_joints(list(DEPLOY_JOINT_NAMES), preserve_order=True)
        if tuple(names) != DEPLOY_JOINT_NAMES:
            raise ValueError(f"robot joints {names} are not the deploy order {DEPLOY_JOINT_NAMES}")
        ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
        self._leg_ids = ids_t[list(LEG_COLS)]
        self._wheel_ids = ids_t[list(WHEEL_COLS)]
        # r16 is defined against the stock offset (INIT_STATE), which the student's Pos_* terms use
        # through default_joint_pos: the two must agree or the label would be shifted.
        q16 = default_q16(device=dev)
        if not torch.allclose(ent.data.default_joint_pos[:, ids_t], q16.expand(n, 16), atol=1e-6):
            raise ValueError("robot default_joint_pos differs from INIT_STATE; r16 would not match Pos_*")
        soft = ent.data.soft_joint_pos_limits[0, self._leg_ids]           # [12, 2]
        self._decoder = GaitTGDecoder(n, dev, q16, cfg.table_path, step_dt=env.step_dt,
                                      soft_limits=soft)
        z = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self._residual = z(RESIDUAL_DIM)
        self.residual_prev = z(RESIDUAL_DIM)
        self.residual_prev_prev = z(RESIDUAL_DIM)
        self._q_default_legs = q16[list(LEG_COLS)].expand(n, 12).clone()
        self._q_des = self._q_default_legs.clone()
        self._w_des = z(4)
        self._p_n = z(4, 3)
        self.r16 = z(16)
        self.r16_prev = z(16)
        self.r16_prev_prev = z(16)

    # -- properties ------------------------------------------------------------------------------

    @property
    def action_dim(self) -> int:
        return RESIDUAL_DIM

    @property
    def raw_action(self) -> torch.Tensor:
        """[B, 16] decoded action in the stock deploy order / units (= ``r16``)."""
        return self.r16

    @property
    def residual_action(self) -> torch.Tensor:
        """[B, 20] the policy's raw residual of this step."""
        return self._residual

    @property
    def q_des(self) -> torch.Tensor:
        """[B, 12] leg joint targets (leg-major hip, thigh, calf), before the encoder bias."""
        return self._q_des

    @property
    def w_des(self) -> torch.Tensor:
        """[B, 4] wheel velocity targets [rad/s]."""
        return self._w_des

    @property
    def p_n(self) -> torch.Tensor:
        """[B, 4, 3] nominal axle targets (body-fixed hip frame, v2.2)."""
        return self._p_n

    @property
    def decoder(self) -> GaitTGDecoder:
        return self._decoder

    # -- ActionTerm ------------------------------------------------------------------------------

    def process_actions(self, actions: torch.Tensor) -> None:
        cm = self._env.command_manager
        clock = cm.get_term(self.cfg.clock_name)
        twist = cm.get_command(self.cfg.twist_name)
        data = self._entity.data
        out = self._decoder(clock, twist, data.projected_gravity_b, actions, data.root_link_lin_vel_b[:, 0])
        self.residual_prev_prev.copy_(self.residual_prev)
        self.residual_prev.copy_(self._residual)
        self._residual.copy_(actions)
        self._q_des.copy_(out.q_des)
        self._w_des.copy_(out.w_des)
        self._p_n.copy_(out.p_n)
        self.r16_prev_prev.copy_(self.r16_prev)
        self.r16_prev.copy_(self.r16)
        self.r16.copy_(out.raw16)
        clock.add_clamp_count(out.n_clamped, out.n_stance)

    def apply_actions(self) -> None:
        bias = self._entity.data.encoder_bias[:, self._leg_ids]
        self._entity.set_joint_position_target(self._q_des - bias, joint_ids=self._leg_ids)
        self._entity.set_joint_velocity_target(self._w_des, joint_ids=self._wheel_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        # Runs before the commands are resampled (mjlab _reset_idx): zero buffers only.
        if env_ids is None:
            env_ids = slice(None)
        self._residual[env_ids] = 0.0
        self.residual_prev[env_ids] = 0.0
        self.residual_prev_prev[env_ids] = 0.0
        self._q_des[env_ids] = self._q_default_legs[env_ids]
        self._w_des[env_ids] = 0.0
        self._p_n[env_ids] = 0.0
        self.r16[env_ids] = 0.0
        self.r16_prev[env_ids] = 0.0
        self.r16_prev_prev[env_ids] = 0.0


@dataclass(kw_only=True)
class GaitTGActionCfg(ActionTermCfg):
    """Config for :class:`GaitTGAction`. ``entity_name`` is mjlab's name for the robot asset."""

    entity_name: str = "robot"
    clock_name: str = "gait_clock"
    twist_name: str = "twist"
    table_path: str | Path = DEFAULT_TABLE_PATH

    def build(self, env: "ManagerBasedRlEnv") -> GaitTGAction:
        return GaitTGAction(self, env)
