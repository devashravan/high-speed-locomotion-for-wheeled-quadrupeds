"""Velocity-estimator PPO plus a predictive same-side wheel-clearance loss.

Why a loss and not only a reward. The PS scores "No self collisions", and on
every branch the self-contacts that remain are the SAME-SIDE front and rear
wheels (FL-RL, FR-RR): 74 of 98 self-contact endings in Soumil's probe, all of
them on rith-run's hidden-gate stand-in. A contact is produced by the simulator,
so PPO only learns about it through the return (the ``self_contact``
termination). The pose that causes it, however, is a smooth function of the
policy's own output: the actions are joint position targets, and where those
targets send the two wheels follows from the leg kinematics. That part can be
differentiated and trained directly.

The loss. For each side, with ``q`` / ``qd`` the leg joint positions and
velocities read from the newest observation frame and ``a`` the action mean:

    q*      = q_default + scale * a                                  (PD target)
    tau     = tau_max * tanh(kp (q* - q) / tau_max) - kd * qd        (PD, soft-saturated)
    q_pred  = q + qd * T + 0.5 * (tau / I) * T^2                      (one PD step ahead)
    gap     = || axle_front(q_pred) - axle_rear(q_pred) ||            (leg forward kinematics)
    L_clear = mean( sum_sides relu(d_min - gap)^2 )

``T`` is the lookahead (latency + one policy step). rith-run measured the wheel
contacts at 13-38 ms of latency; at a closing speed of ~5 m/s that is up to
0.19 m of travel, so a clearance test on the pose commanded NOW (or a fixed 5 cm
margin) would miss them. ``qd * T`` carries the legs' current closing speed and
the torque term what the new target adds to it; the gradient reaches the policy
through ``q*``. ``tanh`` keeps a gradient where a hard torque clip would have
none. The hinge is zero whenever the predicted gap is above ``d_min``, so a
gait that keeps its wheels apart is not touched.

``I`` (reflected swing-leg inertia per joint) is an estimate from the MJCF link
masses, and a stance leg does not follow this free-leg model; the loss is a
regulariser that steers the mean action, and the termination stays the ground
truth. It runs as its own pass over the rollout (own Adam, before PPO's update,
like the estimator pass), so rsl_rl's PPO update is used unchanged.

Also here: ``unfreeze_std``. rsl_rl builds the action Normal from
``std.clamp(std_range)``, so a std entry above the cap has zero gradient; the
stability runs logged ``mean_std`` = 0.5 (the cap) on every iteration.
``std_unfreeze.unfreeze_clamped_std`` (Soumil / rith-run) moves such entries to
0.9 x the cap at load time so the std can learn again.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .std_unfreeze import unfreeze_clamped_std
from .velocity_estimator_ppo import VelocityEstimatorPPO

# xmls/dhav1w.xml, base frame [m]. Legs in deploy order FL, FR, RL, RR.
HIP_X, HIP_Y = 0.2235, 0.0535          # base -> hip link
THIGH_Y = 0.09815                      # hip link -> thigh link
CALF_Z = -0.25                         # thigh link -> calf link
AXLE_Y, AXLE_Z = 0.04596966, -0.22088353  # calf link -> wheel centre
WHEEL_RADIUS = 0.086
_SX = (1.0, 1.0, -1.0, -1.0)           # front / rear
_SY = (1.0, -1.0, 1.0, -1.0)           # left / right
_SIDES = ((0, 2), (1, 3))              # (front, rear) leg index per side

# Per leg joint (hip abduction, thigh, calf).
_TAU_MAX = (40.0, 40.0, 80.0)          # README: hip / thigh 40 N.m, knee 80 N.m
_INERTIA = (0.25, 0.13, 0.056)         # swing leg about each joint [kg m^2], from MJCF masses
_ACTION_SCALE = (0.125, 0.25, 0.25)    # deploy.yaml
_TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)  # actor obs terms, in order
_JOINT_POS_TERM, _JOINT_VEL_TERM = 3, 4
_JOINT_VEL_SCALE = 0.05                # deploy.yaml: joint_vel_rel scale


def axle_positions(q_leg: torch.Tensor) -> torch.Tensor:
    """Wheel-centre positions in the base frame.

    ``q_leg``: ``[..., 4, 3]`` joint angles (hip abduction about x, thigh about
    y, calf about y) for FL, FR, RL, RR. Returns ``[..., 4, 3]``.
    """
    sx = q_leg.new_tensor(_SX)
    sy = q_leg.new_tensor(_SY)
    qh, qt, qc = q_leg.unbind(dim=-1)
    # calf frame -> thigh frame: R_y(qc) (0, sy*AXLE_Y, AXLE_Z) + (0, 0, CALF_Z)
    x1 = AXLE_Z * torch.sin(qc)
    z1 = AXLE_Z * torch.cos(qc) + CALF_Z
    # thigh frame -> hip frame: R_y(qt) (.) + (0, sy*THIGH_Y, 0)
    x2 = x1 * torch.cos(qt) + z1 * torch.sin(qt)
    z2 = -x1 * torch.sin(qt) + z1 * torch.cos(qt)
    y2 = sy * (AXLE_Y + THIGH_Y)
    # hip frame -> base frame: R_x(qh) (.) + (sx*HIP_X, sy*HIP_Y, 0)
    y3 = y2 * torch.cos(qh) - z2 * torch.sin(qh)
    z3 = y2 * torch.sin(qh) + z2 * torch.cos(qh)
    return torch.stack((x2 + sx * HIP_X, y3 + sy * HIP_Y, z3), dim=-1)


def same_side_gaps(q_leg: torch.Tensor) -> torch.Tensor:
    """``[..., 2]``: distance between the front and rear wheel centres, left and right."""
    p = axle_positions(q_leg)
    return torch.stack([torch.linalg.norm(p[..., f, :] - p[..., r, :], dim=-1) for f, r in _SIDES], dim=-1)


def predict_leg_positions(
    q: torch.Tensor, qd: torch.Tensor, q_target: torch.Tensor, kp: float, kd: float, lookahead_s: float
) -> torch.Tensor:
    """One soft-saturated PD step ahead for the 12 leg joints (``[..., 4, 3]`` each)."""
    tau_max = q.new_tensor(_TAU_MAX)
    inertia = q.new_tensor(_INERTIA)
    tau = tau_max * torch.tanh(kp * (q_target - q) / tau_max) - kd * qd
    return q + qd * lookahead_s + 0.5 * (tau / inertia) * lookahead_s**2


class ClearanceVelocityEstimatorPPO(VelocityEstimatorPPO):
    """:class:`VelocityEstimatorPPO` + the predictive wheel-clearance pass (module docstring)."""

    def __init__(
        self,
        actor,
        critic,
        storage,
        *,
        clearance_weight: float = 10.0,
        clearance_learning_rate: float = 1.0e-4,
        clearance_margin: float = 0.03,
        clearance_lookahead_s: float = 0.06,
        clearance_history_frames: int = 6,
        clearance_kp: float = 40.0,
        clearance_kd: float = 1.0,
        clearance_default_leg_pos: tuple[float, ...] = (),
        unfreeze_std: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(actor, critic, storage, **kwargs)
        self.clearance_weight = float(clearance_weight)
        self.clearance_d_min = 2.0 * WHEEL_RADIUS + float(clearance_margin)
        self.clearance_lookahead_s = float(clearance_lookahead_s)
        self.clearance_kp, self.clearance_kd = float(clearance_kp), float(clearance_kd)
        self._unfreeze_std = bool(unfreeze_std)
        if len(clearance_default_leg_pos) != 12:
            raise ValueError("clearance_default_leg_pos must list the 12 default leg joint angles "
                             "(FL, FR, RL, RR x hip, thigh, calf)")
        self._q_default = torch.tensor(clearance_default_leg_pos, dtype=torch.float32).view(4, 3)
        h = int(clearance_history_frames)
        offs = [h * sum(_TERM_DIMS[:k]) for k in range(len(_TERM_DIMS))]
        self._pos_start = offs[_JOINT_POS_TERM] + (h - 1) * _TERM_DIMS[_JOINT_POS_TERM]
        self._vel_start = offs[_JOINT_VEL_TERM] + (h - 1) * _TERM_DIMS[_JOINT_VEL_TERM]
        self._obs_dim = h * sum(_TERM_DIMS)
        params = [p for n, p in self._raw_actor.named_parameters()
                  if p.requires_grad and "estimator" not in n and "std" not in n]
        self.clearance_optimizer = torch.optim.Adam(params, lr=float(clearance_learning_rate))
        self._clearance_params = params

    # -- helpers ---------------------------------------------------------- #
    def _leg_state(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Leg joint positions and velocities ``[B, 4, 3]`` from the newest obs frame."""
        if actor_obs.shape[-1] != self._obs_dim:
            raise ValueError(f"actor obs width {actor_obs.shape[-1]} != {self._obs_dim}: "
                             "check clearance_history_frames")
        q_def = self._q_default.to(actor_obs.device)
        pos = actor_obs[..., self._pos_start:self._pos_start + 16].reshape(-1, 4, 4)[..., :3]
        vel = actor_obs[..., self._vel_start:self._vel_start + 16].reshape(-1, 4, 4)[..., :3]
        return pos + q_def, vel / _JOINT_VEL_SCALE

    def clearance_loss(self, actor_obs: torch.Tensor, action_mean: torch.Tensor):
        """``(loss, violation fraction, smallest predicted gap)`` for one batch."""
        q, qd = self._leg_state(actor_obs.detach())
        scale = action_mean.new_tensor(_ACTION_SCALE)
        a_leg = action_mean.reshape(-1, 4, 4)[..., :3]
        q_target = self._q_default.to(action_mean.device) + scale * a_leg
        q_pred = predict_leg_positions(q, qd, q_target, self.clearance_kp, self.clearance_kd,
                                       self.clearance_lookahead_s)
        gap = same_side_gaps(q_pred)
        short = torch.clamp(self.clearance_d_min - gap, min=0.0)
        loss = torch.square(short).sum(dim=-1).mean()
        return loss, (short > 0).any(dim=-1).float().mean().detach(), gap.min().detach()

    # -- PPO hooks -------------------------------------------------------- #
    def update(self) -> dict[str, float]:
        total, viol, n, gap_min = 0.0, 0.0, 0, float("inf")
        if self.clearance_weight > 0.0:
            for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
                self.actor(batch.observations, masks=batch.masks,
                           hidden_state=batch.hidden_states[0], stochastic_output=True)
                mean = self.actor.output_distribution_params[0]
                loss, frac, gmin = self.clearance_loss(batch.observations["actor"], mean)
                if loss.item() > 0.0:
                    self.clearance_optimizer.zero_grad()
                    (self.clearance_weight * loss).backward()
                    nn.utils.clip_grad_norm_(self._clearance_params, self.max_grad_norm)
                    self.clearance_optimizer.step()
                total += loss.item()
                viol += float(frac)
                gap_min = min(gap_min, float(gmin))
                n += 1
        loss_dict = super().update()
        loss_dict["clearance"] = total / max(n, 1)
        loss_dict["clearance_violation"] = viol / max(n, 1)
        if n:
            loss_dict["clearance_gap_min"] = gap_min
        return loss_dict

    def save(self) -> dict:
        saved = super().save()
        saved["clearance_optimizer_state_dict"] = self.clearance_optimizer.state_dict()
        return saved

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        resume = super().load(loaded_dict, load_cfg, strict)
        want_opt = load_cfg is None or load_cfg.get("optimizer")
        if want_opt and "clearance_optimizer_state_dict" in loaded_dict:
            self.clearance_optimizer.load_state_dict(loaded_dict["clearance_optimizer_state_dict"])
        if self._unfreeze_std:
            dist = getattr(self._raw_actor, "distribution", None)
            if dist is not None and hasattr(dist, "std_range"):
                moved = unfreeze_clamped_std(dist, optimizer=getattr(self, "optimizer", None))
                if moved:
                    print(f"[INFO] std unfreeze: {len(moved)} action dims {moved} were above the std cap "
                          f"{float(dist.std_range[1]):g} (zero gradient); set to 0.9 x cap")
        return resume
