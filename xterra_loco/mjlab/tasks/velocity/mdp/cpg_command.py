"""CPG contact-schedule command term (critic-only input + reward gate).

The maths lives in :mod:`.cpg` (pure torch); this file wraps it as an mjlab
``CommandTerm`` so the schedule is per-env state that resets per env and
advances once per policy step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import cpg

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class CpgContactCommand(CommandTerm):
    """Per-env CPG contact schedule ``C_t`` [N, 4] in [0, 1] (see ``mdp.cpg``).

    Not a command the policy tracks: it is privileged critic input and the
    gate of the CPG rewards (``cpg_*`` in ``mdp.rewards``). It has no
    ``ranges`` attribute, so the deploy writer skips it.

    * Per-env state (clock, offsets, duty, frequency). A gait is drawn only on
      that env's reset (``resampling_time_range`` is ``(1e9, 1e9)``), so other
      envs are never touched.
    * The clock advances once per policy step by ``env.step_dt`` in
      ``_update_command``. mjlab's step order is rewards -> resets ->
      ``command_manager.compute`` -> observations, so the critic's ``s_t``
      and the reward of ``(s_t, a_t)`` see the same ``C_t``.
    * ``gait_mode="paper_random"`` draws Table I gaits per episode;
      ``"speed_scheduled"`` derives the gait from the twist command every step
      (drive below ``v_drive``, trot above, see ``cpg.speed_scheduled_gait``).
    * ``lock_sensor_name`` (None = off) phase-locks the clock to the robot's
      own wheel touchdowns / liftoffs (``cpg.phase_lock``, gain
      ``lock_gain``), outside drive. The clock then follows the stride the
      robot actually takes, so a blind actor can infer the phase from its
      own leg state instead of facing a hidden random clock.
    """

    cfg: CpgContactCommandCfg

    def __init__(self, cfg: CpgContactCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        if cfg.gait_mode not in ("paper_random", "speed_scheduled"):
            raise ValueError(f"CpgContactCommandCfg.gait_mode {cfg.gait_mode!r} unknown")
        n, dev = self.num_envs, self.device
        self.clock = torch.zeros(n, device=dev)
        self.offsets = torch.zeros(n, cpg.NUM_LEGS, device=dev)
        self.duty = torch.ones(n, cpg.NUM_LEGS, device=dev)
        self.freq = torch.zeros(n, device=dev)
        self.family = torch.zeros(n, dtype=torch.long, device=dev)
        self.contact = torch.ones(n, cpg.NUM_LEGS, device=dev)
        self.prev_found = torch.ones(n, cpg.NUM_LEGS, dtype=torch.bool, device=dev)
        self.metrics["mean_contact"] = torch.zeros(n, device=dev)
        self.metrics["lock_events"] = torch.zeros(n, device=dev)

    def __str__(self) -> str:
        return (
            f"CpgContactCommand:\n\tgait_mode: {self.cfg.gait_mode}\n"
            f"\tsigma: {self.cfg.sigma}\n\tfamily_probs: {self.cfg.family_probs}"
        )

    @property
    def command(self) -> torch.Tensor:
        """Smooth CPG contact state ``[N, 4]`` (FL, FR, RL, RR), in [0, 1]."""
        return self.contact

    def _recompute_contact(self) -> None:
        phases = cpg.leg_phases(self.clock, self.offsets)
        self.contact = cpg.smooth_contact(phases, self.duty, self.cfg.sigma)

    def _apply_speed_schedule(self, env_ids: torch.Tensor | slice) -> None:
        vx = self._env.command_manager.get_command(self.cfg.twist_command_name)[env_ids, 0]
        is_drive, off, duty, freq = cpg.speed_scheduled_gait(
            vx, self.cfg.v_drive, self.cfg.v_top
        )
        self.offsets[env_ids] = off
        self.duty[env_ids] = duty
        self.freq[env_ids] = freq
        self.family[env_ids] = torch.where(is_drive, 2, 0)
        # Drive pins the clock mid-cycle so eq (2) with d=1 reads ~1 (all
        # wheels in stance); the trot clock then resumes from there.
        clk = self.clock[env_ids]
        self.clock[env_ids] = torch.where(is_drive, torch.full_like(clk, 0.5), clk)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        self.clock[env_ids] = torch.rand(n, device=self.device)
        if self.cfg.gait_mode == "paper_random":
            g = cpg.sample_gait(n, self.device, self.cfg.family_probs)
            self.offsets[env_ids] = g.offsets
            self.duty[env_ids] = g.duty
            self.freq[env_ids] = g.freq
            self.family[env_ids] = g.family
        else:
            self._apply_speed_schedule(env_ids)
        self.prev_found[env_ids] = True  # episodes start on four wheels
        phases = cpg.leg_phases(self.clock[env_ids], self.offsets[env_ids])
        self.contact[env_ids] = cpg.smooth_contact(phases, self.duty[env_ids], self.cfg.sigma)

    def _update_command(self) -> None:
        if self.cfg.gait_mode == "speed_scheduled":
            self._apply_speed_schedule(slice(None))
        if self.cfg.lock_sensor_name is not None:
            self._phase_lock()
        self.clock = cpg.advance_clock(self.clock, self.freq, self._env.step_dt)
        self._recompute_contact()

    def _phase_lock(self) -> None:
        found = self._env.scene[self.cfg.lock_sensor_name].data.found
        assert found is not None and found.shape[1] == cpg.NUM_LEGS, (
            "lock sensor must report found with one slot per wheel (FL, FR, RL, RR)"
        )
        found = found > 0
        touchdown = found & ~self.prev_found
        liftoff = ~found & self.prev_found
        self.prev_found = found
        gaited = (self.family != 2).unsqueeze(-1)  # drive keeps its pinned clock
        touchdown &= gaited
        liftoff &= gaited
        self.clock = cpg.phase_lock(
            self.clock, self.offsets, self.duty, touchdown, liftoff, self.cfg.lock_gain
        )
        self.metrics["lock_events"] += (touchdown | liftoff).float().sum(-1)

    def _update_metrics(self) -> None:
        self.metrics["mean_contact"] = self.contact.mean(dim=1)


@dataclass(kw_only=True)
class CpgContactCommandCfg(CommandTermCfg):
    """Config for :class:`CpgContactCommand`."""

    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    """Resample on reset only (one gait per episode)."""
    gait_mode: str = "paper_random"
    """``"paper_random"`` (Table I, per episode) or ``"speed_scheduled"``."""
    sigma: float = cpg.DEFAULT_SIGMA
    """Width of the eq (2) smoothing CDF (not given in the paper; ref [22])."""
    family_probs: tuple[float, ...] | None = None
    """Draw probabilities of Table I's (trot, walk, drive); None = uniform."""
    twist_command_name: str = "twist"
    v_drive: float = 3.0
    """``speed_scheduled``: below this |vx| command [m/s] the gait is drive."""
    v_top: float = 6.0
    """``speed_scheduled``: |vx| [m/s] at which trot reaches its top frequency."""
    lock_sensor_name: str | None = None
    """Contact sensor (``found``, one slot per wheel) whose touchdowns and
    liftoffs phase-lock the clock. None = free-running clock (E2-E5s)."""
    lock_gain: float = 0.3
    """Fraction of the phase error corrected per contact event."""

    def build(self, env: ManagerBasedRlEnv) -> CpgContactCommand:
        return CpgContactCommand(self, env)
