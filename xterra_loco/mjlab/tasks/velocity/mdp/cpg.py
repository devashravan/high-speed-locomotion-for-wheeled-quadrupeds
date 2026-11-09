"""Central pattern generator (CPG) for per-wheel contact schedules.

Implements eqs (1)-(2) and Table I of "Learning Robust and Flexible Locomotion
of Wheel-Legged Quadruped Robots in Complex Terrains" (IROS 2025). Pure torch,
no simulator, so the maths is unit-testable on CPU (tests/test_cpg.py).

Clock (eq 1). The paper writes ``g_{i,t} = mod(mod(g_{i,t-1} + f dt, 1) + phi_i, 1)``.
Read as a per-leg recursion it adds ``phi_i`` again every step, so a leg with
offset 0.5 would jump half a cycle each step. Following ref [22] (where the
formulation comes from), one shared clock advances and the per-leg offset is
applied on top:

    g_t   = mod(g_{t-1} + f dt, 1)
    g_i,t = mod(g_t + phi_i, 1)

Smooth contact state (eq 2), with Phi the normal CDF of width sigma:

    C_i = Phi(g_i)(1 - Phi(g_i - d_i)) + Phi(g_i - 1)(1 - Phi(g_i - d_i - 1))

C_i ~ 1 for g_i in (0, d_i) (stance), ~ 0 for g_i in (d_i, 1) (swing). The
paper does not give sigma; 0.07 is the value used by ref [22].

Order of legs everywhere: FL, FR, RL, RR (the ``wheels_ground_contact``
sensor order).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

NUM_LEGS = 4
DEFAULT_SIGMA = 0.07


@dataclass(frozen=True)
class GaitFamily:
    """One row group of Table I: candidate offsets + duty / frequency ranges."""

    name: str
    offsets: tuple[tuple[float, float, float, float], ...]
    duty_range: tuple[float, float]
    freq_range: tuple[float, float]


# Table I of the paper, legs ordered FL, FR, RL, RR.
TABLE_I: tuple[GaitFamily, ...] = (
    GaitFamily(
        "trot",
        ((0.5, 0.0, 0.0, 0.5), (0.0, 0.5, 0.5, 0.0)),
        (0.3, 0.6),
        (0.6, 2.0),
    ),
    GaitFamily(
        "walk",
        ((0.4, 0.0, 0.0, 0.4), (0.0, 0.4, 0.4, 0.0)),
        (0.55, 0.85),
        (0.6, 1.6),
    ),
    GaitFamily(
        "drive",
        (
            (0.0, 0.25, 0.5, 0.75),
            (0.25, 0.5, 0.75, 0.0),
            (0.75, 0.5, 0.25, 0.0),
            (0.5, 0.75, 0.0, 0.25),
            (1.0, 1.0, 1.0, 1.0),
        ),
        (1.0, 1.0),
        (0.0, 1.0),
    ),
)
GAIT_NAMES: tuple[str, ...] = tuple(g.name for g in TABLE_I)


def advance_clock(g: torch.Tensor, freq: torch.Tensor, dt: float) -> torch.Tensor:
    """Shared clock of eq (1): ``mod(g + f dt, 1)``. ``g``, ``freq``: [B]."""
    return torch.remainder(g + freq * dt, 1.0)


def leg_phases(g: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Per-leg phase ``mod(g + phi_i, 1)``. ``g``: [B], ``offsets``: [B, 4]."""
    return torch.remainder(g.unsqueeze(-1) + offsets, 1.0)


def _cdf(x: torch.Tensor, sigma: float) -> torch.Tensor:
    return torch.special.ndtr(x / sigma)


def smooth_contact(
    phases: torch.Tensor, duty: torch.Tensor, sigma: float = DEFAULT_SIGMA
) -> torch.Tensor:
    """Smooth contact state of eq (2), in [0, 1]. ``phases``, ``duty``: [B, 4]."""
    g = phases
    c = _cdf(g, sigma) * (1.0 - _cdf(g - duty, sigma)) + _cdf(g - 1.0, sigma) * (
        1.0 - _cdf(g - duty - 1.0, sigma)
    )
    return c.clamp(0.0, 1.0)


@dataclass
class GaitSample:
    family: torch.Tensor  # [n] long, index into TABLE_I
    offsets: torch.Tensor  # [n, 4]
    duty: torch.Tensor  # [n, 4]
    freq: torch.Tensor  # [n]


def sample_gait(
    n: int,
    device: torch.device | str,
    family_probs: tuple[float, ...] | None = None,
    table: tuple[GaitFamily, ...] = TABLE_I,
    generator: torch.Generator | None = None,
) -> GaitSample:
    """Draw ``n`` gaits per Table I: a family, one of its offset rows, then a
    duty factor (shared by the four legs) and a frequency uniformly in the
    family's ranges."""
    probs = torch.tensor(
        family_probs if family_probs is not None else [1.0] * len(table),
        dtype=torch.float32,
        device=device,
    )
    if probs.numel() != len(table) or (probs < 0).any() or probs.sum() <= 0:
        raise ValueError(f"family_probs {family_probs} invalid for {len(table)} families")
    fam = torch.multinomial(probs / probs.sum(), n, replacement=True, generator=generator)

    # Padded per-family tables so everything stays vectorised.
    max_rows = max(len(g.offsets) for g in table)
    off_tab = torch.zeros(len(table), max_rows, NUM_LEGS, device=device)
    n_rows = torch.zeros(len(table), dtype=torch.long, device=device)
    duty_tab = torch.zeros(len(table), 2, device=device)
    freq_tab = torch.zeros(len(table), 2, device=device)
    for k, g in enumerate(table):
        off_tab[k, : len(g.offsets)] = torch.tensor(g.offsets, device=device)
        n_rows[k] = len(g.offsets)
        duty_tab[k] = torch.tensor(g.duty_range, device=device)
        freq_tab[k] = torch.tensor(g.freq_range, device=device)

    u = torch.rand(n, 3, device=device, generator=generator)
    row = torch.minimum((u[:, 0] * n_rows[fam]).long(), n_rows[fam] - 1)
    offsets = off_tab[fam, row]
    d_lo, d_hi = duty_tab[fam, 0], duty_tab[fam, 1]
    f_lo, f_hi = freq_tab[fam, 0], freq_tab[fam, 1]
    duty = (d_lo + u[:, 1] * (d_hi - d_lo)).unsqueeze(-1).expand(n, NUM_LEGS).clone()
    freq = f_lo + u[:, 2] * (f_hi - f_lo)
    return GaitSample(fam, offsets, duty, freq)


def wrap_half(x: torch.Tensor) -> torch.Tensor:
    """Wrap a phase difference into [-0.5, 0.5)."""
    return torch.remainder(x + 0.5, 1.0) - 0.5


def phase_lock(
    g: torch.Tensor,
    offsets: torch.Tensor,
    duty: torch.Tensor,
    touchdown: torch.Tensor,
    liftoff: torch.Tensor,
    gain: float,
) -> torch.Tensor:
    """Pull the shared clock toward the robot's own contact events (E6).

    A touchdown of leg i means its phase should be 0 (stance starts), so the
    clock it implies is ``-phi_i``; a liftoff means phase ``d_i`` (swing
    starts), clock ``d_i - phi_i``. The clock moves ``gain`` of the way toward
    the mean (wrapped) error of this step's events; envs with no event keep
    their clock. ``g`` [B]; ``offsets``, ``duty`` [B, 4]; ``touchdown``,
    ``liftoff`` [B, 4] bool. ``gain`` in [0, 1] (0 = free-running clock).
    """
    target_td = -offsets
    target_lo = duty - offsets
    err = torch.where(touchdown, wrap_half(target_td - g.unsqueeze(-1)), 0.0) + torch.where(
        liftoff, wrap_half(target_lo - g.unsqueeze(-1)), 0.0
    )
    n_ev = touchdown.float().sum(-1) + liftoff.float().sum(-1)
    mean_err = err.sum(-1) / n_ev.clamp(min=1.0)
    return torch.remainder(g + gain * mean_err, 1.0)


def speed_scheduled_gait(
    vx_cmd: torch.Tensor,
    v_drive: float,
    v_top: float,
    trot_offsets: tuple[float, float, float, float] = TABLE_I[0].offsets[0],
    duty_range: tuple[float, float] = TABLE_I[0].duty_range,
    freq_range: tuple[float, float] = TABLE_I[0].freq_range,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gait chosen from the commanded forward speed (ablation E5s).

    ``|vx| < v_drive``: drive (all wheels in stance, duty 1). Above it: trot,
    with the frequency rising and the duty falling linearly from the low to
    the high end of Table I's trot ranges as ``|vx|`` goes ``v_drive -> v_top``.
    Returns ``(is_drive [B] bool, offsets [B,4], duty [B,4], freq [B])``.
    """
    v = vx_cmd.abs()
    is_drive = v < v_drive
    s = ((v - v_drive) / max(v_top - v_drive, 1e-6)).clamp(0.0, 1.0)
    freq = freq_range[0] + s * (freq_range[1] - freq_range[0])
    duty = (duty_range[1] - s * (duty_range[1] - duty_range[0])).unsqueeze(-1).expand(-1, NUM_LEGS)
    offsets = torch.tensor(trot_offsets, device=vx_cmd.device).expand(v.shape[0], NUM_LEGS)
    duty = torch.where(is_drive.unsqueeze(-1), torch.ones_like(duty), duty)
    offsets = torch.where(is_drive.unsqueeze(-1), torch.zeros_like(offsets), offsets)
    freq = torch.where(is_drive, torch.zeros_like(freq), freq)
    return is_drive, offsets.clone(), duty.clone(), freq
