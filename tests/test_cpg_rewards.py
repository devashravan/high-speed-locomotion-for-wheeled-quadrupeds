"""Sign and zero tests for the CPG-gated reward kernels (mdp/rewards.py).

Each kernel returns a COST (>= 0); it is registered with a negative weight.
No simulator. Run: pytest tests/test_cpg_rewards.py -q
"""

from __future__ import annotations

import torch

from xterra_loco.mjlab.tasks.velocity.mdp.rewards import (
    contact_patch_velocity,
    cpg_stance_patch_slip_kernel,
    cpg_swing_clearance_kernel,
    cpg_swing_contact_force_kernel,
)

R = 0.086
UP = torch.tensor([0.0, 0.0, 1.0])
STANCE = torch.ones(1, 4)
SWING = torch.zeros(1, 4)


# --------------------------------------------------------- swing clearance
def test_clearance_zero_in_stance_even_on_ground():
    assert cpg_swing_clearance_kernel(STANCE, torch.zeros(1, 4), 0.06).item() == 0.0


def test_clearance_penalises_low_swing_and_not_high_swing():
    low = cpg_swing_clearance_kernel(SWING, torch.full((1, 4), 0.01), 0.06).item()
    high = cpg_swing_clearance_kernel(SWING, torch.full((1, 4), 0.10), 0.06).item()
    assert low > 0.0 and high == 0.0
    assert abs(low - 4 * 0.05**2) < 1e-7


def test_clearance_monotone_in_height_and_gate():
    z = torch.linspace(0.0, 0.06, 7).unsqueeze(-1).expand(-1, 4)
    cost = cpg_swing_clearance_kernel(torch.zeros(7, 4), z, 0.06)
    assert (cost[1:] <= cost[:-1]).all()
    half = cpg_swing_clearance_kernel(torch.full((1, 4), 0.5), torch.zeros(1, 4), 0.06)
    full = cpg_swing_clearance_kernel(SWING, torch.zeros(1, 4), 0.06)
    assert torch.allclose(half, 0.5 * full)


# ----------------------------------------------------- swing contact force
def test_swing_force_penalised_stance_force_free():
    f = torch.zeros(1, 4, 3)
    f[..., 2] = 56.0
    assert cpg_swing_contact_force_kernel(STANCE, f, 56.0).item() == 0.0
    assert abs(cpg_swing_contact_force_kernel(SWING, f, 56.0).item() - 4.0) < 1e-5


def test_swing_force_zero_when_airborne():
    assert cpg_swing_contact_force_kernel(SWING, torch.zeros(1, 4, 3), 56.0).item() == 0.0


# --------------------------------------------------- contact-patch velocity
def _rolling(v: float) -> tuple[torch.Tensor, torch.Tensor]:
    v_axle = torch.tensor([[[v, 0.0, 0.0]] * 4])
    omega = torch.tensor([[[0.0, v / R, 0.0]] * 4])  # wheel axis = y
    return v_axle, omega


def test_pure_rolling_patch_is_still():
    for v in (0.5, 3.4, 6.0):
        v_axle, omega = _rolling(v)
        vp = contact_patch_velocity(v_axle, omega, UP, R)
        assert torch.allclose(vp, torch.zeros_like(vp), atol=1e-6)
        assert cpg_stance_patch_slip_kernel(STANCE, torch.ones(1, 4, dtype=torch.bool), vp).item() < 1e-10


def test_wheel_centre_speed_is_not_patch_speed():
    # 4 m/s body with wheels at their 45 rad/s cap: the patch slides 0.13 m/s.
    v_axle = torch.tensor([[[4.0, 0.0, 0.0]] * 4])
    omega = torch.tensor([[[0.0, 45.0, 0.0]] * 4])
    vp = contact_patch_velocity(v_axle, omega, UP, R)
    assert torch.allclose(vp[..., 0], torch.full((1, 4), 4.0 - 45.0 * R), atol=1e-6)


def test_skid_and_spin_are_penalised():
    on = torch.ones(1, 4, dtype=torch.bool)
    v_axle, _ = _rolling(2.0)
    locked = contact_patch_velocity(v_axle, torch.zeros(1, 4, 3), UP, R)  # skid
    assert cpg_stance_patch_slip_kernel(STANCE, on, locked).item() > 0.0
    spin = contact_patch_velocity(torch.zeros(1, 4, 3), torch.tensor([[[0.0, 20.0, 0.0]] * 4]), UP, R)
    assert cpg_stance_patch_slip_kernel(STANCE, on, spin).item() > 0.0
    sideways = contact_patch_velocity(torch.tensor([[[0.0, 0.5, 0.0]] * 4]), torch.zeros(1, 4, 3), UP, R)
    assert cpg_stance_patch_slip_kernel(STANCE, on, sideways).item() > 0.0


def test_leg_sweep_with_rolling_wheel_is_not_slip():
    # Body at 5 m/s, leg sweeps the axle back so the axle moves 3.4 m/s over
    # ground while the wheel rolls at 3.4/R: the patch is still -> no cost.
    v_axle, omega = _rolling(3.4)
    vp = contact_patch_velocity(v_axle, omega, UP, R)
    assert cpg_stance_patch_slip_kernel(STANCE, torch.ones(1, 4, dtype=torch.bool), vp).item() < 1e-10


def test_slip_gated_by_cpg_and_real_contact():
    v_axle, _ = _rolling(2.0)
    vp = contact_patch_velocity(v_axle, torch.zeros(1, 4, 3), UP, R)
    on = torch.ones(1, 4, dtype=torch.bool)
    assert cpg_stance_patch_slip_kernel(SWING, on, vp).item() == 0.0
    assert cpg_stance_patch_slip_kernel(STANCE, ~on, vp).item() == 0.0


def test_slip_clamped_and_vertical_ignored():
    on = torch.ones(1, 4, dtype=torch.bool)
    huge = torch.tensor([[[100.0, 0.0, 0.0]] * 4])
    assert abs(cpg_stance_patch_slip_kernel(STANCE, on, huge, max_slip=5.0).item() - 100.0) < 1e-4
    vertical = torch.tensor([[[0.0, 0.0, 2.0]] * 4])
    assert cpg_stance_patch_slip_kernel(STANCE, on, vertical).item() == 0.0


def test_all_kernels_finite_and_nonnegative_on_random_input():
    g = torch.Generator().manual_seed(0)
    c = torch.rand(256, 4, generator=g)
    for v in (
        cpg_swing_clearance_kernel(c, torch.randn(256, 4, generator=g), 0.06),
        cpg_swing_contact_force_kernel(c, 100 * torch.randn(256, 4, 3, generator=g), 56.0),
        cpg_stance_patch_slip_kernel(
            c, torch.rand(256, 4, generator=g) > 0.5, 3 * torch.randn(256, 4, 3, generator=g)
        ),
    ):
        assert v.shape == (256,)
        assert torch.isfinite(v).all() and (v >= 0).all()
