"""Normalised swing / stance profiles of the TG teacher (batched torch).

Stance progress u in [0, 1): x = x_c + L * stance_x(u), stance_x = 1/2 - u (touchdown ahead,
lift-off behind, constant retraction v_ret = L / T_st).
Swing progress psi in [0, 1]: x = x_c + L * swing_x(psi, s, v_ret), z = z_c + h_s * hermite_lift(psi).

``swing_x`` is the velocity-matched recovery X(psi): X(0) = -1/2, X(1) = +1/2 and
X'(0) = X'(1) = -k with k = s / (1 - s) = T_sw / T_st, so the foot leaves and lands retracting at
v_ret. Its shape is a precomputed table indexed by (v_ret, k, psi), built offline by
``scripts/tg_build_swing_table.py`` (minimum peak thigh utilisation on the DcMotor curve through the
true leg IK with the Hermite lift, at v_cmd 4.0 ... 6.0 m/s, i.e. v_ret 0.56 ... 2.56 m/s with the hub
at 3.44). Runtime lookup: linear in v_ret, linear in k (the end slopes -k are linear in k, so both
stay exact) and cubic Hermite in psi from the stored X and dX/dpsi (C1, so the decoder's
finite-difference position lead sees no velocity jumps). v_ret and k outside the grid are clamped to
it (below 0.56 m/s the sweep L is small; a clamped k gives end slope -k_clamped, the library's
k = 1.5 ... 3.0 is well inside).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_TABLE_PATH = Path(__file__).resolve().parent / "data" / "swing_table.pt"


def hermite_lift(psi: torch.Tensor) -> torch.Tensor:
    """Paper's (2601 Eq. 2) swing height pair: -16 psi^3 + 12 psi^2 for psi <= 1/2,
    16 psi^3 - 36 psi^2 + 24 psi - 4 after. 0 at psi = 0, 1; 1 at 1/2; zero end slopes."""
    p = psi.clamp(0.0, 1.0)
    first = (-16.0 * p + 12.0) * p * p
    second = ((16.0 * p - 36.0) * p + 24.0) * p - 4.0
    return torch.where(p <= 0.5, first, second)


def stance_x(u: torch.Tensor) -> torch.Tensor:
    """Normalised stance sweep: +1/2 at touchdown (u = 0) to -1/2 at lift-off (u -> 1)."""
    return 0.5 - u


@dataclass
class SwingTable:
    """v_ret [V], k [K] (both increasing), psi [P] (uniform on [0, 1]), X [V, K, P],
    dX [V, K, P] = dX/dpsi."""

    v_ret: torch.Tensor
    k: torch.Tensor
    psi: torch.Tensor
    X: torch.Tensor
    dX: torch.Tensor
    meta: dict

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TABLE_PATH, device: str | torch.device = "cpu"
             ) -> "SwingTable":
        d = torch.load(Path(path), map_location=device, weights_only=True)
        return cls(v_ret=d["v_ret"], k=d["k"], psi=d["psi"], X=d["X"], dX=d["dX"],
                   meta=dict(d.get("meta", {})))

    def to(self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
           ) -> "SwingTable":
        cast = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
        return SwingTable(cast(self.v_ret), cast(self.k), cast(self.psi), cast(self.X),
                          cast(self.dX), self.meta)


def _bracket(grid: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower knot index and linear weight of v (clamped to the grid; tensor bounds, no host sync)."""
    v = torch.clamp(v, grid[0], grid[-1]).contiguous()
    i = (torch.searchsorted(grid, v, right=True) - 1).clamp(0, grid.shape[0] - 2)
    return i, (v - grid[i]) / (grid[i + 1] - grid[i])


def swing_x(psi: torch.Tensor, s: torch.Tensor, v_ret: torch.Tensor, table: SwingTable
            ) -> torch.Tensor:
    """Normalised swing x for swing progress ``psi``, swing fraction ``s`` and retraction speed
    ``v_ret`` = |v_cmd| - |v_hub| [m/s] (broadcastable, e.g. psi [B, 4], s and v_ret [B, 1]).
    Output has psi's dtype / device."""
    psi, s, v_ret = torch.broadcast_tensors(psi, s.to(psi), v_ret.to(psi))
    Xf = table.X.to(psi).reshape(-1)
    dXf = table.dX.to(psi).reshape(-1)
    n_v, n_k, n_p = table.X.shape

    iv, wv = _bracket(table.v_ret.to(psi), v_ret)
    ik, wk = _bracket(table.k.to(psi), s / (1.0 - s))

    p = psi.clamp(0.0, 1.0) * (n_p - 1)
    j = p.floor().long().clamp(0, n_p - 2)
    t = p - j
    h = 1.0 / (n_p - 1)
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = (t3 - 2 * t2 + t) * h
    h01 = -2 * t3 + 3 * t2
    h11 = (t3 - t2) * h

    def row(a_v, a_k):
        a = (a_v * n_k + a_k) * n_p + j
        return h00 * Xf[a] + h10 * dXf[a] + h01 * Xf[a + 1] + h11 * dXf[a + 1]

    lo = (1.0 - wk) * row(iv, ik) + wk * row(iv, ik + 1)
    hi = (1.0 - wk) * row(iv + 1, ik) + wk * row(iv + 1, ik + 1)
    return (1.0 - wv) * lo + wv * hi
