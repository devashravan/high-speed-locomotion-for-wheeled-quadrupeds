"""Normalised swing / stance profiles of the TG teacher (batched torch).

Stance progress u in [0, 1): x = x_c + L * stance_x(u), stance_x = 1/2 - u (touchdown ahead,
lift-off behind, constant retraction v_ret = L / T_st).
Swing progress psi in [0, 1]: x = x_c + L * swing_x(psi, s), z = z_c + h_s * hermite_lift(psi).

``swing_x`` is the velocity-matched recovery X(psi): X(0) = -1/2, X(1) = +1/2 and
X'(0) = X'(1) = -k with k = s / (1 - s) = T_sw / T_st, so the foot leaves and lands retracting at
v_ret. Its shape is a precomputed table indexed by (k, psi), built offline by
``scripts/tg_build_swing_table.py`` (minimum peak thigh utilisation on the DcMotor curve through the
true leg IK, at 5.0 m/s with the Hermite lift). Runtime lookup: linear in k (exact for the end
slopes, which are linear in k) and cubic Hermite in psi from the stored X and dX/dpsi (C1, so the
decoder's finite-difference position lead sees no velocity jumps). k outside the table range is
clamped to it (end slope then -k_clamped; the library's k = 1.5 ... 3.0 is well inside).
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
    """k [K] (increasing), psi [P] (uniform on [0, 1]), X [K, P], dX [K, P] = dX/dpsi."""

    k: torch.Tensor
    psi: torch.Tensor
    X: torch.Tensor
    dX: torch.Tensor
    meta: dict

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TABLE_PATH, device: str | torch.device = "cpu"
             ) -> "SwingTable":
        d = torch.load(Path(path), map_location=device, weights_only=True)
        return cls(k=d["k"], psi=d["psi"], X=d["X"], dX=d["dX"], meta=dict(d.get("meta", {})))

    def to(self, device: str | torch.device | None = None, dtype: torch.dtype | None = None
           ) -> "SwingTable":
        cast = lambda t: t.to(device=device, dtype=dtype)  # noqa: E731
        return SwingTable(cast(self.k), cast(self.psi), cast(self.X), cast(self.dX), self.meta)


def swing_x(psi: torch.Tensor, s: torch.Tensor, table: SwingTable) -> torch.Tensor:
    """Normalised swing x for swing progress ``psi`` and swing fraction ``s`` (same shape, or
    broadcastable). Output has psi's dtype / device."""
    psi, s = torch.broadcast_tensors(psi, s)
    kg = table.k.to(psi)
    Xt = table.X.to(psi)
    dXt = table.dX.to(psi)
    n_k, n_p = Xt.shape

    k = torch.clamp(s / (1.0 - s), kg[0], kg[-1])        # tensor bounds: no host sync
    i = (torch.searchsorted(kg, k.contiguous(), right=True) - 1).clamp(0, n_k - 2)
    w = (k - kg[i]) / (kg[i + 1] - kg[i])

    p = psi.clamp(0.0, 1.0) * (n_p - 1)
    j = p.floor().long().clamp(0, n_p - 2)
    t = p - j
    h = 1.0 / (n_p - 1)
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2

    def row(r):
        a, b = r * n_p + j, r * n_p + j + 1
        Xf, dXf = Xt.reshape(-1), dXt.reshape(-1)
        return h00 * Xf[a] + h10 * h * dXf[a] + h01 * Xf[b] + h11 * h * dXf[b]

    return (1.0 - w) * row(i) + w * row(i + 1)
