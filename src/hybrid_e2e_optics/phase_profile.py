"""NaN-free Smooth Cartesian Hybrid Diffractive Phase Profile for Optiland.

Fixes the PyTorch autograd 0/0 NaN gradient singularity at r=0 present in polar
sqrt(x^2 + y^2) phase profiles by expressing both radial achromatizing terms and
Dowski-Cathey cubic/quintic EDoF wavefront-coding terms purely as smooth Cartesian
polynomials in (x, y, r^2 = x^2 + y^2):

    phi(x, y) = sum_{k=1}^{K} a_{2k} * ((x^2 + y^2) / R^2)^k
                + alpha_3 * ((x/R)^3 + (y/R)^3)
                + alpha_5 * ((x/R)^5 + (y/R)^5)

Units: phase in radians (at the nominal design wavevector), spatial coordinates x, y in mm,
gradient (dphi/dx, dphi/dy, 0) in rad/mm, consumed directly by Optiland's PhaseInteractionModel
via Generalized Snell's Law: k_out,|| = k_in,|| + grad(phi).
"""

from __future__ import annotations

from typing import Sequence

import optiland.backend as be
from optiland.phase.base import BasePhaseProfile


class SmoothHybridPhaseProfile(BasePhaseProfile):
    """Differentiable radial-achromatizing + cubic/quintic EDoF phase surface."""

    phase_type = "smooth_hybrid"

    def __init__(
        self,
        radial_coeffs: Sequence,
        cubic_coeffs: Sequence = (0.0, 0.0),
        norm_radius_mm: float = 5.5,
        efficiency: float = 1.0,
    ):
        super().__init__()
        self.radial_coeffs = radial_coeffs
        self.cubic_coeffs = cubic_coeffs  # [alpha_3, alpha_5]
        self.norm_radius_mm = float(norm_radius_mm)
        self._efficiency = float(efficiency)

    @property
    def efficiency(self) -> float:
        return self._efficiency

    def get_phase(self, x, y, wavelength=None):
        """Evaluate phase phi(x, y) in radians using pure smooth Cartesian polynomials."""
        inv_r = 1.0 / self.norm_radius_mm
        xn = x * inv_r
        yn = y * inv_r
        u2 = xn * xn + yn * yn

        phase = be.zeros_like(x)
        u2_pow = u2
        for coeff in self.radial_coeffs:
            phase = phase + coeff * u2_pow
            u2_pow = u2_pow * u2

        if len(self.cubic_coeffs) >= 1:
            phase = phase + self.cubic_coeffs[0] * (xn**3 + yn**3)
        if len(self.cubic_coeffs) >= 2:
            phase = phase + self.cubic_coeffs[1] * (xn**5 + yn**5)
        return phase

    def get_gradient(self, x, y, wavelength=None):
        """Exact analytical gradient (dphi/dx, dphi/dy, 0) in rad/mm — zero sqrt, zero NaN at (0,0)."""
        inv_r = 1.0 / self.norm_radius_mm
        inv_r2 = inv_r * inv_r
        xn = x * inv_r
        yn = y * inv_r
        u2 = xn * xn + yn * yn

        # d/du2 [sum_{k=1..K} a_{2k} u2^k] = sum_{k=1..K} k * a_{2k} * u2^(k-1)
        # Since du2/dx = 2*x / R^2, dphi_rad/dx = 2 * x / R^2 * d/du2(...)
        d_du2 = be.zeros_like(x)
        u2_pow = be.ones_like(x)
        for idx, coeff in enumerate(self.radial_coeffs):
            k = idx + 1
            d_du2 = d_du2 + (k * coeff) * u2_pow
            u2_pow = u2_pow * u2

        dphi_dx = (2.0 * inv_r2) * x * d_du2
        dphi_dy = (2.0 * inv_r2) * y * d_du2

        if len(self.cubic_coeffs) >= 1:
            c3 = self.cubic_coeffs[0]
            dphi_dx = dphi_dx + (3.0 * inv_r) * c3 * (xn * xn)
            dphi_dy = dphi_dy + (3.0 * inv_r) * c3 * (yn * yn)
        if len(self.cubic_coeffs) >= 2:
            c5 = self.cubic_coeffs[1]
            dphi_dx = dphi_dx + (5.0 * inv_r) * c5 * (xn**4)
            dphi_dy = dphi_dy + (5.0 * inv_r) * c5 * (yn**4)

        dphi_dz = be.zeros_like(x)
        return dphi_dx, dphi_dy, dphi_dz

    def get_paraxial_gradient(self, y, wavelength=None):
        """Paraxial phase gradient dphi/dy along x=0 (dominated by quadratic focal term a_2)."""
        if len(self.radial_coeffs) == 0:
            return be.zeros_like(y)
        inv_r2 = 1.0 / (self.norm_radius_mm**2)
        return (2.0 * inv_r2) * self.radial_coeffs[0] * y

    def to_dict(self) -> dict:
        data = super().to_dict()
        data["radial_coeffs"] = [float(be.to_numpy(c)) for c in self.radial_coeffs]
        data["cubic_coeffs"] = [float(be.to_numpy(c)) for c in self.cubic_coeffs]
        data["norm_radius_mm"] = self.norm_radius_mm
        return data
