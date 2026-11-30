"""Unit tests for DOE micro-fabrication relief height, zone width, and multi-level quantization."""

from __future__ import annotations

import math

import numpy as np
import torch

from hybrid_e2e_optics.fabrication import (
    quantize_doe_phase,
    summarize_doe_manufacturability,
    theoretical_multilevel_diffraction_efficiency,
    wrapped_phase_to_relief_height_um,
)
from hybrid_e2e_optics.phase_profile import SmoothHybridPhaseProfile


def test_multilevel_scalar_diffraction_efficiency_values():
    """Verify classical Swanson (1989) multi-level DOE efficiency eta_M = sinc(1/M)^2."""
    assert math.isclose(theoretical_multilevel_diffraction_efficiency(2), (2.0 / math.pi) ** 2, rel_tol=1e-12)
    assert math.isclose(theoretical_multilevel_diffraction_efficiency(4), 0.8105694691, rel_tol=1e-8)
    assert math.isclose(theoretical_multilevel_diffraction_efficiency(8), 0.9496412036, rel_tol=1e-8)
    assert theoretical_multilevel_diffraction_efficiency(16) > 0.987


def test_relief_height_and_quantization_error_monotonicity():
    phi = np.linspace(0.0, 6.0 * np.pi, 1000, endpoint=False)
    h_um = wrapped_phase_to_relief_height_um(phi, design_wl_um=0.550, n_substrate=1.620)
    expected_max = 0.550 / 0.620
    assert np.min(h_um) >= 0.0
    assert np.max(h_um) < expected_max + 1e-12

    q4 = quantize_doe_phase(phi, n_levels=4, design_wl_um=0.550, n_substrate=1.620)
    q8 = quantize_doe_phase(phi, n_levels=8, design_wl_um=0.550, n_substrate=1.620)
    q16 = quantize_doe_phase(phi, n_levels=16, design_wl_um=0.550, n_substrate=1.620)
    assert q16["rms_quantization_error_rad"] < q8["rms_quantization_error_rad"] < q4["rms_quantization_error_rad"]
    assert math.isclose(q8["step_height_nm"], (expected_max / 8.0) * 1000.0, rel_tol=1e-12)


def test_doe_manufacturability_scorecard():
    prof = SmoothHybridPhaseProfile(
        radial_coeffs=[torch.tensor(-260.0, dtype=torch.float64), torch.tensor(20.0, dtype=torch.float64)],
        cubic_coeffs=[torch.tensor(28.0, dtype=torch.float64), torch.tensor(-12.0, dtype=torch.float64)],
        norm_radius_mm=2.2,
    )
    summary = summarize_doe_manufacturability(prof, aperture_radius_mm=2.0, design_wl_um=0.550, n_substrate=1.620)
    assert summary["total_2pi_zones"] > 20.0
    assert summary["min_fresnel_zone_width_um"] > 1.0
    assert len(summary["multilevel_summary"]) == 3
    assert summary["multilevel_summary"][-1]["first_order_efficiency_pct"] > 98.5
